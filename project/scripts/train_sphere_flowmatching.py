import argparse
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
import torchvision
from pytorch_lightning.callbacks import ModelCheckpoint
from torch import Tensor
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm

# Ensure project package imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# flow_matching
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import Euclidean, Sphere
from project.dataset import FlowMatchingDataModule
from project.dino_autoencoder.dc_ae.dc_ae import (
    DCAE,
    DCAEConfig,
    DecoderConfig,
    EncoderConfig,
)
from project.dino_autoencoder.dino_extractor import DinoExtractor
from project.sphere_flowmatching.model.model import (
    CFGWrappedModel,
    DiTVectorField,
    ProjectToTangent,
)
from project.sphere_flowmatching.model.solver import RiemannianODESolverImage


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--dino-model', type=str, default='timm')
    parser.add_argument('--latent-batch-size', type=int, default=16)
    parser.add_argument('--hidden-dim', type=int, default=512)
    parser.add_argument('--embed-dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--iterations', type=int, default=2000)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--encoder-weights', type=str, \
                        default='C:\\Users\\amima\\OneDrive\\code_projects\\visualizations\\experiment\\weights\\autoencoder-sigreg-epoch=06-val_loss=0.4214.ckpt')
    parser.add_argument('--decoder-weights', type=str, \
                        default='C:\\Users\\amima\\OneDrive\\code_projects\\visualizations\\experiment\\weights\\autoencoder-sigreg-epoch=06-val_loss=0.4214.ckpt')
    parser.add_argument('--recon-batch-size', type=int, default=8)
    parser.add_argument('--unconstrained', action='store_true', help='Use unconstrained (Euclidean) vector field (no projection to tangent).')
    parser.add_argument('--num-classes', type=int, default=102, help='Number of classes in the dataset (e.g., 102 for Flowers102).')
    parser.add_argument('--cond-drop-prob', type=float, default=0.1, help='Probability of dropping the condition during training.')
    parser.add_argument('--cfg-scale', type=float, default=3.0, help='Guidance scale for classifier-free guidance.')
    return parser.parse_args()


def sphere_project(x: torch.Tensor, remove_mean: bool = False) -> torch.Tensor:
    if remove_mean:
        x = x - x.mean(dim=-1, keepdim=True)
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class FlowMatchingLightning(pl.LightningModule):
    def __init__(self, dino_model: str, embed_dim: int, hidden_dim: int, lr: float, num_classes: int = 102, cond_drop_prob: float = 0.1, 
                 cfg_scale: float = 3.0, encoder_weights: str = None, decoder_weights: str = None, recon_batch_size: int = 8, 
                 unconstrained: bool = False):
        super().__init__()
        self.save_hyperparameters()
        self.patch_size = 14

        # create extractor, encoder, decoder and vector field
        extractor_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dino_extractor = DinoExtractor(model_name=dino_model, device=extractor_device)
        encoder_cfg = EncoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
        decoder_cfg = DecoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
        dcae = DCAE(
            cfg=DCAEConfig(
                in_channels=3,
                latent_channels=embed_dim,
                encoder=encoder_cfg,
                decoder=decoder_cfg,
                pretrained_path=encoder_weights
            )
        )
        self.encoder = dcae.encoder
        self.decoder = dcae.decoder

        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

        self.encoder.eval()
        self.decoder.eval()

        self.unconstrained = unconstrained
        self.manifold = Euclidean() if unconstrained else Sphere()

        if unconstrained:
            # raw vector field (no projection to tangent)
            self.vf = DiTVectorField(
                input_dim=embed_dim,
                hidden_dim=hidden_dim,
                nhead=8,
                num_layers=8,
                dim_feedforward=hidden_dim * 4,
            )
        else:
            # project vector field to tangent plane on the sphere
            self.vf = ProjectToTangent(
                DiTVectorField(
                    input_dim=embed_dim,
                    hidden_dim=hidden_dim,
                    nhead=8,
                    num_layers=8,
                    dim_feedforward=hidden_dim * 4,
                ),
                manifold=self.manifold,
            )
        
        self.lr = lr
        self.path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=self.manifold)
        self.recon_batch_size = recon_batch_size
        self.embed_dim = embed_dim

        # Sampling parameters
        self._step_size = 0.01
        self._N = 100
        self._time_grid = torch.linspace(0, 1, self._N).to(self.device)

        self._fid = FrechetInceptionDistance(feature=64, reset_real_features=False)

    def _autoencode(self, images: Tensor):
        """Run a forward pass through the encoder and decoder"""
        with torch.no_grad():
            tokens = self.dino_extractor.get_features(images)
            fused = self.encoder(images, dino_features=tokens)[0]
            recon = self.decoder(fused)
        return recon
    
    def _compute_real_fid(self):
        """Compute and store real features for FID calculation."""
        with torch.no_grad():
            dataset = []
            for i, batch in tqdm(enumerate(self.trainer.datamodule.train_dataloader())):
                if i >= 100:  # limit to 100 batches for efficiency
                    break
                images, _ = batch
                images = images.to(self.device)
                recon = self._autoencode(images)
                dataset.append(recon)
            dataset = torch.cat(dataset, dim=0) * 255.0
            dataset = dataset.type(torch.uint8)
            self._fid.update(dataset, real=True)
        
    def on_fit_start(self):
        # move models to the trainer device
        self.vf.to(self.device)
        self.dino_extractor.model = self.dino_extractor.model.to(self.device)
        self.dino_extractor.device = self.device
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        self._compute_real_fid()

    def training_step(self, batch, batch_idx):
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)

        if self.hparams.cond_drop_prob > 0:
            mask = torch.rand(labels.shape, device=self.device) < self.hparams.cond_drop_prob
            labels = torch.where(mask, self.hparams.num_classes, labels)

        with torch.no_grad():
            tokens = self.dino_extractor.get_features(images)
            fused = self.encoder(images, dino_features=tokens)[0]
            fused = fused.flatten(2).transpose(1, 2)
            fused_noise = self._get_noise(batch_size=images.size(0)) # sanity check for noise generation

        # fused: (B, P, D) -> flatten patches as samples
        # apply sphere projection only when using the constrained (sphere) model
        constrained = not getattr(self.hparams, 'unconstrained', False)
        if constrained:
            x_1 = sphere_project(fused)
            x_0 = sphere_project(fused_noise, remove_mean=True)
        else:
            x_1 = fused
            x_0 = fused_noise

        # keep per-image times before flattening for logging/prediction
        t = torch.rand(x_1.size(0), device=self.device)
        t_per_image = t.clone()

        x_1_latent = x_1.reshape(fused.shape)

        x_1 = x_1.reshape(-1, x_1.size(-1))
        x_0 = x_0.reshape(-1, x_0.size(-1))
        t = t.repeat_interleave(fused.shape[1])

        path_sample = self.path.sample(t=t, x_0=x_0, x_1=x_1)
        path_sample.x_t = path_sample.x_t.reshape(fused.shape[0], fused.shape[1], fused.shape[2])
        path_sample.t = path_sample.t.reshape(fused.shape[0], fused.shape[1])
        v = self.vf(path_sample.x_t, path_sample.t, labels=labels)
        v = v.reshape(-1, v.size(-1))
        loss = torch.pow(v - path_sample.dx_t, 2).mean()

        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)

        if self.global_step % 50 == 0 and self.logger is not None:
            try:
                with torch.no_grad():                    
                    x_1_latent = x_1_latent.permute(0, 2, 1).reshape(x_1_latent.shape[0], self.embed_dim, self.patch_size, self.patch_size)
                    gt_x1_images, pred_x1_images = self._generate_image_from_current_prediction(x_1_latent, fused, v, path_sample.x_t, t_per_image)
                compare_grid = torchvision.utils.make_grid(
                    torch.cat([gt_x1_images, pred_x1_images], dim=0),
                    nrow=min(8, gt_x1_images.size(0)),
                    normalize=True,
                )
                self.logger.experiment.add_image('train/x1_vs_predicted_x1', compare_grid, self.global_step)
            except Exception as e:
                print('Failed to log x_1 images:', e)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.vf.parameters(),
            lr=self.lr,
            weight_decay=1e-2,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs * len(self.trainer.datamodule.train_dataloader()),
            eta_min=0.0,
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            },
        }

    def configure_gradient_clipping(self, optimizer, gradient_clip_val: float | None = None, gradient_clip_algorithm: str | None = None):
        self.clip_gradients(
            optimizer,
            gradient_clip_val=1.0,
            gradient_clip_algorithm='norm',
        )

    def _get_noise(self, batch_size: int) -> torch.Tensor:
        noise = torch.randn((batch_size, self.patch_size * self.patch_size, self.embed_dim), dtype=torch.float32, device=self.device)
        return noise

    def on_train_epoch_end(self):
        """Run a reconstruction cycle at epoch end using the Riemannian ODE solver."""
        recon = self._sample(self.recon_batch_size)

        # save grid
        grid = torchvision.utils.make_grid(recon, nrow=recon.shape[0])
        self.logger.experiment.add_image('recon_images', grid, self.global_step)

        if self.current_epoch % 100 == 0:
            self.calculate_and_log_fid()

    def _generate_image_from_current_prediction(self, x_1_latent, fused, velocity, x_t, t_per_image):
        gt_x1_images = self.decoder(x_1_latent)
        v_reshaped = velocity.reshape(fused.shape[0], fused.shape[1], velocity.size(-1))
        scale = (1.0 - t_per_image).unsqueeze(-1).unsqueeze(-1)
        pred_x1_latent = self.manifold.expmap(x_t, scale * v_reshaped)
        pred_x1_latent = pred_x1_latent.permute(0, 2, 1).reshape(pred_x1_latent.shape[0], self.embed_dim, self.patch_size, self.patch_size)
        pred_x1_images = self.decoder(pred_x1_latent)
        return gt_x1_images, pred_x1_images

    def _sample(self, batch_size: int):

        model = CFGWrappedModel(self.vf, self.hparams.cfg_scale, self.hparams.num_classes)

        # choose a reasonable batch for reconstruction
        batch_size = getattr(self.hparams, 'recon_batch_size', self.recon_batch_size)

        # get a batch of labels to guide the generation
        try:
            train_loader = self.trainer.datamodule.train_dataloader()
            batch = next(iter(train_loader))
            gt_images, labels = batch
            gt_images, labels = gt_images.to(self.device), labels.to(self.device)
            labels = labels[:batch_size]
        except Exception:
            labels = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        x_init = self._get_noise(batch_size)
        if not self.unconstrained:
            x_init = sphere_project(x_init, remove_mean=True)

        solver = RiemannianODESolverImage(velocity_model=model, manifold=self.manifold)
        try:
            sol = solver.sample(
                x_init=x_init,
                step_size=self._step_size,
                method="midpoint",
                return_intermediates=False,
                time_grid=self._time_grid,
                verbose=False,
                labels=labels,
            )
        except Exception as e:
            # don't crash training; just log
            self.log('recon_error', 1.0)
            print('Reconstruction cycle failed:', e)
            return

        with torch.no_grad():
            sol = sol.permute(0, 2, 1).reshape(sol.shape[0], self.embed_dim, self.patch_size, self.patch_size)
            recon = self.decoder(sol)
        return recon

    def calculate_and_log_fid(self):
        # Generate 100 images aned calculate FID against real features
        recon = []
        for i in range(10):
            recon.append(self._sample(batch_size=25))
        recon = torch.cat(recon, dim=0)
        recon = (recon * 255.0).type(torch.uint8)
        self._fid.update(recon, real=False)
        fid_score = self._fid.compute()
        self.log('FID', fid_score, prog_bar=True)
        self._fid.reset()

def main():
    args = parse_args()

    folder_path = Path.cwd()
    exp_name = f"experiment_{'unconstrained' if args.unconstrained else 'sphere'}"
    exp_folder = folder_path / 'visualizations' / exp_name
    weights_folder = exp_folder / 'weights'
    weights_folder.mkdir(parents=True, exist_ok=True)

    dm = FlowMatchingDataModule(data_root=args.data_root, split=args.split, batch_size=args.latent_batch_size, num_workers=args.num_workers)
    model = FlowMatchingLightning(
        dino_model=args.dino_model,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        num_classes=args.num_classes,
        cond_drop_prob=args.cond_drop_prob,
        cfg_scale=args.cfg_scale,
        encoder_weights=args.encoder_weights,
        decoder_weights=args.decoder_weights,
        recon_batch_size=args.recon_batch_size,
        unconstrained=args.unconstrained,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(weights_folder),
        filename='dino_flowmatching-{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        save_last=True,
        every_n_epochs=1,
    )

    trainer = pl.Trainer(
        accelerator='auto',
        devices=1 if torch.cuda.is_available() else None,
        max_epochs=5000,
        log_every_n_steps=50,
        gradient_clip_val=1.0,
        gradient_clip_algorithm='norm',
        default_root_dir=str(exp_folder),
        callbacks=[checkpoint_callback],
    )
    trainer.fit(model, datamodule=dm)


if __name__ == '__main__':
    main()

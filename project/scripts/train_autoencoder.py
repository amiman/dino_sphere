from pathlib import Path

import lpips
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from project.dataset.dataset import SphereDataset
from project.dino_autoencoder.dc_ae.dc_ae import (
    DCAE,
    DCAEConfig,
    DecoderConfig,
    EncoderConfig,
)
from project.dino_autoencoder.decoder import Decoder
from project.dino_autoencoder.dino_decoder import DinoDecoder
from project.dino_autoencoder.dino_encoder import DinoImageFusionEncoder
from project.dino_autoencoder.dino_extractor import DinoExtractor
from project.dino_autoencoder.encoder import Encoder
from project.dino_autoencoder.sigreg import sigreg_strong_loss
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader


class FlowersDataModule(pl.LightningDataModule):
    def __init__(self, root_dir, batch_size=16, num_workers=2):
        super().__init__()
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_dataset = SphereDataset(self.root_dir, split='train')._dataset
        self.val_dataset = SphereDataset(self.root_dir, split='test')._dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class DinoReconstructionModel(pl.LightningModule):
    def __init__(self, model_name='timm', embed_dim=384, output_channels=3, lr=1e-4, fuse_hidden_dim=1024,
                 use_dino_features=False, use_dcae=True):
        super().__init__()
        self.save_hyperparameters()

        self._use_dino_features = use_dino_features
        self._use_dcae = use_dcae
        if use_dino_features:
            self.encoder = DinoImageFusionEncoder(
                dino_dim=embed_dim,
                embed_dim=embed_dim,
                image_channels=3,
                hidden_dim=fuse_hidden_dim,
            )
            self.decoder = DinoDecoder(embed_dim=embed_dim, output_channels=output_channels, model_name=model_name)
            self.dino_extractor = DinoExtractor(model_name=model_name, device='cpu')
        elif use_dcae:
            encoder_cfg = EncoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
            decoder_cfg = DecoderConfig(in_channels=3, latent_channels=128, width_list=(128, 256, 256, 256, 256), depth_list=(2, 2, 2, 2, 2))
            dcae = DCAE(
                cfg=DCAEConfig(
                    in_channels=3,
                    latent_channels=embed_dim,
                    encoder=encoder_cfg,
                    decoder=decoder_cfg,
                )
            )
            self.encoder = dcae.encoder
            self.decoder = dcae.decoder
            self.dino_extractor = DinoExtractor(model_name=model_name, device='cpu')
        else:
            self.encoder = Encoder(
                dino_dim=embed_dim,
                embed_dim=embed_dim,
                image_channels=3,
                hidden_dim=fuse_hidden_dim,
            )
            self.decoder = Decoder(embed_dim=embed_dim, output_channels=output_channels, model_name=model_name)

        self.criterion = nn.L1Loss()
        self.lpips = lpips.LPIPS(net='vgg')
        self.sigreg_data = []
        self.sigreg_batch_size = 16 * 8
        self.sigreg_update_steps = 8

    def on_fit_start(self):
        self.lpips = self.lpips.to(self.device)
        if self._use_dino_features:
            self.dino_extractor.model = self.dino_extractor.model.to(self.device)

    def _reconstruct(self, images):
        if self._use_dino_features or self._use_dcae:
            with torch.no_grad():
                tokens = self.dino_extractor.get_features(images.to(self.dino_extractor.device))
            fused_tokens, unorm_toekns = self.encoder(images, dino_features=tokens.to(self.device))
            return self.decoder(fused_tokens), unorm_toekns
        else:
            encoded, unorm_toekns = self.encoder(images)
            return self.decoder(encoded), unorm_toekns

    def _compute_loss(self, reconstructed, original, unorm_toekns):
        recon_loss = self.criterion(reconstructed, original)
        lpips_loss = self.lpips(reconstructed, original).mean()
        if len(self.sigreg_data) > 0 and torch.cat(self.sigreg_data).shape[0] == self.sigreg_batch_size:
            sigreg_data = torch.cat([torch.cat(self.sigreg_data), unorm_toekns], dim=0)
            sigreg_loss = sigreg_strong_loss(sigreg_data.flatten(0, 1), 128)
            for _ in range(self.sigreg_update_steps):
                self.sigreg_data.pop(0)  # Remove oldest batch to keep memory in check 
        else:
            sigreg_loss = torch.zeros_like(recon_loss)
        self.sigreg_data.append(unorm_toekns.detach())
        total_loss = recon_loss + lpips_loss + 0.001 * self.sigreg_update_steps * sigreg_loss
        return total_loss, recon_loss, lpips_loss, sigreg_loss

    def on_train_epoch_start(self):
        self.sigreg_data = []

    def training_step(self, batch, batch_idx):
        images, _ = batch
        images = images.to(self.device)
        reconstructed, unorm_toekns = self._reconstruct(images)
        loss, recon_loss, lpips_loss, sigreg_loss = self._compute_loss(reconstructed, images, unorm_toekns)
        self.log('train_loss', loss, on_epoch=True, prog_bar=True)
        self.log('train_recon_loss', recon_loss, on_epoch=True, prog_bar=True)
        self.log('train_lpips_loss', lpips_loss, on_epoch=True, prog_bar=True)
        if sigreg_loss > 0:
            self.log('train_sigreg_loss', sigreg_loss, on_epoch=True, prog_bar=True)

        if batch_idx % 100 == 0 and self.logger is not None:
            vis = torch.cat([images, reconstructed], dim=3)
            grid = torchvision.utils.make_grid(vis, nrow=images.size(0))
            self.logger.experiment.add_image('train/gt_vs_recon', grid, self.global_step)

        return loss

    def on_validation_epoch_start(self):
        self.sigreg_data = []

    def validation_step(self, batch, batch_idx):
        images, _ = batch
        images = images.to(self.device)
        reconstructed, unorm_toekns = self._reconstruct(images)
        loss, recon_loss, lpips_loss, sigreg_loss = self._compute_loss(reconstructed, images, unorm_toekns)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_recon_loss', recon_loss, on_epoch=True, prog_bar=True)
        self.log('val_lpips_loss', lpips_loss, on_epoch=True, prog_bar=True)
        if sigreg_loss > 0:
            self.log('val_sigreg_loss', sigreg_loss, on_epoch=True, prog_bar=True)

        if batch_idx % 100 == 0 and self.logger is not None:
            vis = torch.cat([images, reconstructed], dim=3)
            grid = torchvision.utils.make_grid(vis, nrow=images.size(0))
            self.logger.experiment.add_image('val/gt_vs_recon', grid, self.current_epoch)

    def configure_optimizers(self):
        return optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.hparams.lr,
        )


if __name__ == '__main__':
    model_name = 'timm'
    batch_size = 16
    learning_rate = 1e-4
    num_epochs = 100

    folder_path = Path.cwd()
    image_root_dir = folder_path / 'data'
    exp_folder = folder_path / 'visualizations' / 'experiment'
    weights_folder = exp_folder / 'weights'
    weights_folder.mkdir(parents=True, exist_ok=True)

    data_module = FlowersDataModule(str(image_root_dir), batch_size=batch_size, num_workers=2)
    model = DinoReconstructionModel(model_name=model_name, embed_dim=384, output_channels=3, lr=learning_rate)
    checkpoint_path = 'C:\\Users\\amima\\OneDrive\\code_projects\\visualizations\\experiment\\weights\\autoencoder-sigreg-epoch=00-val_loss=1.0354.ckpt'

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(weights_folder),
        filename='autoencoder-sigreg-{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        save_last=True,
        every_n_epochs=1,
    )

    trainer = pl.Trainer(
        max_epochs=num_epochs,
        accelerator='auto',
        devices=1 if torch.cuda.is_available() else None,
        callbacks=[checkpoint_callback],
        default_root_dir=str(exp_folder),
        log_every_n_steps=50,
        accumulate_grad_batches=8
    )

    print(f'Using device: {torch.device("cuda" if torch.cuda.is_available() else "cpu")}')
    trainer.fit(model, datamodule=data_module)

    best_checkpoint = checkpoint_callback.best_model_path
    if best_checkpoint:
        print(f'Best checkpoint saved to: {best_checkpoint}')
    else:
        print('No checkpoint was saved by ModelCheckpoint.')

    final_path = weights_folder / 'autoencoder-sigreg_trained.pth'
    torch.save(model.decoder.state_dict(), final_path)
    print(f'Manual decoder weights saved to {final_path}')

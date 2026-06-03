import os
import sys

import torch

# Ensure project package imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# flow_matching
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import Sphere
from project.dataset.dataset import SphereDataset
from project.dino_autoencoder.utils import init_autoencoder


class LaetnetExploration:
    def __init__(self):
        
        weights = 'C:\\Users\\amima\\OneDrive\\code_projects\\visualizations\\experiment\\weights\\autoencoder-sigreg-epoch=06-val_loss=0.4214.ckpt'
        embed_dim = 384
        self.patch_size = 14
        
        # create extractor, encoder, decoder and vector field
        extractor_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dcae, self.dino_extractor = init_autoencoder(model_weights=weights, embed_dim=embed_dim, device=extractor_device)
        self.encoder = dcae.encoder
        self.decoder = dcae.decoder

        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

        self.encoder.eval()
        self.decoder.eval()

        self.encoder.to(extractor_device)
        self.decoder.to(extractor_device)

        self.manifold = Sphere()
        self.path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=self.manifold)

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tokens = self.dino_extractor.get_features(images)
            latent = self.encoder(images, dino_features=tokens)[0]
        return latent
    
    def _decode(self, latent: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon = self.decoder(latent)
        return recon

    def move_in_latent_space(self, latent_src: torch.Tensor, latent_tgt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Move from latent_src to latent_tgt by a fraction t along the geodesic path on the sphere."""
        interpolated_latent = self.path.sample(x_0=latent_src, x_1=latent_tgt, t=t.squeeze(-1)).x_t
        return interpolated_latent


if __name__ == "__main__":
    data_module = SphereDataset('./data', dataset_name='Food101')
    exploration = LaetnetExploration()

    # Load two images and encode them to latent space
    dataloader = data_module.get_dataloader(batch_size=2, shuffle=True)
    images, _ = next(iter(dataloader))
    images = images.to(exploration.dino_extractor.device)
    latent_src = exploration._encode(images[0:1])
    latent_tgt = exploration._encode(images[1:2])
    
    # Move along the latent space and decode back to image space
    t = torch.arange(0, 1, 0.1, device=latent_src.device)  # Interpolation factors
    interpolation_points = t.shape[0]
    b, c, h, w = latent_src.shape
    latent_src_b = latent_src.permute(0, 2, 3, 1).repeat(interpolation_points, 1, 1, 1).reshape(b * h * w * interpolation_points, -1)
    latent_tgt_b = latent_tgt.permute(0, 2, 3, 1).repeat(interpolation_points, 1, 1, 1).reshape(b * h * w * interpolation_points, -1)
    t = t.repeat_interleave(h * w * b).unsqueeze(1)  # Shape (b*h*w*interpolation_points, 1)

    latent_mid = exploration.move_in_latent_space(latent_src_b, latent_tgt_b, t=t)
    latent_mid = latent_mid.reshape(b, interpolation_points, h, w, -1).permute(1, 0, 4, 2, 3).reshape(-1, c, h, w)  # Reshape for decoding
    recon_mid = exploration._decode(latent_mid)

    # Visualize original and reconstructed images
    import matplotlib.pyplot as plt
    def unnormalize(img):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return img * std + mean
    fig, axes = plt.subplots(1, 2 + interpolation_points, figsize=(12, 4))
    axes[0].imshow(unnormalize(images[0].cpu()).permute(1, 2, 0))
    axes[0].set_title('Source Image')
    axes[0].axis('off')
    axes[1].imshow(unnormalize(images[1].cpu()).permute(1, 2, 0))
    axes[1].set_title('Target Image')
    axes[1].axis('off')
    for i in range(t.shape[0]):
        axes[2 + i].imshow(unnormalize(recon_mid[i].cpu()).permute(1, 2, 0))
        axes[2 + i].set_title(f'Reconstructed Image {i + 1}')
        axes[2 + i].axis('off')
    plt.show()

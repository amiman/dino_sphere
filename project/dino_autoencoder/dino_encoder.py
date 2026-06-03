import torch
import torch.nn as nn
from torch import Tensor


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.block(x)
    
class DinoImageFusionEncoder(nn.Module):
    """Fuse DINO patch features with image patch encodings.

    The image is encoded with four downsample stages, producing a patch
    embedding sequence. The image patch tokens are concatenated to the
    DINO patch tokens along the patch dimension, passed through an MLP,
    normalized with a non-learnable LayerNorm, and finally normalized to
    zero mean and unit L2 magnitude per token.
    """

    def __init__(
        self,
        dino_dim: int,
        embed_dim: int,
        image_channels: int = 3,
        hidden_dim: int = 1024,
    ):
        super().__init__()

        self.dino_proj = nn.Identity() if dino_dim == embed_dim else nn.Linear(dino_dim, embed_dim)

        self.image_encoder = nn.Sequential(
            nn.Conv2d(image_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            ResidualBlock(64),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            ResidualBlock(128),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            ResidualBlock(256),

            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            ResidualBlock(512),
            nn.Conv2d(512, embed_dim, kernel_size=1, bias=False),
            nn.AdaptiveAvgPool2d((16, 16)))

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def forward(self, dino_features: Tensor, image: Tensor) -> Tensor:
        """Forward pass.

        Args:
            dino_features: shape (B, P_dino, dino_dim)
            image: shape (B, C, H, W)

        Returns:
            Tensor of shape (B, P_concat, embed_dim)
        """
        b, _, _ = dino_features.shape

        dino_tokens = self.dino_proj(dino_features)
        image_features = self.image_encoder(image)
        patch_tokens = image_features.flatten(2).transpose(1, 2)

        fused = torch.cat([dino_tokens, patch_tokens], dim=-1)
        unnormed_fused = self.mlp(fused)
        fused = self.norm(unnormed_fused)

        return fused, unnormed_fused

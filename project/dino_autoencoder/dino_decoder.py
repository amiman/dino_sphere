
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        )
        # Residual connection: if in_channels != out_channels, use 1x1 conv
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            )

    def forward(self, x):
        return F.silu(self.conv(x) + self.shortcut(x))

class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.deconv = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=4, \
          stride=2, bias=False)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=3, \
          padding=1, bias=False)

    def forward(self, x):
      _, _, h, w = x.shape
      #x = F.interpolate(x, (h*2, w*2), mode='bilinear', align_corners=False)
      x = self.deconv(x)
      x = F.gelu(x)
      x = self.conv2d(x)
      return x


class DinoDecoder(nn.Module):
    def __init__(self, embed_dim=768, output_channels=3, num_of_blocks: int = 4, \
                 hidden_dim: int = 512, model_name: str = 'timm'):
        super().__init__()
        self.embed_dim = embed_dim
        self.output_channels = output_channels
        self.model_name = model_name

        self.model = nn.ModuleList()

        in_channels = embed_dim
        for i in range(num_of_blocks):
            module = nn.Sequential(Upsample(in_channels, hidden_dim), nn.GroupNorm(32, hidden_dim), \
                          nn.GELU(), ResConvBlock(hidden_dim, hidden_dim))
            in_channels = hidden_dim
            hidden_dim = max(hidden_dim // 2, 64) # Reduce hidden_dim by
            self.model.append(module)
            
        # Final convolutional layer to get to output_channels
        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=3, padding=1)

    def forward(self, x):
        # x is (B, num_tokens, embed_dim) - assuming num_tokens = 16*16 = 256
        # Reshape to (B, embed_dim, 16, 16)
        batch_size = x.shape[0]
        # Assuming x contains only patch tokens (256 tokens)
        x = x.permute(0, 2, 1).reshape(batch_size, self.embed_dim, 16, 16)

        for block in self.model:
            x = block(x)
        x = self.final_conv(x) # -> output_channels, 256x256
        x = F.interpolate(x,  size=(224, 224), mode='bilinear', align_corners=False)
        
        return torch.sigmoid(x) # Use sigmoid to scale output to [0, 1] for image pixel values

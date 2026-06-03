import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import timm
import torch
import torch.nn as nn  # For nn.LayerNorm


class DinoExtractor:
    def __init__(self, model_name='timm', device='cuda'):
      self.device = device
      self.model = timm.create_model(
          "hf_hub:timm/vit_small_patch16_dinov3.lvd1689m", 
          pretrained=True
      ).to(self.device)
      self.embed_dim = self.model.num_features
      # Replace the last norm layer with a non-affine version if it exists
      self.model.norm = nn.LayerNorm(self.embed_dim, elementwise_affine=False).to(self.device)
      self.model.eval()
      self.model.to(device)
      print(f"DINO model '{model_name}' loaded successfully for extraction.")
    
    @torch.no_grad()
    def get_features(self, imgs: torch.Tensor):
      patch_tokens = self.model.forward_features(imgs)[:, 5:]
      return patch_tokens

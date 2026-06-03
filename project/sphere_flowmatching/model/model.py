import torch
import torch.nn as nn
import torch.nn.functional as F
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Manifold
from timm.models.vision_transformer import (
    Mlp,
    maybe_add_mask,
    resolve_self_attn_mask,
    use_fused_attn,
)
from torch import Tensor

from project.sphere_flowmatching.model.rope import RotaryEmbedding2d


class Swish(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(x) * x


class RotaryAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        attn_head_dim: int | None = None,
        dim_out: int | None = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        scale_norm: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
        norm_layer: type[nn.Module] | None = None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        attn_drop = kwargs.pop('dropout', attn_drop)
        proj_drop = kwargs.pop('proj_drop', proj_drop)
        dd = {'device': device, 'dtype': dtype}
        dim_out = dim_out or dim
        head_dim = attn_head_dim
        if head_dim is None:
            assert dim % num_heads == 0, 'dim should be divisible by num_heads'
            head_dim = dim // num_heads
        if qk_norm or scale_norm:
            assert norm_layer is not None, 'norm_layer must be provided if qk_norm or scale_norm is True'

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_dim = num_heads * head_dim
        self.scale = head_dim ** -0.5
        self.fused_attn = use_fused_attn()

        self.qkv = nn.Linear(dim, self.attn_dim * 3, bias=qkv_bias, **dd)
        self.q_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(head_dim, **dd) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.norm = norm_layer(self.attn_dim, **dd) if scale_norm else nn.Identity()
        self.proj = nn.Linear(self.attn_dim, dim_out, bias=proj_bias, **dd)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rotary = RotaryEmbedding2d(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotary(q, k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.,
                is_causal=is_causal,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn_bias = resolve_self_attn_mask(N, attn, attn_mask, is_causal)
            attn = maybe_add_mask(attn, attn_bias)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = RotaryAttention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        def approx_gelu():
            return nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def modulate(self, x, shift, scale):
        return x * (1 + scale) + shift

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=2)
        x = x + gate_msa * self.attn(self.modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(self.modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

    
class DiTVectorField(nn.Module):
    def __init__(
        self,
        input_dim: int,
        time_dim: int = 1,
        hidden_dim: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_classes: int = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        if num_classes is not None:
            self.label_proj = nn.Embedding(num_classes + 1, hidden_dim * 2)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.input_norm = nn.LayerNorm(hidden_dim)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, nhead, mlp_ratio=dim_feedforward / hidden_dim) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: Tensor, t: Tensor, labels: Tensor = None) -> Tensor:
        shape = x.shape

        x_emb = self.input_proj(x)
        t_emb = self.time_proj(t.unsqueeze(-1))
        if labels is not None and hasattr(self, 'label_proj'):
            l_emb = self.label_proj(labels.unsqueeze(-1))
            t_emb = t_emb + l_emb

        for block in self.blocks:
            x_emb = block(x_emb, t_emb.squeeze(-1))
        out = self.output_proj(x_emb)
        return out.view(*shape)


class ProjectToTangent(nn.Module):
    def __init__(self, vecfield: nn.Module, manifold: Manifold):
        super().__init__()
        self.vecfield = vecfield
        self.manifold = manifold

    def forward(self, x: Tensor, t: Tensor, **kwargs) -> Tensor:
        x = self.manifold.projx(x)
        v = self.vecfield(x, t, **kwargs)
        return self.manifold.proju(x, v)


# build a wrapped model for solver
class CFGWrappedModel(ModelWrapper):
    def __init__(self, model, guidance_scale, null_label):
        super().__init__(model)
        self.guidance_scale = guidance_scale
        self.null_label = null_label

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras):
        labels = extras.get('labels')
        uncond_labels = torch.full_like(labels, self.null_label)
        v_uncond = self.model(x=x, t=t, labels=uncond_labels)
        if self.guidance_scale == 1.0:
            return v_uncond
        v_cond = self.model(x=x, t=t, labels=labels)
        return v_uncond + self.guidance_scale * (v_cond - v_uncond)

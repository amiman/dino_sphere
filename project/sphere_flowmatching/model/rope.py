import math

import torch
import torch.nn as nn
from torch import Tensor


def rotate_every_two(x: Tensor) -> Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (rotate_every_two(x) * sin)


class RotaryEmbedding2d(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 4 == 0, "Head dimension must be divisible by 4 for 2D RoPE."
        self.dim = dim
        self.base = base
        self.dim_half = dim // 2
        self.dim_quarter = dim // 4
        inv_freq = 1.0 / (base ** (torch.arange(0, self.dim_quarter, dtype=torch.float32) / self.dim_quarter))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_grid(self, height: int, width: int, device: torch.device, dtype: torch.dtype):
        x_pos = torch.arange(width, device=device, dtype=dtype)
        y_pos = torch.arange(height, device=device, dtype=dtype)
        freqs_x = torch.einsum("i,j->ij", x_pos, self.inv_freq)
        freqs_y = torch.einsum("i,j->ij", y_pos, self.inv_freq)

        sin_x = freqs_x.sin().repeat(height, 1).repeat_interleave(2, dim=-1)
        cos_x = freqs_x.cos().repeat(height, 1).repeat_interleave(2, dim=-1)
        sin_y = freqs_y.unsqueeze(1).repeat(1, width, 1).reshape(-1, self.dim_quarter).repeat_interleave(2, dim=-1)
        cos_y = freqs_y.unsqueeze(1).repeat(1, width, 1).reshape(-1, self.dim_quarter).repeat_interleave(2, dim=-1)

        sin_x = sin_x.reshape(1, 1, -1, self.dim_half)
        cos_x = cos_x.reshape(1, 1, -1, self.dim_half)
        sin_y = sin_y.reshape(1, 1, -1, self.dim_half)
        cos_y = cos_y.reshape(1, 1, -1, self.dim_half)

        return sin_x, cos_x, sin_y, cos_y

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        _, _, n, dim = q.shape
        assert dim == self.dim, "2D RoPE head dim mismatch"
        grid_size = int(math.sqrt(n))
        assert grid_size * grid_size == n, "2D RoPE requires a square token grid"

        sin_x, cos_x, sin_y, cos_y = self._build_grid(grid_size, grid_size, q.device, q.dtype)
        q1, q2 = q[..., : self.dim_half], q[..., self.dim_half :]
        k1, k2 = k[..., : self.dim_half], k[..., self.dim_half :]

        q = torch.cat([
            apply_rotary_pos_emb(q1, sin_x, cos_x),
            apply_rotary_pos_emb(q2, sin_y, cos_y),
        ], dim=-1)
        k = torch.cat([
            apply_rotary_pos_emb(k1, sin_x, cos_x),
            apply_rotary_pos_emb(k2, sin_y, cos_y),
        ], dim=-1)
        return q, k

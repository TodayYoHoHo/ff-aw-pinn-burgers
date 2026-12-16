"""Neural network architectures (v3) for 1D Burgers and 2D Multi-Mode Heat Conduction.

Supports arbitrary spatial dimension d_s in {1, 2} with row-vector input v in R^{N x (d_s + 1)}:
- For 1D Burgers: x in [-1, 1], t in [0, 1] -> v = [x, 2t - 1] in [-1, 1]^2
- For 2D Heat:    x, y in [0, 1], t in [0, 1] -> v = [2x - 1, 2y - 1, 2t - 1] in [-1, 1]^3

Anisotropic bounded multi-scale Fourier feature projection matrix B in R^{(d_s+1) x (K*m)}:
    B = [B^(1), ..., B^(K)],  where each column block B^(k) has:
      - spatial rows sampled from ClippedNormal(0, 1; [-2, 2]) * sigma_s^(k)
      - temporal row sampled from ClippedNormal(0, 1; [-2, 2]) * sigma_t^(k)
    B is registered as a non-trainable buffer (fixed during training).
    gamma(v) = [v, sin(v B), cos(v B)] in R^{N x (d_in + 2*K*m)}  (no extra 2*pi factor).
"""

from typing import Sequence
import torch
import torch.nn as nn


class AnisotropicBoundedFourierEmbedding(nn.Module):
    """Anisotropic, bounded multi-scale random Fourier feature mapping (row-vector convention)."""

    def __init__(
        self,
        spatial_dim: int = 1,
        num_features_per_scale: int = 12,
        spatial_scales: Sequence[float] = (1.0, 2.5),
        temporal_scales: Sequence[float] = (0.5, 1.2),
    ):
        super().__init__()
        assert len(spatial_scales) == len(temporal_scales), "Scale sequences must have identical length"
        self.spatial_dim = spatial_dim
        self.in_dim = spatial_dim + 1
        blocks = []
        for ss, st in zip(spatial_scales, temporal_scales):
            b_space = torch.clamp(torch.randn(spatial_dim, num_features_per_scale), -2.0, 2.0) * ss
            b_time = torch.clamp(torch.randn(1, num_features_per_scale), -2.0, 2.0) * st
            blocks.append(torch.cat([b_space, b_time], dim=0))
        # Fixed projection matrix B of shape (in_dim, K * m)
        self.register_buffer("B", torch.cat(blocks, dim=1))
        self.out_dim = self.in_dim + 2 * self.B.shape[1]

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        proj = v @ self.B
        return torch.cat([v, torch.sin(proj), torch.cos(proj)], dim=-1)


class PINNNet(nn.Module):
    """GPU-friendly compact Tanh MLP (default 4 x 64) with optional Anisotropic Fourier Features."""

    def __init__(
        self,
        spatial_dim: int = 1,
        out_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 4,
        use_fourier: bool = False,
        fourier_features: int = 12,
        spatial_scales: Sequence[float] = (1.0, 2.5),
        temporal_scales: Sequence[float] = (0.5, 1.2),
        domain_mode: str = "burgers_1d",
    ):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.in_dim = spatial_dim + 1
        self.use_fourier = use_fourier
        self.domain_mode = domain_mode

        if use_fourier:
            self.embedding = AnisotropicBoundedFourierEmbedding(
                spatial_dim=spatial_dim,
                num_features_per_scale=fourier_features,
                spatial_scales=spatial_scales,
                temporal_scales=temporal_scales,
            )
            first_dim = self.embedding.out_dim
        else:
            self.embedding = None
            first_dim = self.in_dim

        layers = []
        dims = [first_dim] + [hidden_dim] * num_layers + [out_dim]
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def normalize_coords(self, *coords: torch.Tensor) -> torch.Tensor:
        if self.domain_mode == "burgers_1d":
            x, t = coords
            return torch.cat([x, 2.0 * t - 1.0], dim=-1)
        elif self.domain_mode == "heat_2d":
            x, y, t = coords
            return torch.cat([2.0 * x - 1.0, 2.0 * y - 1.0, 2.0 * t - 1.0], dim=-1)
        else:
            return torch.cat(coords, dim=-1)

    def forward(self, *coords: torch.Tensor) -> torch.Tensor:
        v = self.normalize_coords(*coords)
        if self.embedding is not None:
            v = self.embedding(v)
        return self.net(v)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

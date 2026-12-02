"""Neural network architectures for Pure MLP, Vanilla PINN, and FF-AW-PINN."""

from typing import Sequence
import math
import torch
import torch.nn as nn


class MultiScaleFourierEmbedding(nn.Module):
    """Multi-scale random Fourier feature mapping concatenated with raw coordinates.

    Maps v = (x, t) -> [x, t, sin(2*pi*B_k*v), cos(2*pi*B_k*v)] across multiple
    frequency scales to mitigate spectral bias near sharp gradients/shocks
    (Wang et al., 2021).
    """

    def __init__(
        self,
        in_dim: int = 2,
        num_features_per_scale: int = 12,
        scales: Sequence[float] = (1.0, 2.5),
    ):
        super().__init__()
        bs = []
        for s in scales:
            # Fixed random projection matrix per frequency scale (radians, matched to pi)
            b = torch.randn(in_dim, num_features_per_scale) * s
            bs.append(b)
        self.register_buffer("B", torch.cat(bs, dim=1))
        self.out_dim = in_dim + 2 * self.B.shape[1]

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        proj = v @ self.B
        return torch.cat([v, torch.sin(proj), torch.cos(proj)], dim=-1)


class PINNNet(nn.Module):
    """Compact Tanh MLP with optional Multi-Scale Fourier Feature Embedding."""

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden_dim: int = 48,
        num_layers: int = 4,
        use_fourier: bool = False,
        fourier_features: int = 12,
        fourier_scales: Sequence[float] = (1.0, 2.5),
    ):
        super().__init__()
        self.use_fourier = use_fourier
        if use_fourier:
            self.embedding = MultiScaleFourierEmbedding(
                in_dim=in_dim,
                num_features_per_scale=fourier_features,
                scales=fourier_scales,
            )
            first_dim = self.embedding.out_dim
        else:
            self.embedding = None
            first_dim = in_dim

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

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Normalize t from [0, 1] to [-1, 1] for symmetric Tanh activations
        v = torch.cat([x, 2.0 * t - 1.0], dim=-1)
        if self.embedding is not None:
            v = self.embedding(v)
        return self.net(v)

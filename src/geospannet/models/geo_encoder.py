"""Geographic coordinate and neural text-to-geo encoders."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFourierLocationEncoder(nn.Module):
    """Hierarchical random-Fourier-feature encoder for (lat, lon) coordinates.

    Maps degrees (lat in [-90, 90], lon in [-180, 180]) onto the unit 3D sphere
    (x, y, z) to avoid antimeridian wraparound discontinuities, then applies
    multi-scale sinusoidal Fourier features inspired by GeoCLIP.
    """

    def __init__(
        self,
        out_dim: int = 512,
        scales: Sequence[float] = (1.0, 10.0, 100.0),
        rff_dim: int = 64,
    ) -> None:
        super().__init__()
        self.scales = tuple(scales)
        self.rff_dim = rff_dim
        self.out_dim = out_dim

        self.caps = nn.ModuleList()
        for i, scale in enumerate(self.scales):
            # Fixed Gaussian Fourier basis per spatial scale (country -> city -> street)
            generator = torch.Generator().manual_seed(1337 + i)
            basis = torch.randn(3, rff_dim, generator=generator) * scale
            self.register_buffer(f"basis_{i}", basis)
            self.caps.append(
                nn.Sequential(
                    nn.Linear(2 * rff_dim, out_dim),
                    nn.GELU(),
                    nn.Linear(out_dim, out_dim),
                )
            )

        self.norm = nn.LayerNorm(out_dim)

    @staticmethod
    def latlon_to_unit_sphere(coords_deg: torch.Tensor) -> torch.Tensor:
        lat = torch.deg2rad(coords_deg[..., 0].clamp(-90.0, 90.0))
        lon = torch.deg2rad(coords_deg[..., 1])
        cos_lat = torch.cos(lat)
        x = cos_lat * torch.cos(lon)
        y = cos_lat * torch.sin(lon)
        z = torch.sin(lat)
        return torch.stack([x, y, z], dim=-1)

    def forward(self, coords_deg: torch.Tensor) -> torch.Tensor:
        xyz = self.latlon_to_unit_sphere(coords_deg)
        acc = None
        for i, mlp in enumerate(self.caps):
            basis = getattr(self, f"basis_{i}")
            proj = 2.0 * math.pi * (xyz @ basis)
            feats = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
            emb = mlp(feats)
            acc = emb if acc is None else acc + emb
        assert acc is not None
        return F.normalize(self.norm(acc), dim=-1)


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class NeuralTextToGeoEncoder(nn.Module):
    """Gazetteer-free neural projector: text embedding -> GeoCLIP space + geo-intent probability.

    Trained (and optionally pretrained on GeoNames + OSM landmarks) to:
      1. Predict a unit-normalized geographic embedding aligned to GeoCLIP's location space
         directly from the free-text CLIP query embedding.
      2. Predict p_has_geo in (0, 1): whether the free-text query contains geographic intent
         (e.g. 'sunset at Shek O Beach' -> ~1.0 vs. 'chopping garlic' -> ~0.0).
    """

    def __init__(
        self,
        text_dim: int = 512,
        geo_dim: int = 512,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.text_dim = int(text_dim)
        self.geo_dim = int(geo_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)

        self.in_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.geo_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, geo_dim),
        )
        self.intent_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(hidden_dim // 2, 32)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden_dim // 2, 32), 1),
        )

    def forward(self, q_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(q_text)
        for blk in self.blocks:
            h = blk(h)
        pred_geo = F.normalize(self.geo_head(h), dim=-1)
        geo_intent_logit = self.intent_head(h).squeeze(-1)
        return pred_geo, geo_intent_logit

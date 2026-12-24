"""Original, from-scratch architecture for the LEGACY Mobile Video Core.

No pretrained weights, third-party model code, or downloaded checkpoints are used.
Input layout:
  video: [B, 3, 60, 144, 256] (5 seconds at 12 FPS, 256x144)
  refs:  [B, 5, 3, H, W] (up to five still references)
  tokens:[B, 128] (project-owned tokenizer IDs)
The first target is intentionally low resolution for weak-device feasibility.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class VideoAutoencoder(nn.Module):
    """Compact spatiotemporal autoencoder: 4x temporal and 8x spatial compression."""

    def __init__(self, latent_channels: int = 4, base: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(3, base, 3, stride=(1, 2, 2), padding=1),
            nn.SiLU(),
            nn.Conv3d(base, base * 2, 3, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, base * 2),
            nn.SiLU(),
            nn.Conv3d(base * 2, base * 3, 3, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, base * 3),
            nn.SiLU(),
            nn.Conv3d(base * 3, latent_channels * 2, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(latent_channels, base * 3, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose3d(base * 3, base * 2, 4, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, base * 2),
            nn.SiLU(),
            nn.ConvTranspose3d(base * 2, base, 4, stride=(2, 2, 2), padding=1),
            nn.GroupNorm(8, base),
            nn.SiLU(),
            nn.ConvTranspose3d(base, 3, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.Tanh(),
        )

    def encode(self, video: Tensor, sample: bool = True) -> tuple[Tensor, Tensor]:
        mean, logvar = self.encoder(video).chunk(2, dim=1)
        logvar = logvar.clamp(-12.0, 8.0)
        if sample:
            latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        else:
            latent = mean
        return latent, logvar

    def decode(self, latent: Tensor) -> Tensor:
        return self.decoder(latent)

    def forward(self, video: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        latent, logvar = self.encode(video)
        return self.decode(latent), latent, logvar


class ProjectTextEncoder(nn.Module):
    """Small trainable prompt encoder; tokenization is supplied by our own tokenizer."""

    def __init__(self, vocab_size: int = 8192, max_tokens: int = 128, dim: int = 256):
        super().__init__()
        self.max_tokens = max_tokens
        self.token = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Parameter(torch.zeros(1, max_tokens, dim))
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        token_ids = token_ids[:, : self.max_tokens]
        padding = token_ids.eq(0)
        x = self.token(token_ids) + self.position[:, : token_ids.shape[1]]
        x = self.encoder(x, src_key_padding_mask=padding)
        return self.norm(x), padding


class MultiReferenceEncoder(nn.Module):
    """Shared lightweight image encoder with explicit per-reference role embeddings."""

    def __init__(self, dim: int = 256, max_references: int = 5):
        super().__init__()
        self.max_references = max_references
        self.image = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.project = nn.Linear(128, dim)
        self.role = nn.Parameter(torch.randn(1, max_references, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, references: Tensor, reference_mask: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        # references [B,R,3,H,W]; mask True means a real reference, False means padding.
        batch, count, channels, height, width = references.shape
        if count < 1 or count > self.max_references or channels != 3:
            raise ValueError("Reference tensor must contain 1..5 RGB images.")
        if reference_mask is None:
            reference_mask = torch.ones(batch, count, device=references.device, dtype=torch.bool)
        if reference_mask.shape != (batch, count):
            raise ValueError("reference_mask must have shape [batch, reference_count].")
        flat = references.reshape(batch * count, channels, height, width)
        features = self.image(flat).flatten(2).transpose(1, 2)
        features = self.project(features).reshape(batch, count, 64, -1)
        tokens = self.norm(features + self.role[:, :count]).reshape(batch, count * 64, -1)
        token_padding = (~reference_mask.bool()).unsqueeze(-1).expand(batch, count, 64).reshape(batch, count * 64)
        return tokens, token_padding


class FactorizedVideoBlock(nn.Module):
    """Factorized temporal attention + spatial convolution + text/reference cross-attention."""

    def __init__(self, dim: int = 256, heads: int = 4):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.spatial_norm = nn.GroupNorm(8, dim)
        self.spatial_depthwise = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.spatial_pointwise = nn.Conv2d(dim, dim, 1)
        self.cross_q = nn.LayerNorm(dim)
        self.cross_kv = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim)
        )

    def forward(self, x: Tensor, context: Tensor, context_padding: Tensor) -> Tensor:
        # x [B,T,H,W,D]; temporal attention runs independently at each spatial location.
        batch, time, height, width, dim = x.shape
        temporal = x.permute(0, 2, 3, 1, 4).reshape(batch * height * width, time, dim)
        temporal_norm = self.temporal_norm(temporal)
        temporal, _ = self.temporal(temporal_norm, temporal_norm, temporal_norm, need_weights=False)
        x = x + temporal.reshape(batch, height, width, time, dim).permute(0, 3, 1, 2, 4)

        spatial = x.permute(0, 1, 4, 2, 3).reshape(batch * time, dim, height, width)
        spatial = self.spatial_depthwise(self.spatial_norm(spatial))
        spatial = self.spatial_pointwise(F.gelu(spatial))
        x = x + spatial.reshape(batch, time, dim, height, width).permute(0, 1, 3, 4, 2)

        query = self.cross_q(x.reshape(batch, time * height * width, dim))
        keys = self.cross_kv(context)
        attended, _ = self.cross(query, keys, keys, key_padding_mask=context_padding, need_weights=False)
        x = x + attended.reshape(batch, time, height, width, dim)
        return x + self.mlp(self.mlp_norm(x))


class ProjectVideoDenoiser(nn.Module):
    def __init__(self, latent_channels: int = 4, dim: int = 256, layers: int = 6):
        super().__init__()
        self.input = nn.Conv3d(latent_channels, dim, 1)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.blocks = nn.ModuleList([FactorizedVideoBlock(dim) for _ in range(layers)])
        self.output_norm = nn.GroupNorm(8, dim)
        self.output = nn.Conv3d(dim, latent_channels, 1)

    @staticmethod
    def timestep_embedding(timestep: Tensor, dim: int) -> Tensor:
        half = dim // 2
        scale = torch.exp(
            torch.arange(half, device=timestep.device, dtype=torch.float32)
            * (-math.log(10000.0) / max(1, half - 1))
        )
        phase = timestep.float().reshape(-1, 1) * scale.reshape(1, -1)
        return torch.cat([phase.sin(), phase.cos()], dim=1)

    def forward(self, noisy_latent: Tensor, timestep: Tensor, context: Tensor,
                context_padding: Tensor) -> Tensor:
        x = self.input(noisy_latent)
        time = self.time_mlp(self.timestep_embedding(timestep, x.shape[1]))
        x = x + time[:, :, None, None, None]
        x = x.permute(0, 2, 3, 4, 1)
        for block in self.blocks:
            x = block(x, context, context_padding)
        x = x.permute(0, 4, 1, 2, 3)
        return self.output(F.silu(self.output_norm(x)))


class LegacyVideoCore(nn.Module):
    """Project-owned text + multi-reference + temporal latent video model."""

    def __init__(self, vocab_size: int = 8192, dim: int = 256, layers: int = 6):
        super().__init__()
        self.autoencoder = VideoAutoencoder()
        self.text_encoder = ProjectTextEncoder(vocab_size=vocab_size, dim=dim)
        self.reference_encoder = MultiReferenceEncoder(dim=dim)
        self.denoiser = ProjectVideoDenoiser(dim=dim, layers=layers)

    def predict_noise(self, noisy_latent: Tensor, timestep: Tensor,
                      prompt_tokens: Tensor, references: Tensor,
                      reference_mask: Optional[Tensor] = None) -> Tensor:
        text, text_padding = self.text_encoder(prompt_tokens)
        reference_tokens, reference_padding = self.reference_encoder(references, reference_mask)
        context = torch.cat([text, reference_tokens], dim=1)
        context_padding = torch.cat([text_padding, reference_padding], dim=1)
        return self.denoiser(noisy_latent, timestep, context, context_padding)

"""Latent codec for DEGLC++.

Compresses variable-length hidden states from transformer layers into
fixed-size communication packets, and decodes/fuses incoming packets
back into the receiver's representation space.

Two encoding strategies:
  1. MeanPool + MLP: Simple mean pooling over sequence dim + 2-layer MLP
  2. Resampler + MLP: Lightweight perceiver-style resampler with learnable queries

Decoding via:
  1. Gated Residual Adapter: Additive gated fusion
  2. Cross-Attention: Full cross-attention fusion into receiver hidden states
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

logger = logging.getLogger(__name__)


@dataclass
class LatentCodecConfig:
    """Configuration for the latent codec."""
    hidden_dim: int = 4096        # Backbone hidden dimension
    latent_dim: int = 256         # Compressed latent packet dimension
    num_export_layers: int = 4    # Number of layers to aggregate
    encoder_type: str = "meanpool"  # "meanpool" or "resampler"
    decoder_type: str = "gated_residual"  # "gated_residual" or "cross_attention"
    # Resampler settings
    num_queries: int = 8
    num_resampler_heads: int = 8
    resampler_layers: int = 2
    # Cross-attention decoder settings
    num_cross_attn_heads: int = 8
    # MLP settings
    mlp_hidden_mult: int = 2
    dropout: float = 0.1
    # Variable-size packets (ablation)
    variable_size: bool = False
    min_latent_dim: int = 64
    max_latent_dim: int = 512


class LatentEncoder(nn.Module):
    """Encodes hidden states from multiple transformer layers into a fixed-size latent packet."""

    def __init__(self, config: LatentCodecConfig):
        super().__init__()
        self.config = config

        # Layer aggregation: project each layer's hidden states then combine
        self.layer_projs = nn.ModuleList([
            nn.Linear(config.hidden_dim, config.hidden_dim)
            for _ in range(config.num_export_layers)
        ])
        self.layer_weights = nn.Parameter(torch.ones(config.num_export_layers) / config.num_export_layers)

        if config.encoder_type == "meanpool":
            self._build_meanpool_encoder()
        elif config.encoder_type == "resampler":
            self._build_resampler_encoder()
        else:
            raise ValueError(f"Unknown encoder type: {config.encoder_type}")

    def _build_meanpool_encoder(self):
        """Mean-pool over sequence dimension + 2-layer MLP."""
        cfg = self.config
        mlp_hidden = cfg.hidden_dim * cfg.mlp_hidden_mult
        self.encoder_mlp = nn.Sequential(
            nn.Linear(cfg.hidden_dim, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(mlp_hidden, cfg.latent_dim),
            nn.LayerNorm(cfg.latent_dim),
        )

    def _build_resampler_encoder(self):
        """Perceiver-style resampler with learnable queries."""
        cfg = self.config

        # Learnable query tokens
        self.queries = nn.Parameter(torch.randn(cfg.num_queries, cfg.hidden_dim) * 0.02)

        # Cross-attention layers
        self.resampler_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=cfg.hidden_dim,
                nhead=cfg.num_resampler_heads,
                dim_feedforward=cfg.hidden_dim * cfg.mlp_hidden_mult,
                dropout=cfg.dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(cfg.resampler_layers)
        ])

        # Final projection from resampled tokens to latent
        self.resampler_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim * cfg.num_queries, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
            nn.LayerNorm(cfg.latent_dim),
        )

    def aggregate_layers(
        self, hidden_states: dict[int, torch.Tensor]
    ) -> torch.Tensor:
        """Aggregate hidden states from multiple layers.

        Args:
            hidden_states: dict mapping layer_idx -> (B, T, D)

        Returns:
            (B, T, D) weighted sum of projected layer hidden states
        """
        proj_dtype = self.layer_projs[0].weight.dtype
        proj_device = self.layer_projs[0].weight.device

        weights = F.softmax(self.layer_weights, dim=0).to(device=proj_device, dtype=proj_dtype)
        layer_tensors = list(hidden_states.values())

        assert len(layer_tensors) <= len(self.layer_projs), \
            f"Got {len(layer_tensors)} layers but only {len(self.layer_projs)} projections"

        aggregated = torch.zeros_like(layer_tensors[0], device=proj_device, dtype=proj_dtype)
        for i, (proj, h) in enumerate(zip(self.layer_projs, layer_tensors)):
            h = h.to(device=proj.weight.device, dtype=proj.weight.dtype)
            aggregated = aggregated + weights[i] * proj(h)

        return aggregated

    def forward(
        self,
        hidden_states: dict[int, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode hidden states into a latent packet.

        Args:
            hidden_states: dict mapping layer_idx -> (B, T, D)
            attention_mask: (B, T) optional mask

        Returns:
            (B, latent_dim) compressed latent packet
        """
        # Aggregate across layers
        h = self.aggregate_layers(hidden_states)  # (B, T, D)

        if self.config.encoder_type == "meanpool":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
                h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                h = h.mean(dim=1)  # (B, D)
            latent = self.encoder_mlp(h)  # (B, latent_dim)

        elif self.config.encoder_type == "resampler":
            B = h.shape[0]
            queries = repeat(self.queries, "Q D -> B Q D", B=B)

            for layer in self.resampler_layers:
                queries = layer(queries, h)  # (B, Q, D)

            queries_flat = rearrange(queries, "B Q D -> B (Q D)")
            latent = self.resampler_proj(queries_flat)  # (B, latent_dim)

        return latent


class LatentDecoder(nn.Module):
    """Decodes/fuses incoming latent packets back into receiver hidden states."""

    def __init__(self, config: LatentCodecConfig):
        super().__init__()
        self.config = config

        if config.decoder_type == "gated_residual":
            self._build_gated_residual()
        elif config.decoder_type == "cross_attention":
            self._build_cross_attention()
        else:
            raise ValueError(f"Unknown decoder type: {config.decoder_type}")

    def _build_gated_residual(self):
        """Gated residual adapter for fusing latent into hidden states."""
        cfg = self.config
        # Project latent back to hidden dim
        self.latent_proj = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        # Learnable gate
        self.gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.Sigmoid(),
        )
        self.layer_norm = nn.LayerNorm(cfg.hidden_dim)

    def _build_cross_attention(self):
        """Cross-attention for fusing latent into hidden states."""
        cfg = self.config
        # Project latent to sequence of key-value pairs
        self.latent_to_kv = nn.Linear(cfg.latent_dim, cfg.hidden_dim * 2)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.hidden_dim,
            num_heads=cfg.num_cross_attn_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * cfg.mlp_hidden_mult),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim * cfg.mlp_hidden_mult, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )
        self.norm1 = nn.LayerNorm(cfg.hidden_dim)
        self.norm2 = nn.LayerNorm(cfg.hidden_dim)
        self.gate = nn.Parameter(torch.zeros(1))  # Start with no effect

    def forward(
        self,
        receiver_hidden: torch.Tensor,  # (B, T, D)
        latent_packet: torch.Tensor,     # (B, latent_dim) or (B, N, latent_dim)
    ) -> torch.Tensor:
        """Fuse latent packet into receiver's hidden states.

        Returns:
            (B, T, D) fused hidden states
        """
        target_dtype = next(self.parameters()).dtype
        target_device = next(self.parameters()).device
        receiver_hidden = receiver_hidden.to(device=target_device, dtype=target_dtype)
        latent_packet = latent_packet.to(device=target_device, dtype=target_dtype)

        if self.config.decoder_type == "gated_residual":
            return self._decode_gated_residual(receiver_hidden, latent_packet)
        else:
            return self._decode_cross_attention(receiver_hidden, latent_packet)

    def _decode_gated_residual(
        self, receiver_hidden: torch.Tensor, latent_packet: torch.Tensor
    ) -> torch.Tensor:
        """Gated residual fusion."""
        B, T, D = receiver_hidden.shape

        # Project latent to hidden dim and broadcast across sequence
        if latent_packet.dim() == 2:
            latent_proj = self.latent_proj(latent_packet)  # (B, D)
            latent_proj = latent_proj.unsqueeze(1).expand(-1, T, -1)  # (B, T, D)
        else:
            latent_proj = self.latent_proj(latent_packet)  # (B, N, D)
            latent_proj = latent_proj.mean(dim=1, keepdim=True).expand(-1, T, -1)

        # Compute gate
        gate_input = torch.cat([receiver_hidden, latent_proj], dim=-1)  # (B, T, 2D)
        gate = self.gate(gate_input)  # (B, T, D)

        # Gated residual
        fused = receiver_hidden + gate * latent_proj
        return self.layer_norm(fused)

    def _decode_cross_attention(
        self, receiver_hidden: torch.Tensor, latent_packet: torch.Tensor
    ) -> torch.Tensor:
        """Cross-attention fusion."""
        B, T, D = receiver_hidden.shape

        # Project latent to key-value pairs
        if latent_packet.dim() == 2:
            latent_packet = latent_packet.unsqueeze(1)  # (B, 1, latent_dim)

        kv = self.latent_to_kv(latent_packet)  # (B, N, 2*D)
        k, v = kv.chunk(2, dim=-1)  # (B, N, D) each

        # Cross attention
        h = self.norm1(receiver_hidden)
        attn_out, _ = self.cross_attn(h, k, v)
        receiver_hidden = receiver_hidden + torch.sigmoid(self.gate) * attn_out

        # FFN
        h = self.norm2(receiver_hidden)
        receiver_hidden = receiver_hidden + torch.sigmoid(self.gate) * self.ffn(h)

        return receiver_hidden


class LatentCodec(nn.Module):
    """Complete latent codec: encoder + decoder.

    Compresses hidden states from sender into fixed-size latent packets
    and fuses them into receiver's hidden states.
    """

    def __init__(self, config: LatentCodecConfig):
        super().__init__()
        self.config = config
        self.encoder = LatentEncoder(config)
        self.decoder = LatentDecoder(config)

    def encode(
        self,
        hidden_states: dict[int, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode sender hidden states into latent packet."""
        return self.encoder(hidden_states, attention_mask)

    def decode(
        self,
        receiver_hidden: torch.Tensor,
        latent_packet: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse latent packet into receiver hidden states."""
        return self.decoder(receiver_hidden, latent_packet)

    def get_latent_bytes(self, latent: torch.Tensor) -> int:
        """Compute bytes of latent data (for cost computation)."""
        return latent.numel() * latent.element_size()

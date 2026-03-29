"""Audit head for DEGLC++.

Converts latent messages into short natural-language rationales so the
system remains partially interpretable. When a LATENT or HYBRID message
is sent, the audit head generates a brief text explanation of the
latent content.

Architecture: Lightweight decoder that takes the latent packet and
generates a short text rationale using the backbone's vocabulary.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class AuditHeadConfig:
    """Configuration for the audit head."""
    latent_dim: int = 256
    hidden_dim: int = 4096
    vocab_size: int = 32000
    max_audit_tokens: int = 32
    num_layers: int = 2
    num_heads: int = 8
    dropout: float = 0.1
    # Training
    audit_loss_weight: float = 0.1
    # Faithfulness reward bonus
    faithfulness_bonus: float = 0.05


class AuditHead(nn.Module):
    """Generates short natural-language explanations from latent packets.

    Given a latent message packet, produces a brief text rationale that
    explains the content of the latent communication. This enables
    partial interpretability of the latent channel.

    Training signal comes from:
    1. Teacher-forced generation with reference rationales (Stage 1)
    2. BLEU/ROUGE-based faithfulness reward (Stage 2)
    """

    def __init__(self, config: AuditHeadConfig):
        super().__init__()
        self.config = config

        # Project latent to initial hidden state
        self.latent_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )

        # Small autoregressive decoder for generating audit text
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 2,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.num_layers
        )

        # Token embeddings for autoregressive generation
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_embedding = nn.Embedding(config.max_audit_tokens, config.hidden_dim)

        # Output projection to vocab
        self.output_proj = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # Layer norm
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        latent_packet: torch.Tensor,                # (B, latent_dim)
        target_ids: Optional[torch.Tensor] = None,  # (B, T) for teacher forcing
    ) -> dict:
        """Forward pass for audit head.

        If target_ids is provided, runs teacher-forced generation and returns loss.
        Otherwise, runs autoregressive generation.

        Returns dict with:
            - logits: (B, T, V) if teacher forcing
            - loss: scalar if teacher forcing
            - generated_ids: (B, T) if autoregressive
        """
        B = latent_packet.shape[0]
        target_device = self.latent_proj[0].weight.device
        target_dtype = self.latent_proj[0].weight.dtype
        latent_packet = latent_packet.to(device=target_device, dtype=target_dtype)
        device = latent_packet.device

        if target_ids is not None:
            target_ids = target_ids.to(device=device, dtype=torch.long)

        # Project latent to memory for decoder cross-attention
        memory = self.latent_proj(latent_packet).unsqueeze(1)  # (B, 1, D)

        if target_ids is not None:
            return self._teacher_forced(memory, target_ids)
        else:
            return self._autoregressive(memory, B, device)

    def _teacher_forced(
        self, memory: torch.Tensor, target_ids: torch.Tensor
    ) -> dict:
        """Teacher-forced generation for training."""
        B, T = target_ids.shape
        device = target_ids.device

        # Embed target tokens
        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        tgt = self.token_embedding(target_ids) + self.pos_embedding(positions)

        # Causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=device)

        # Decode
        decoded = self.decoder(tgt, memory, tgt_mask=causal_mask)
        decoded = self.norm(decoded)
        logits = self.output_proj(decoded)  # (B, T, V)

        # Compute loss (shift by 1)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = target_ids[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def _autoregressive(
        self, memory: torch.Tensor, B: int, device: torch.device
    ) -> dict:
        """Autoregressive generation of audit text."""
        max_len = self.config.max_audit_tokens

        # Start with BOS token (assume id=1)
        generated = torch.ones(B, 1, dtype=torch.long, device=device)

        for step in range(max_len - 1):
            T = generated.shape[1]
            positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            tgt = self.token_embedding(generated) + self.pos_embedding(positions)

            causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=device)
            decoded = self.decoder(tgt, memory, tgt_mask=causal_mask)
            decoded = self.norm(decoded)
            logits = self.output_proj(decoded[:, -1:, :])  # (B, 1, V)

            next_token = logits.argmax(dim=-1)  # (B, 1)
            generated = torch.cat([generated, next_token], dim=1)

            # Stop if all sequences have generated EOS (assume id=2)
            if (next_token == 2).all():
                break

        return {"generated_ids": generated}

    def compute_faithfulness_score(
        self,
        generated_text: list[str],
        reference_text: list[str],
    ) -> torch.Tensor:
        """Compute a faithfulness score between generated audit text and reference.

        Uses simple token overlap (F1) as a proxy for faithfulness.
        More sophisticated metrics (BLEU, ROUGE, BERTScore) can be used.

        Returns:
            (B,) faithfulness scores in [0, 1]
        """
        scores = []
        for gen, ref in zip(generated_text, reference_text):
            gen_tokens = set(gen.lower().split())
            ref_tokens = set(ref.lower().split())
            if len(gen_tokens) == 0 or len(ref_tokens) == 0:
                scores.append(0.0)
                continue
            overlap = gen_tokens & ref_tokens
            precision = len(overlap) / len(gen_tokens) if gen_tokens else 0
            recall = len(overlap) / len(ref_tokens) if ref_tokens else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            scores.append(f1)
        return torch.tensor(scores)

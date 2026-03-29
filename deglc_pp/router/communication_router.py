"""Differentiable communication controller for DEGLC++.

The router decides at every communication step what mode to use:
  0 = SILENT  (no communication)
  1 = TEXT    (natural-language tokens)
  2 = LATENT  (compressed hidden-state packet)
  3 = HYBRID  (latent + short text explanation)

Conditioned on features:
  - Next-token entropy
  - Top-1/top-2 logit margin
  - Hidden-state norm statistics (mean, std)
  - Timestep index (normalized)
  - Role embedding
  - Remaining token budget (normalized)
  - Recent reward history (mean of last K)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class CommMode(IntEnum):
    """Communication modes."""
    SILENT = 0
    TEXT = 1
    LATENT = 2
    HYBRID = 3


@dataclass
class RouterConfig:
    """Configuration for the communication router."""
    hidden_dim: int = 128
    num_features: int = 9  # entropy, margin, norm_mean, norm_std, timestep, role, budget, reward_mean, reward_std
    num_modes: int = 4
    num_roles: int = 8
    role_embed_dim: int = 16
    num_layers: int = 3
    dropout: float = 0.1
    temperature: float = 1.0
    # Gumbel-Softmax settings
    use_gumbel: bool = True
    gumbel_hard: bool = True
    gumbel_tau_start: float = 2.0
    gumbel_tau_end: float = 0.5
    gumbel_anneal_steps: int = 10000
    # Per-edge routing: if True, routing decision depends on (sender, receiver) pair
    per_edge: bool = True
    edge_embed_dim: int = 16
    max_agents: int = 8


class CommunicationRouter(nn.Module):
    """Differentiable communication router that selects communication mode.

    Takes in per-agent features and produces a categorical distribution over
    communication modes. Uses Gumbel-Softmax for differentiable sampling during
    training and argmax during inference.
    """

    def __init__(self, config: RouterConfig):
        super().__init__()
        self.config = config
        self._step = 0

        # Role embedding
        self.role_embedding = nn.Embedding(config.num_roles, config.role_embed_dim)

        # Edge embedding for per-edge routing
        if config.per_edge:
            self.sender_embed = nn.Embedding(config.max_agents, config.edge_embed_dim)
            self.receiver_embed = nn.Embedding(config.max_agents, config.edge_embed_dim)
            extra_dim = 2 * config.edge_embed_dim
        else:
            extra_dim = 0

        # Input features: scalar features + role embedding + optional edge embedding
        # Scalar features: entropy, margin, norm_mean, norm_std, timestep, budget, reward_mean, reward_std
        num_scalar = 8
        input_dim = num_scalar + config.role_embed_dim + extra_dim

        # MLP network
        layers = []
        dims = [input_dim] + [config.hidden_dim] * config.num_layers + [config.num_modes]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # No activation/dropout on last layer
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(config.dropout))
        self.mlp = nn.Sequential(*layers)

        # Learnable mode-specific cost biases (start neutral, let training decide)
        self.mode_cost_bias = nn.Parameter(torch.zeros(config.num_modes))

    def get_gumbel_tau(self) -> float:
        """Anneal Gumbel-Softmax temperature."""
        cfg = self.config
        progress = min(1.0, self._step / max(1, cfg.gumbel_anneal_steps))
        tau = cfg.gumbel_tau_start + (cfg.gumbel_tau_end - cfg.gumbel_tau_start) * progress
        return tau

    def build_feature_vector(
        self,
        entropy: torch.Tensor,         # (B,)
        logit_margin: torch.Tensor,     # (B,)
        hidden_norm_mean: torch.Tensor, # (B,)
        hidden_norm_std: torch.Tensor,  # (B,)
        timestep: torch.Tensor,         # (B,) normalized 0-1
        role_ids: torch.Tensor,         # (B,) integer role IDs
        remaining_budget: torch.Tensor, # (B,) normalized 0-1
        reward_mean: torch.Tensor,      # (B,) mean of recent rewards
        reward_std: torch.Tensor,       # (B,) std of recent rewards
        sender_ids: Optional[torch.Tensor] = None,  # (B,) for per-edge routing
        receiver_ids: Optional[torch.Tensor] = None, # (B,) for per-edge routing
    ) -> torch.Tensor:
        """Build the feature vector for the router MLP.

        Returns: (B, input_dim) feature tensor
        """
        target_device = self.role_embedding.weight.device
        target_dtype = self.role_embedding.weight.dtype

        entropy = entropy.to(device=target_device, dtype=target_dtype)
        logit_margin = logit_margin.to(device=target_device, dtype=target_dtype)
        hidden_norm_mean = hidden_norm_mean.to(device=target_device, dtype=target_dtype)
        hidden_norm_std = hidden_norm_std.to(device=target_device, dtype=target_dtype)
        timestep = timestep.to(device=target_device, dtype=target_dtype)
        remaining_budget = remaining_budget.to(device=target_device, dtype=target_dtype)
        reward_mean = reward_mean.to(device=target_device, dtype=target_dtype)
        reward_std = reward_std.to(device=target_device, dtype=target_dtype)
        role_ids = role_ids.to(device=target_device, dtype=torch.long)

        # Stack scalar features: (B, 8)
        scalars = torch.stack([
            entropy, logit_margin, hidden_norm_mean, hidden_norm_std,
            timestep, remaining_budget, reward_mean, reward_std,
        ], dim=-1)

        # Role embedding: (B, role_embed_dim)
        role_emb = self.role_embedding(role_ids)

        parts = [scalars, role_emb]

        # Edge embeddings
        if self.config.per_edge:
            if sender_ids is None:
                sender_ids = torch.zeros(scalars.shape[0], dtype=torch.long, device=scalars.device)
            if receiver_ids is None:
                receiver_ids = torch.zeros(scalars.shape[0], dtype=torch.long, device=scalars.device)
            sender_ids = sender_ids.to(device=target_device, dtype=torch.long)
            receiver_ids = receiver_ids.to(device=target_device, dtype=torch.long)
            s_emb = self.sender_embed(sender_ids)    # (B, edge_embed_dim)
            r_emb = self.receiver_embed(receiver_ids) # (B, edge_embed_dim)
            parts.extend([s_emb, r_emb])

        return torch.cat(parts, dim=-1)  # (B, input_dim)

    def forward(
        self,
        entropy: torch.Tensor,
        logit_margin: torch.Tensor,
        hidden_norm_mean: torch.Tensor,
        hidden_norm_std: torch.Tensor,
        timestep: torch.Tensor,
        role_ids: torch.Tensor,
        remaining_budget: torch.Tensor,
        reward_mean: torch.Tensor,
        reward_std: torch.Tensor,
        sender_ids: Optional[torch.Tensor] = None,
        receiver_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        """Forward pass producing communication mode selection.

        Returns dict with:
            - mode_probs: (B, 4) probability distribution over modes
            - mode_onehot: (B, 4) one-hot (hard) or soft selection
            - mode_ids: (B,) selected mode indices
            - logits: (B, 4) raw logits
        """
        features = self.build_feature_vector(
            entropy, logit_margin, hidden_norm_mean, hidden_norm_std,
            timestep, role_ids, remaining_budget, reward_mean, reward_std,
            sender_ids, receiver_ids,
        )

        logits = self.mlp(features)  # (B, 4)
        logits = logits + self.mode_cost_bias  # Add learned cost bias

        # Compute probabilities
        mode_probs = F.softmax(logits / self.config.temperature, dim=-1)

        if self.training and self.config.use_gumbel:
            tau = self.get_gumbel_tau()
            mode_onehot = F.gumbel_softmax(
                logits, tau=tau, hard=self.config.gumbel_hard, dim=-1
            )
            mode_ids = mode_onehot.argmax(dim=-1)
            self._step += 1
        else:
            mode_ids = logits.argmax(dim=-1)
            mode_onehot = F.one_hot(mode_ids, num_classes=self.config.num_modes).float()

        return {
            "mode_probs": mode_probs,
            "mode_onehot": mode_onehot,
            "mode_ids": mode_ids,
            "logits": logits,
        }

    def compute_communication_cost(
        self,
        mode_onehot: torch.Tensor,
        text_tokens_used: torch.Tensor,
        latent_bytes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted communication cost for reward computation.

        Args:
            mode_onehot: (B, 4) selected modes
            text_tokens_used: (B,) number of text tokens used
            latent_bytes: (B,) bytes of latent data transmitted

        Returns:
            (B,) scalar communication cost per example
        """
        # Mode-specific base costs
        _all_costs = [0.0, 1.0, 0.5, 1.5]  # SILENT, TEXT, LATENT, HYBRID
        mode_costs = torch.tensor(
            _all_costs[:mode_onehot.shape[-1]],
            device=mode_onehot.device, dtype=mode_onehot.dtype,
        )
        base_cost = (mode_onehot * mode_costs).sum(dim=-1)  # (B,)

        # Token usage cost (normalized)
        token_cost = text_tokens_used.float() / 512.0

        # Latent bandwidth cost (normalized)
        latent_cost = latent_bytes.float() / 1024.0

        # Total communication cost
        total_cost = base_cost + 0.5 * token_cost + 0.3 * latent_cost
        return total_cost


class EntropyOnlyRouter(CommunicationRouter):
    """Ablation: Router that only uses entropy as input feature.

    All other features are zeroed out to test the importance of
    the full multi-feature conditioning.
    """

    def build_feature_vector(self, entropy, logit_margin, hidden_norm_mean,
                              hidden_norm_std, timestep, role_ids,
                              remaining_budget, reward_mean, reward_std,
                              sender_ids=None, receiver_ids=None):
        """Override to zero out non-entropy features."""
        B = entropy.shape[0]
        device = entropy.device
        zeros = torch.zeros(B, device=device)
        return super().build_feature_vector(
            entropy=entropy,
            logit_margin=zeros,
            hidden_norm_mean=zeros,
            hidden_norm_std=zeros,
            timestep=zeros,
            role_ids=role_ids,  # Keep role for shape compatibility
            remaining_budget=zeros,
            reward_mean=zeros,
            reward_std=zeros,
            sender_ids=sender_ids,
            receiver_ids=receiver_ids,
        )


class PerAgentRouter(CommunicationRouter):
    """Ablation: Per-agent routing (no edge-level conditioning).

    Same architecture but without sender/receiver embeddings.
    """

    def __init__(self, config: RouterConfig):
        config = RouterConfig(**{**config.__dict__, "per_edge": False})
        super().__init__(config)

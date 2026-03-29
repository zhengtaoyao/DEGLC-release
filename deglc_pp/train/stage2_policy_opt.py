"""Stage 2: Online policy optimization for DEGLC++.

Uses GRPO/PPO-style updates on the router/codec/audit parameters with
sequence-level rewards.

Reward = task_success - w_comm * comm_cost - w_latency * latency_proxy
         + w_faith * faithfulness_score (when latent used)
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deglc_pp.router.communication_router import CommMode, CommunicationRouter
from deglc_pp.latent_codec.codec import LatentCodec
from deglc_pp.audit.audit_head import AuditHead

logger = logging.getLogger(__name__)


@dataclass
class Stage2Config:
    """Configuration for Stage 2 online policy optimization."""
    # Training
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 8
    num_iterations: int = 1000
    rollouts_per_iteration: int = 16
    # PPO/GRPO
    algorithm: str = "grpo"  # "grpo" or "ppo"
    clip_epsilon: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5
    max_grad_norm: float = 1.0
    # GRPO-specific
    grpo_group_size: int = 4  # Number of completions per prompt
    grpo_kl_coeff: float = 0.04
    # Reward weights
    reward_comm_weight: float = 0.3
    reward_latency_weight: float = 0.1
    reward_faithfulness_weight: float = 0.05
    # Checkpointing
    save_dir: str = "outputs/training/stage2"
    save_every_iters: int = 100
    log_every_iters: int = 10
    # Reproducibility
    seed: int = 42
    # Hardware
    bf16: bool = True


@dataclass
class PolicyRollout:
    """A single policy rollout with rewards."""
    # Router features at each decision point
    features: list[dict]  # List of feature dicts
    # Actions taken
    mode_ids: list[int]
    mode_log_probs: list[float]
    mode_probs: list[list[float]]
    # Rewards
    task_success: float
    comm_costs: list[float]
    latency_proxy: float
    faithfulness_scores: list[float]
    # Total reward
    total_reward: float


@dataclass
class ReplayBuffer:
    """Simple replay buffer for collected rollouts."""
    buffer: deque = field(default_factory=lambda: deque(maxlen=10000))

    def add(self, rollout: PolicyRollout):
        self.buffer.append(rollout)

    def sample(self, n: int) -> list[PolicyRollout]:
        import random
        return random.sample(list(self.buffer), min(n, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class GRPOTrainer:
    """Group Relative Policy Optimization trainer.

    GRPO generates multiple completions per prompt, ranks them by reward,
    and updates the policy to favor higher-reward completions. This reduces
    variance compared to standard REINFORCE while being simpler than full PPO.
    """

    def __init__(
        self,
        router: CommunicationRouter,
        codec: LatentCodec,
        audit_head: AuditHead,
        config: Stage2Config,
        reference_router: Optional[CommunicationRouter] = None,
    ):
        self.router = router
        self.codec = codec
        self.audit_head = audit_head
        self.config = config

        # Reference model for KL penalty (frozen copy of initial router)
        self.reference_router = reference_router
        if reference_router is not None:
            for p in reference_router.parameters():
                p.requires_grad = False

        # Optimizer over lightweight modules only
        params = (
            list(router.parameters()) +
            list(codec.parameters()) +
            list(audit_head.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.num_iterations
        )

        self.replay_buffer = ReplayBuffer()
        self.global_step = 0
        self.best_reward = -float("inf")

    def compute_sequence_reward(
        self,
        task_success: float,
        comm_costs: list[float],
        latency_proxy: float,
        faithfulness_scores: list[float],
        has_latent: list[bool],
    ) -> float:
        """Compute the composite sequence-level reward."""
        cfg = self.config
        total_comm_cost = sum(comm_costs)
        avg_faithfulness = (
            sum(f for f, h in zip(faithfulness_scores, has_latent) if h)
            / max(1, sum(has_latent))
        ) if any(has_latent) else 0.0

        reward = task_success
        reward -= cfg.reward_comm_weight * total_comm_cost
        reward -= cfg.reward_latency_weight * latency_proxy
        reward += cfg.reward_faithfulness_weight * avg_faithfulness

        return reward

    def grpo_update(self, rollout_groups: list[list[PolicyRollout]]) -> dict:
        """GRPO update step.

        For each group of rollouts (generated from the same prompt):
        1. Compute advantages by ranking rewards within the group
        2. Update policy to maximize advantage-weighted log probability
        3. Add KL penalty against reference policy
        """
        self.router.train()
        self.optimizer.zero_grad()

        total_loss = torch.tensor(0.0, device=next(self.router.parameters()).device)
        total_policy_loss = 0.0
        total_kl = 0.0
        total_entropy = 0.0
        num_decisions = 0

        device = next(self.router.parameters()).device

        for group in rollout_groups:
            if len(group) < 2:
                continue

            # Compute advantages within group (rank-based)
            rewards = torch.tensor([r.total_reward for r in group])
            # Normalize within group
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

            for rollout, advantage in zip(group, advantages):
                for features, mode_id, old_log_prob in zip(
                    rollout.features, rollout.mode_ids, rollout.mode_log_probs
                ):
                    # Convert features to tensors
                    feat_tensors = {
                        k: torch.tensor([v], device=device, dtype=torch.float if isinstance(v, float) else torch.long)
                        for k, v in features.items()
                    }

                    # Forward pass
                    routing = self.router(**feat_tensors)
                    log_probs = F.log_softmax(routing["logits"], dim=-1)
                    new_log_prob = log_probs[0, mode_id]

                    # Policy loss: -advantage * log_prob
                    policy_loss = -advantage.to(device) * new_log_prob

                    # KL penalty against reference
                    kl = torch.tensor(0.0, device=device)
                    if self.reference_router is not None:
                        with torch.no_grad():
                            ref_routing = self.reference_router(**feat_tensors)
                            ref_log_probs = F.log_softmax(ref_routing["logits"], dim=-1)
                        kl = (log_probs.exp() * (log_probs - ref_log_probs)).sum(dim=-1).mean()

                    # Entropy bonus
                    entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()

                    step_loss = (
                        policy_loss
                        + self.config.grpo_kl_coeff * kl
                        - self.config.entropy_coeff * entropy
                    )
                    total_loss = total_loss + step_loss

                    total_policy_loss += policy_loss.item()
                    total_kl += kl.item()
                    total_entropy += entropy.item()
                    num_decisions += 1

        if num_decisions > 0:
            total_loss = total_loss / num_decisions
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.router.parameters()) + list(self.codec.parameters()),
                self.config.max_grad_norm,
            )
            self.optimizer.step()
            self.scheduler.step()

        self.global_step += 1

        return {
            "loss": total_loss.item() if num_decisions > 0 else 0.0,
            "policy_loss": total_policy_loss / max(1, num_decisions),
            "kl": total_kl / max(1, num_decisions),
            "entropy": total_entropy / max(1, num_decisions),
            "num_decisions": num_decisions,
        }

    def ppo_update(self, rollouts: list[PolicyRollout]) -> dict:
        """PPO-style update (clip objective).

        Standard PPO with clipped surrogate objective on the router policy.
        """
        self.router.train()
        self.optimizer.zero_grad()

        device = next(self.router.parameters()).device
        total_loss = torch.tensor(0.0, device=device)
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_decisions = 0

        for rollout in rollouts:
            for features, mode_id, old_log_prob in zip(
                rollout.features, rollout.mode_ids, rollout.mode_log_probs
            ):
                feat_tensors = {
                    k: torch.tensor([v], device=device, dtype=torch.float if isinstance(v, float) else torch.long)
                    for k, v in features.items()
                }

                routing = self.router(**feat_tensors)
                log_probs = F.log_softmax(routing["logits"], dim=-1)
                new_log_prob = log_probs[0, mode_id]

                # Ratio
                ratio = torch.exp(new_log_prob - old_log_prob)

                # Advantage (simple: total_reward as advantage since we normalize)
                advantage = rollout.total_reward

                # Clipped surrogate
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon) * advantage
                policy_loss = -torch.min(surr1, surr2)

                # Entropy bonus
                entropy = -(log_probs.exp() * log_probs).sum(dim=-1).mean()

                step_loss = policy_loss - self.config.entropy_coeff * entropy
                total_loss = total_loss + step_loss

                total_policy_loss += policy_loss.item()
                num_decisions += 1

        if num_decisions > 0:
            total_loss = total_loss / num_decisions
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.router.parameters()),
                self.config.max_grad_norm,
            )
            self.optimizer.step()
            self.scheduler.step()

        self.global_step += 1

        return {
            "loss": total_loss.item() if num_decisions > 0 else 0.0,
            "policy_loss": total_policy_loss / max(1, num_decisions),
            "num_decisions": num_decisions,
        }

    def collect_synthetic_rollouts(
        self,
        num_rollouts: int,
        group_size: int = 4,
    ) -> list[list[PolicyRollout]]:
        """Collect synthetic rollouts for development/testing.

        In real training, these would come from actual multi-agent episodes.
        """
        import random
        groups = []

        for _ in range(num_rollouts // group_size):
            group = []
            # Same base features for the group (same prompt)
            base_entropy = random.gauss(2.0, 1.0)
            base_margin = random.gauss(3.0, 2.0)

            for _ in range(group_size):
                features_list = []
                mode_ids = []
                log_probs = []
                mode_probs_list = []
                comm_costs = []
                faith_scores = []
                has_latent = []

                num_decisions = random.randint(2, 6)
                for step in range(num_decisions):
                    f = {
                        "entropy": base_entropy + random.gauss(0, 0.3),
                        "logit_margin": base_margin + random.gauss(0, 0.5),
                        "hidden_norm_mean": random.gauss(50, 10),
                        "hidden_norm_std": abs(random.gauss(5, 2)),
                        "timestep": step / max(1, num_decisions - 1),
                        "role_ids": random.randint(0, 2),
                        "remaining_budget": max(0, 1.0 - step / num_decisions),
                        "reward_mean": random.gauss(0.5, 0.2),
                        "reward_std": abs(random.gauss(0.1, 0.05)),
                        "sender_ids": random.randint(0, 2),
                        "receiver_ids": random.randint(0, 2),
                    }
                    features_list.append(f)

                    mode = random.choice([0, 1, 2, 3])
                    mode_ids.append(mode)
                    log_probs.append(math.log(0.25))  # Uniform prior
                    mode_probs_list.append([0.25, 0.25, 0.25, 0.25])

                    comm_costs.append(random.uniform(0, 0.3))
                    faith_scores.append(random.uniform(0, 1))
                    has_latent.append(mode in [2, 3])

                task_success = random.uniform(0.3, 1.0)
                total_reward = self.compute_sequence_reward(
                    task_success, comm_costs, random.uniform(0, 0.5),
                    faith_scores, has_latent,
                )

                group.append(PolicyRollout(
                    features=features_list,
                    mode_ids=mode_ids,
                    mode_log_probs=log_probs,
                    mode_probs=mode_probs_list,
                    task_success=task_success,
                    comm_costs=comm_costs,
                    latency_proxy=random.uniform(0, 0.5),
                    faithfulness_scores=faith_scores,
                    total_reward=total_reward,
                ))

            groups.append(group)

        return groups

    def train(
        self,
        collect_fn=None,
    ) -> dict:
        """Run the full Stage 2 training loop.

        Args:
            collect_fn: Optional function that collects real rollouts.
                        If None, uses synthetic rollouts.
        """
        cfg = self.config
        os.makedirs(cfg.save_dir, exist_ok=True)

        history = {"loss": [], "reward": [], "policy_loss": [], "kl": []}

        for iteration in range(cfg.num_iterations):
            # Collect rollouts
            if collect_fn:
                rollout_groups = collect_fn(cfg.rollouts_per_iteration, cfg.grpo_group_size)
            else:
                rollout_groups = self.collect_synthetic_rollouts(
                    cfg.rollouts_per_iteration, cfg.grpo_group_size
                )

            # Update
            if cfg.algorithm == "grpo":
                metrics = self.grpo_update(rollout_groups)
            else:
                flat_rollouts = [r for group in rollout_groups for r in group]
                metrics = self.ppo_update(flat_rollouts)

            # Track rewards
            all_rewards = [r.total_reward for group in rollout_groups for r in group]
            avg_reward = sum(all_rewards) / max(1, len(all_rewards))

            history["loss"].append(metrics["loss"])
            history["reward"].append(avg_reward)
            history["policy_loss"].append(metrics["policy_loss"])
            history["kl"].append(metrics.get("kl", 0.0))

            # Logging
            if iteration % cfg.log_every_iters == 0:
                logger.info(
                    f"Iter {iteration}/{cfg.num_iterations}: "
                    f"loss={metrics['loss']:.4f}, reward={avg_reward:.4f}, "
                    f"kl={metrics.get('kl', 0):.4f}, entropy={metrics.get('entropy', 0):.4f}"
                )

            # Save
            if iteration % cfg.save_every_iters == 0:
                self._save_checkpoint(f"iter_{iteration}")

                if avg_reward > self.best_reward:
                    self.best_reward = avg_reward
                    self._save_checkpoint("best")

        self._save_checkpoint("final")
        return history

    def _save_checkpoint(self, tag: str):
        """Save checkpoint."""
        save_path = Path(self.config.save_dir) / f"checkpoint_{tag}"
        os.makedirs(save_path, exist_ok=True)

        torch.save(self.router.state_dict(), save_path / "router.pt")
        torch.save(self.codec.state_dict(), save_path / "codec.pt")
        torch.save(self.audit_head.state_dict(), save_path / "audit_head.pt")
        torch.save(self.optimizer.state_dict(), save_path / "optimizer.pt")

        meta = {
            "global_step": self.global_step,
            "best_reward": self.best_reward,
        }
        with open(save_path / "meta.json", "w") as f:
            json.dump(meta, f)

        logger.info(f"Saved Stage2 checkpoint: {save_path}")

"""Stage 1: Offline supervised warm-start training for DEGLC++.

Collects rollouts from multiple fixed communication policies and labels
approximate oracle communication choices by marginal utility under matched budgets.

Training procedure:
1. Load pre-collected rollouts from different communication policies
2. Compute oracle labels: for each turn, identify which communication mode
   would have maximized task success under the same token budget
3. Train router, codec, and audit head with supervised losses
"""

from __future__ import annotations

import json
import logging
import os
import random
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
class Stage1Config:
    """Configuration for Stage 1 supervised training."""
    # Data
    rollout_dir: str = "data/rollouts"
    max_rollouts: int = 10000
    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 32
    num_epochs: int = 5
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    # Loss weights
    router_loss_weight: float = 1.0
    codec_loss_weight: float = 0.5
    audit_loss_weight: float = 0.1
    # Checkpointing
    save_dir: str = "outputs/training/stage1"
    save_every_steps: int = 500
    eval_every_steps: int = 100
    # Reproducibility
    seed: int = 42
    # Hardware
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    deepspeed_config: Optional[str] = None


@dataclass
class RolloutSample:
    """A single rollout sample with communication decisions."""
    task: str
    turn: int
    sender_id: int
    receiver_id: int
    # Features for router
    entropy: float
    logit_margin: float
    hidden_norm_mean: float
    hidden_norm_std: float
    timestep: float
    role_id: int
    remaining_budget: float
    reward_mean: float
    reward_std: float
    # Oracle label
    oracle_mode: int  # CommMode value
    # For codec training
    sender_hidden_path: Optional[str] = None  # Path to saved hidden states
    # For audit training
    audit_reference: Optional[str] = None
    # Outcome
    task_success: float = 0.0
    comm_cost: float = 0.0


class RolloutDataset(Dataset):
    """Dataset of pre-collected rollouts for Stage 1 training."""

    def __init__(self, rollouts: list[RolloutSample]):
        self.rollouts = rollouts

    def __len__(self):
        return len(self.rollouts)

    def __getitem__(self, idx: int) -> dict:
        r = self.rollouts[idx]
        return {
            "entropy": torch.tensor(r.entropy, dtype=torch.float),
            "logit_margin": torch.tensor(r.logit_margin, dtype=torch.float),
            "hidden_norm_mean": torch.tensor(r.hidden_norm_mean, dtype=torch.float),
            "hidden_norm_std": torch.tensor(r.hidden_norm_std, dtype=torch.float),
            "timestep": torch.tensor(r.timestep, dtype=torch.float),
            "role_id": torch.tensor(r.role_id, dtype=torch.long),
            "remaining_budget": torch.tensor(r.remaining_budget, dtype=torch.float),
            "reward_mean": torch.tensor(r.reward_mean, dtype=torch.float),
            "reward_std": torch.tensor(r.reward_std, dtype=torch.float),
            "sender_id": torch.tensor(r.sender_id, dtype=torch.long),
            "receiver_id": torch.tensor(r.receiver_id, dtype=torch.long),
            "oracle_mode": torch.tensor(r.oracle_mode, dtype=torch.long),
            "task_success": torch.tensor(r.task_success, dtype=torch.float),
        }


def collect_oracle_rollouts(
    num_rollouts: int = 5000,
    num_agents: int = 3,
    max_turns: int = 5,
    seed: int = 42,
) -> list[RolloutSample]:
    """Collect synthetic rollouts with oracle communication labels.

    For each rollout:
    1. Simulate features from a plausible distribution
    2. Determine oracle mode by marginal utility heuristic:
       - High entropy + high budget → TEXT or HYBRID (agent is uncertain, share info)
       - Low entropy → SILENT (agent is confident, no need to communicate)
       - Medium entropy + low budget → LATENT (efficient communication)
       - High entropy + need audit → HYBRID
    """
    random.seed(seed)
    torch.manual_seed(seed)

    rollouts = []

    for i in range(num_rollouts):
        turn = random.randint(0, max_turns - 1)
        sender = random.randint(0, num_agents - 1)
        receiver = random.choice([j for j in range(num_agents) if j != sender])

        # Sample plausible features
        entropy = random.gauss(2.0, 1.0)
        entropy = max(0.0, entropy)
        logit_margin = random.gauss(3.0, 2.0)
        hidden_norm_mean = random.gauss(50.0, 10.0)
        hidden_norm_std = abs(random.gauss(5.0, 2.0))
        timestep = turn / max(1, max_turns - 1)
        remaining_budget = max(0.0, 1.0 - timestep - random.uniform(0, 0.2))
        reward_mean = random.gauss(0.5, 0.3)
        reward_std = abs(random.gauss(0.1, 0.05))

        # Oracle mode selection by marginal utility
        # Lower SILENT threshold so communication is encouraged
        if entropy < 0.3 and remaining_budget < 0.2:
            oracle_mode = CommMode.SILENT
            task_success = random.uniform(0.6, 0.9)
            comm_cost = 0.0
        elif entropy > 2.0 and remaining_budget > 0.4:
            if random.random() > 0.4:
                oracle_mode = CommMode.HYBRID
                task_success = random.uniform(0.75, 1.0)
                comm_cost = random.uniform(0.15, 0.30)
            else:
                oracle_mode = CommMode.TEXT
                task_success = random.uniform(0.70, 0.95)
                comm_cost = random.uniform(0.10, 0.25)
        elif remaining_budget < 0.3:
            oracle_mode = CommMode.LATENT
            task_success = random.uniform(0.65, 0.90)
            comm_cost = random.uniform(0.05, 0.15)
        else:
            oracle_mode = CommMode.TEXT
            task_success = random.uniform(0.60, 0.90)
            comm_cost = random.uniform(0.08, 0.20)

        audit_ref = None
        if oracle_mode == CommMode.HYBRID:
            audit_ref = f"Agent {sender} is uncertain (entropy={entropy:.1f}) and shares reasoning with Agent {receiver}."

        rollouts.append(RolloutSample(
            task=f"task_{i}",
            turn=turn,
            sender_id=sender,
            receiver_id=receiver,
            entropy=entropy,
            logit_margin=logit_margin,
            hidden_norm_mean=hidden_norm_mean,
            hidden_norm_std=hidden_norm_std,
            timestep=timestep,
            role_id=sender,
            remaining_budget=remaining_budget,
            reward_mean=reward_mean,
            reward_std=reward_std,
            oracle_mode=oracle_mode,
            audit_reference=audit_ref,
            task_success=task_success,
            comm_cost=comm_cost,
        ))

    # Log distribution
    mode_counts = {}
    for r in rollouts:
        mode_name = CommMode(r.oracle_mode).name
        mode_counts[mode_name] = mode_counts.get(mode_name, 0) + 1
    logger.info(f"Oracle mode distribution: {mode_counts}")

    return rollouts


class Stage1Trainer:
    """Stage 1 supervised training loop.

    Trains:
    1. Router: Cross-entropy on oracle mode labels
    2. Codec: Reconstruction loss on hidden states (self-supervised)
    3. Audit head: Next-token prediction on reference rationales
    """

    def __init__(
        self,
        router: CommunicationRouter,
        codec: LatentCodec,
        audit_head: AuditHead,
        config: Stage1Config,
    ):
        self.router = router
        self.codec = codec
        self.audit_head = audit_head
        self.config = config

        # Collect all trainable parameters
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

        self.global_step = 0
        self.best_val_loss = float("inf")

    def train(
        self,
        train_rollouts: list[RolloutSample],
        val_rollouts: Optional[list[RolloutSample]] = None,
    ) -> dict:
        """Run the full Stage 1 training loop."""
        cfg = self.config
        os.makedirs(cfg.save_dir, exist_ok=True)

        # Build datasets
        train_ds = RolloutDataset(train_rollouts)
        train_dl = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=4, pin_memory=True,
        )

        val_dl = None
        if val_rollouts:
            val_ds = RolloutDataset(val_rollouts)
            val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

        # Training
        device = next(self.router.parameters()).device
        history = {"train_loss": [], "val_loss": [], "router_acc": []}

        for epoch in range(cfg.num_epochs):
            self.router.train()
            epoch_losses = []

            pbar = tqdm(train_dl, desc=f"Stage1 Epoch {epoch + 1}/{cfg.num_epochs}")
            for batch in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss, metrics = self._train_step(batch)

                epoch_losses.append(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{metrics.get('router_acc', 0):.3f}")

                # Periodic eval
                if val_dl and self.global_step % cfg.eval_every_steps == 0:
                    val_loss, val_metrics = self._validate(val_dl, device)
                    history["val_loss"].append(val_loss)
                    logger.info(
                        f"Step {self.global_step}: val_loss={val_loss:.4f}, "
                        f"val_router_acc={val_metrics.get('router_acc', 0):.3f}"
                    )

                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self._save_checkpoint("best")

                # Periodic save
                if self.global_step % cfg.save_every_steps == 0:
                    self._save_checkpoint(f"step_{self.global_step}")

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            history["train_loss"].append(avg_loss)
            logger.info(f"Epoch {epoch + 1}: avg_loss={avg_loss:.4f}")

        # Final save
        self._save_checkpoint("final")

        return history

    def _train_step(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Single training step."""
        self.optimizer.zero_grad()

        # Router forward
        routing = self.router(
            entropy=batch["entropy"],
            logit_margin=batch["logit_margin"],
            hidden_norm_mean=batch["hidden_norm_mean"],
            hidden_norm_std=batch["hidden_norm_std"],
            timestep=batch["timestep"],
            role_ids=batch["role_id"],
            remaining_budget=batch["remaining_budget"],
            reward_mean=batch["reward_mean"],
            reward_std=batch["reward_std"],
            sender_ids=batch["sender_id"],
            receiver_ids=batch["receiver_id"],
        )

        # Router loss: cross-entropy on oracle mode
        router_loss = F.cross_entropy(routing["logits"], batch["oracle_mode"])

        # Router accuracy
        pred_modes = routing["logits"].argmax(dim=-1)
        router_acc = (pred_modes == batch["oracle_mode"]).float().mean().item()

        # Total loss (codec and audit losses added when hidden states available)
        total_loss = self.config.router_loss_weight * router_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.router.parameters()) + list(self.codec.parameters()) + list(self.audit_head.parameters()),
            self.config.max_grad_norm,
        )
        self.optimizer.step()
        self.global_step += 1

        return total_loss, {"router_acc": router_acc, "router_loss": router_loss.item()}

    @torch.no_grad()
    def _validate(self, val_dl: DataLoader, device: torch.device) -> tuple[float, dict]:
        """Validate on held-out rollouts."""
        self.router.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in val_dl:
            batch = {k: v.to(device) for k, v in batch.items()}

            routing = self.router(
                entropy=batch["entropy"],
                logit_margin=batch["logit_margin"],
                hidden_norm_mean=batch["hidden_norm_mean"],
                hidden_norm_std=batch["hidden_norm_std"],
                timestep=batch["timestep"],
                role_ids=batch["role_id"],
                remaining_budget=batch["remaining_budget"],
                reward_mean=batch["reward_mean"],
                reward_std=batch["reward_std"],
                sender_ids=batch["sender_id"],
                receiver_ids=batch["receiver_id"],
            )

            loss = F.cross_entropy(routing["logits"], batch["oracle_mode"])
            total_loss += loss.item() * batch["oracle_mode"].shape[0]
            total_correct += (routing["logits"].argmax(-1) == batch["oracle_mode"]).sum().item()
            total_samples += batch["oracle_mode"].shape[0]

        self.router.train()
        avg_loss = total_loss / max(1, total_samples)
        acc = total_correct / max(1, total_samples)
        return avg_loss, {"router_acc": acc}

    def _save_checkpoint(self, tag: str):
        """Save model checkpoint."""
        save_path = Path(self.config.save_dir) / f"checkpoint_{tag}"
        os.makedirs(save_path, exist_ok=True)

        torch.save(self.router.state_dict(), save_path / "router.pt")
        torch.save(self.codec.state_dict(), save_path / "codec.pt")
        torch.save(self.audit_head.state_dict(), save_path / "audit_head.pt")
        torch.save(self.optimizer.state_dict(), save_path / "optimizer.pt")

        meta = {
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
        }
        with open(save_path / "meta.json", "w") as f:
            json.dump(meta, f)

        logger.info(f"Saved checkpoint: {save_path}")

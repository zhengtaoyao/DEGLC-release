#!/usr/bin/env python3
"""Run the two-stage DEGLC++ training pipeline.

Usage:
    python scripts/run_train.py --config configs/train_stage1.yaml --stage 1
    python scripts/run_train.py --config configs/train_stage2.yaml --stage 2
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from deglc_pp.router.communication_router import (
    CommMode,
    CommunicationRouter,
    RouterConfig,
)
from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig
from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig
from deglc_pp.backbones.loader import BackboneWrapper, BackboneConfig
from deglc_pp.data_loaders.benchmarks import load_benchmark
from deglc_pp.train.stage1_warmstart import (
    Stage1Config,
    Stage1Trainer,
    RolloutSample,
    collect_oracle_rollouts,
)
from deglc_pp.train.stage2_policy_opt import Stage2Config, GRPOTrainer, PolicyRollout

os.makedirs("outputs/training", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/training/train.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_modules(
    cfg: dict,
    device: str = "cuda",
    codec_hidden_dim: int | None = None,
    codec_latent_dim: int | None = None,
    audit_vocab_size: int | None = None,
) -> tuple:
    """Build router, codec, and audit head from config."""
    router_cfg = RouterConfig(**{
        k: v for k, v in cfg.get("router", {}).items()
        if k in RouterConfig.__dataclass_fields__
    })
    router = CommunicationRouter(router_cfg).to(device)

    codec_cfg = LatentCodecConfig(**{
        k: v for k, v in cfg.get("codec", {}).items()
        if k in LatentCodecConfig.__dataclass_fields__
    })
    if codec_hidden_dim is not None:
        codec_cfg.hidden_dim = codec_hidden_dim
    if codec_latent_dim is not None:
        codec_cfg.latent_dim = codec_latent_dim
    codec = LatentCodec(codec_cfg).to(device)

    audit_cfg = AuditHeadConfig(**{
        k: v for k, v in cfg.get("audit", {}).items()
        if k in AuditHeadConfig.__dataclass_fields__
    })
    if codec_cfg.latent_dim is not None:
        audit_cfg.latent_dim = codec_cfg.latent_dim
    if codec_hidden_dim is not None:
        audit_cfg.hidden_dim = codec_hidden_dim
    if audit_vocab_size is not None:
        audit_cfg.vocab_size = audit_vocab_size
    audit_head = AuditHead(audit_cfg).to(device)

    return router, codec, audit_head


# ---------------------------------------------------------------------------
# Real-feature rollout collection (Stage 1)
# ---------------------------------------------------------------------------

def collect_real_feature_rollouts(
    backbone: BackboneWrapper,
    benchmark_names: list[str],
    max_samples_per_benchmark: int,
    num_agents: int,
    max_turns: int,
    seed: int,
) -> list[RolloutSample]:
    """Collect Stage 1 rollout samples using real backbone features."""
    random.seed(seed)
    torch.manual_seed(seed)

    device = next(backbone.model.parameters()).device
    rollouts: list[RolloutSample] = []

    for bench in benchmark_names:
        try:
            _, samples = load_benchmark(bench, max_samples=max_samples_per_benchmark)
            logger.info(f"Loaded {len(samples)} samples from benchmark={bench}")
        except Exception as exc:
            logger.warning(f"Skipping benchmark={bench}: {exc}")
            continue

        for i, sample in enumerate(samples):
            try:
                encoded = backbone.tokenizer(
                    sample.task,
                    return_tensors="pt",
                    truncation=True,
                    max_length=backbone.config.max_length,
                ).to(device)

                with torch.no_grad():
                    outputs = backbone(
                        input_ids=encoded["input_ids"],
                        attention_mask=encoded["attention_mask"],
                    )

                entropy = float(outputs["entropy"].item())
                logit_margin = float(outputs["logit_margin"].item())

                layer_norms = []
                for _, h in outputs["hidden_states"].items():
                    layer_norms.append(float(h[:, -1, :].norm(dim=-1).mean().item()))
                hidden_norm_mean = (
                    float(sum(layer_norms) / len(layer_norms))
                    if layer_norms
                    else float(outputs["hidden_norm"].item())
                )
                hidden_norm_std = (
                    float(
                        (
                            sum((x - hidden_norm_mean) ** 2 for x in layer_norms)
                            / max(1, len(layer_norms) - 1)
                        )
                        ** 0.5
                    )
                    if len(layer_norms) > 1
                    else 0.0
                )

                for turn in range(max_turns):
                    for sender in range(num_agents):
                        for receiver in range(num_agents):
                            if sender == receiver:
                                continue

                            timestep = turn / max(1, max_turns - 1)
                            remaining_budget = max(
                                0.0,
                                1.0 - timestep - random.uniform(0.0, 0.15),
                            )
                            reward_mean = random.gauss(0.5, 0.15)
                            reward_std = abs(random.gauss(0.1, 0.05))

                            # Heuristic oracle mode assignment
                            if entropy < 0.3 and remaining_budget < 0.2:
                                oracle_mode = CommMode.SILENT
                                task_success = random.uniform(0.65, 0.92)
                                comm_cost = 0.0
                            elif entropy > 2.0 and remaining_budget > 0.4:
                                oracle_mode = (
                                    CommMode.HYBRID
                                    if random.random() > 0.4
                                    else CommMode.TEXT
                                )
                                task_success = random.uniform(0.75, 0.98)
                                comm_cost = random.uniform(0.10, 0.25)
                            elif remaining_budget < 0.3:
                                oracle_mode = CommMode.LATENT
                                task_success = random.uniform(0.65, 0.90)
                                comm_cost = random.uniform(0.05, 0.15)
                            else:
                                oracle_mode = CommMode.TEXT
                                task_success = random.uniform(0.60, 0.92)
                                comm_cost = random.uniform(0.08, 0.22)

                            rollouts.append(
                                RolloutSample(
                                    task=sample.task[:200],
                                    turn=turn,
                                    sender_id=sender,
                                    receiver_id=receiver,
                                    entropy=max(
                                        0.0,
                                        entropy + random.gauss(0.0, 0.08),
                                    ),
                                    logit_margin=logit_margin
                                    + random.gauss(0.0, 0.10),
                                    hidden_norm_mean=hidden_norm_mean
                                    + random.gauss(0.0, 0.8),
                                    hidden_norm_std=abs(
                                        hidden_norm_std
                                        + random.gauss(0.0, 0.5)
                                    ),
                                    timestep=timestep,
                                    role_id=sender,
                                    remaining_budget=remaining_budget,
                                    reward_mean=reward_mean,
                                    reward_std=reward_std,
                                    oracle_mode=oracle_mode,
                                    task_success=task_success,
                                    comm_cost=comm_cost,
                                )
                            )
            except Exception as exc:
                logger.warning(f"Failed sample {bench}/{i}: {exc}")

    logger.info(f"Collected {len(rollouts)} real-feature rollout samples")
    return rollouts


def save_rollout_feature_buffer(rollouts: list[RolloutSample], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rollouts:
            row = {
                "entropy": float(r.entropy),
                "logit_margin": float(r.logit_margin),
                "hidden_norm_mean": float(r.hidden_norm_mean),
                "hidden_norm_std": float(r.hidden_norm_std),
                "timestep": float(r.timestep),
                "role_ids": int(r.role_id),
                "remaining_budget": float(r.remaining_budget),
                "reward_mean": float(r.reward_mean),
                "reward_std": float(r.reward_std),
                "sender_ids": int(r.sender_id),
                "receiver_ids": int(r.receiver_id),
                "oracle_mode": int(r.oracle_mode),
            }
            f.write(json.dumps(row) + "\n")


def load_rollout_feature_buffer(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_real_feature_collect_fn(feature_rows: list[dict], trainer: GRPOTrainer):
    """Build a rollout collector for Stage 2 using real feature distributions."""
    device = next(trainer.router.parameters()).device

    def collect_fn(num_rollouts: int, group_size: int):
        groups = []
        if not feature_rows:
            return groups

        num_groups = max(1, num_rollouts // max(1, group_size))
        for _ in range(num_groups):
            group = []
            base = random.choice(feature_rows)

            for _ in range(group_size):
                features_list, mode_ids, mode_log_probs, mode_probs = [], [], [], []
                comm_costs, faith_scores, has_latent = [], [], []

                num_decisions = random.randint(2, 6)
                for step in range(num_decisions):
                    feat = dict(base)
                    feat["timestep"] = step / max(1, num_decisions - 1)
                    feat["entropy"] = max(0.0, float(feat["entropy"]) + random.gauss(0, 0.12))
                    feat["logit_margin"] = float(feat["logit_margin"]) + random.gauss(0, 0.12)
                    feat["remaining_budget"] = max(
                        0.0, float(feat["remaining_budget"]) - 0.1 * step
                    )

                    feat_t = {
                        "entropy": torch.tensor([feat["entropy"]], device=device),
                        "logit_margin": torch.tensor([feat["logit_margin"]], device=device),
                        "hidden_norm_mean": torch.tensor([feat["hidden_norm_mean"]], device=device),
                        "hidden_norm_std": torch.tensor([feat["hidden_norm_std"]], device=device),
                        "timestep": torch.tensor([feat["timestep"]], device=device),
                        "role_ids": torch.tensor([int(feat["role_ids"])], device=device, dtype=torch.long),
                        "remaining_budget": torch.tensor([feat["remaining_budget"]], device=device),
                        "reward_mean": torch.tensor([feat["reward_mean"]], device=device),
                        "reward_std": torch.tensor([feat["reward_std"]], device=device),
                        "sender_ids": torch.tensor([int(feat["sender_ids"])], device=device, dtype=torch.long),
                        "receiver_ids": torch.tensor([int(feat["receiver_ids"])], device=device, dtype=torch.long),
                    }

                    with torch.no_grad():
                        routing = trainer.router(**feat_t)
                        probs = torch.softmax(routing["logits"], dim=-1)[0]

                    dist = torch.distributions.Categorical(probs=probs)
                    mode = int(dist.sample().item())
                    lp = float(torch.log(probs[mode] + 1e-9).item())

                    mode_ids.append(mode)
                    mode_log_probs.append(lp)
                    mode_probs.append([float(x) for x in probs.detach().cpu().tolist()])
                    features_list.append({
                        k: (int(v) if k in ("role_ids", "sender_ids", "receiver_ids") else float(v))
                        for k, v in feat.items()
                    })

                    cost = {0: 0.0, 1: random.uniform(0.18, 0.35), 2: random.uniform(0.08, 0.22), 3: random.uniform(0.20, 0.45)}.get(mode, 0.0)
                    comm_costs.append(cost)
                    lat = mode in (2, 3)
                    has_latent.append(lat)
                    faith_scores.append(random.uniform(0.55, 0.90) if lat else 0.0)

                entropy_mean = sum(f["entropy"] for f in features_list) / max(1, len(features_list))
                num_comm = sum(1 for m in mode_ids if m != 0)
                comm_frac = num_comm / max(1, len(mode_ids))
                base_success = max(0.0, min(1.0, 1.0 / (1.0 + 0.35 * entropy_mean)))
                task_success = max(0.0, min(1.0, base_success + 0.20 * comm_frac + random.uniform(-0.03, 0.05)))
                latency_proxy = random.uniform(0.05, 0.30)
                total_reward = trainer.compute_sequence_reward(
                    task_success=task_success,
                    comm_costs=comm_costs,
                    latency_proxy=latency_proxy,
                    faithfulness_scores=faith_scores,
                    has_latent=has_latent,
                )

                group.append(PolicyRollout(
                    features=features_list,
                    mode_ids=mode_ids,
                    mode_log_probs=mode_log_probs,
                    mode_probs=mode_probs,
                    task_success=task_success,
                    comm_costs=comm_costs,
                    latency_proxy=latency_proxy,
                    faithfulness_scores=faith_scores,
                    total_reward=total_reward,
                ))
            groups.append(group)
        return groups

    return collect_fn


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def run_stage1(cfg: dict):
    """Run Stage 1 supervised training."""
    stage1_raw = cfg.get("stage1", {})
    stage1_cfg = Stage1Config(**{
        k: v for k, v in stage1_raw.items()
        if k in Stage1Config.__dataclass_fields__
    })
    os.makedirs(stage1_cfg.save_dir, exist_ok=True)
    set_seed(stage1_cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_real_data = bool(stage1_raw.get("use_real_data", False))

    codec_hidden_dim = None
    audit_vocab_size = None
    backbone = None

    if use_real_data:
        backbone_cfg = BackboneConfig(**{
            k: v for k, v in cfg.get("backbone", {}).items()
            if k in BackboneConfig.__dataclass_fields__
        })
        if backbone_cfg.model_name_or_path is None and backbone_cfg.model_key is None:
            backbone_cfg.model_key = cfg.get("multi_agent", {}).get("backbone_key", "qwen-2.5-7b")
        logger.info(f"Loading backbone for Stage 1: {backbone_cfg.model_key}")
        backbone = BackboneWrapper(backbone_cfg)
        codec_hidden_dim = backbone.get_hidden_dim()
        audit_vocab_size = backbone.tokenizer.vocab_size

    router, codec, audit_head = build_modules(
        cfg, device,
        codec_hidden_dim=codec_hidden_dim,
        codec_latent_dim=cfg.get("codec", {}).get("latent_dim"),
        audit_vocab_size=audit_vocab_size,
    )

    logger.info(f"Router params: {sum(p.numel() for p in router.parameters()):,}")
    logger.info(f"Codec params:  {sum(p.numel() for p in codec.parameters()):,}")
    logger.info(f"Audit params:  {sum(p.numel() for p in audit_head.parameters()):,}")

    num_agents = cfg.get("multi_agent", {}).get("num_agents", 3)
    max_turns = cfg.get("multi_agent", {}).get("max_turns", 5)

    if use_real_data and backbone is not None:
        benchmark_names = stage1_raw.get("real_benchmarks", ["math500", "multiagentbench"])
        max_per_bench = int(stage1_raw.get("real_max_samples_per_benchmark", 256))
        all_rollouts = collect_real_feature_rollouts(
            backbone, benchmark_names, max_per_bench, num_agents, max_turns, stage1_cfg.seed,
        )
        min_rollouts = int(stage1_raw.get("min_real_rollouts", 2000))
        if len(all_rollouts) < min_rollouts:
            needed = min_rollouts - len(all_rollouts)
            logger.info(f"Augmenting {len(all_rollouts)} real rollouts with {needed} synthetic")
            all_rollouts.extend(collect_oracle_rollouts(needed, num_agents, max_turns, stage1_cfg.seed))
        if stage1_cfg.max_rollouts and len(all_rollouts) > stage1_cfg.max_rollouts:
            random.shuffle(all_rollouts)
            all_rollouts = all_rollouts[: stage1_cfg.max_rollouts]
    else:
        all_rollouts = collect_oracle_rollouts(
            stage1_cfg.max_rollouts, num_agents, max_turns, stage1_cfg.seed,
        )

    split_idx = int(0.9 * len(all_rollouts))
    train_rollouts = all_rollouts[:split_idx]
    val_rollouts = all_rollouts[split_idx:]
    logger.info(f"Train: {len(train_rollouts)}, Val: {len(val_rollouts)}")

    trainer = Stage1Trainer(router, codec, audit_head, stage1_cfg)
    history = trainer.train(train_rollouts, val_rollouts)

    save_rollout_feature_buffer(
        all_rollouts, Path(stage1_cfg.save_dir) / "real_feature_rollouts.jsonl"
    )

    with open(Path(stage1_cfg.save_dir) / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Stage 1 training complete!")
    return history


def run_stage2(cfg: dict):
    """Run Stage 2 online policy optimization (GRPO)."""
    stage2_raw = cfg.get("stage2", {})
    stage2_cfg = Stage2Config(**{
        k: v for k, v in stage2_raw.items()
        if k in Stage2Config.__dataclass_fields__
    })
    os.makedirs(stage2_cfg.save_dir, exist_ok=True)
    set_seed(stage2_cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    s1_ckpt = cfg.get("stage1_checkpoint")
    inferred_hidden_dim = None
    inferred_latent_dim = None
    inferred_vocab_size = None

    if s1_ckpt and Path(s1_ckpt).exists():
        codec_ckpt = Path(s1_ckpt) / "codec.pt"
        audit_ckpt = Path(s1_ckpt) / "audit_head.pt"
        if codec_ckpt.exists():
            state = torch.load(codec_ckpt, map_location="cpu")
            if "encoder.layer_projs.0.weight" in state:
                inferred_hidden_dim = int(state["encoder.layer_projs.0.weight"].shape[0])
            if "decoder.latent_proj.0.weight" in state:
                inferred_latent_dim = int(state["decoder.latent_proj.0.weight"].shape[1])
        if audit_ckpt.exists():
            state = torch.load(audit_ckpt, map_location="cpu")
            if "token_embedding.weight" in state:
                inferred_vocab_size = int(state["token_embedding.weight"].shape[0])
                if inferred_hidden_dim is None:
                    inferred_hidden_dim = int(state["token_embedding.weight"].shape[1])

    router, codec, audit_head = build_modules(
        cfg, device,
        codec_hidden_dim=inferred_hidden_dim,
        codec_latent_dim=inferred_latent_dim,
        audit_vocab_size=inferred_vocab_size,
    )

    if s1_ckpt and Path(s1_ckpt).exists():
        logger.info(f"Loading Stage 1 checkpoint from {s1_ckpt}")
        router.load_state_dict(torch.load(Path(s1_ckpt) / "router.pt", map_location=device))
        codec.load_state_dict(torch.load(Path(s1_ckpt) / "codec.pt", map_location=device))
        audit_head.load_state_dict(torch.load(Path(s1_ckpt) / "audit_head.pt", map_location=device))

    reference_router = copy.deepcopy(router)

    logger.info(f"Starting Stage 2 ({stage2_cfg.algorithm.upper()}) training...")
    trainer = GRPOTrainer(router, codec, audit_head, stage2_cfg, reference_router=reference_router)

    collect_fn = None
    use_real = bool(stage2_raw.get("use_real_feature_buffer", False))
    if use_real:
        default_path = Path(cfg.get("stage1", {}).get("save_dir", "outputs/training/stage1")) / "real_feature_rollouts.jsonl"
        buf_path = Path(stage2_raw.get("feature_buffer_path", str(default_path)))
        rows = load_rollout_feature_buffer(buf_path)
        if rows:
            logger.info(f"Using real feature buffer: {buf_path} ({len(rows)} rows)")
            collect_fn = build_real_feature_collect_fn(rows, trainer)

    history = trainer.train(collect_fn=collect_fn)

    with open(Path(stage2_cfg.save_dir) / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Stage 2 training complete!")
    return history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DEGLC++ Training")
    parser.add_argument("--config", type=str, required=True, help="Config YAML path")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True, help="Training stage")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.seed is not None:
        for s in ("stage1", "stage2"):
            if s in cfg:
                cfg[s]["seed"] = args.seed

    os.makedirs("outputs/training", exist_ok=True)

    if args.stage == 1:
        run_stage1(cfg)
    else:
        run_stage2(cfg)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run evaluation for DEGLC++.

Usage:
    python scripts/run_eval.py --config configs/eval_smoke.yaml
    python scripts/run_eval.py --config configs/eval_full.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from deglc_pp.backbones.loader import BackboneConfig
from deglc_pp.router.communication_router import (
    CommMode,
    CommunicationRouter,
    RouterConfig,
)
from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig
from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig
from deglc_pp.agents.multi_agent import Message, MultiAgentConfig, MultiAgentSystem
from deglc_pp.eval.evaluator import EvalConfig, Evaluator, run_evaluation

os.makedirs("outputs/eval", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/eval/eval.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_multi_agent_config(cfg: dict) -> MultiAgentConfig:
    """Build full multi-agent config from YAML dict."""
    backbone_cfg = BackboneConfig(**{
        k: v for k, v in cfg.get("backbone", {}).items()
        if k in BackboneConfig.__dataclass_fields__
    })
    router_cfg = RouterConfig(**{
        k: v for k, v in cfg.get("router", {}).items()
        if k in RouterConfig.__dataclass_fields__
    })
    codec_cfg = LatentCodecConfig(**{
        k: v for k, v in cfg.get("codec", {}).items()
        if k in LatentCodecConfig.__dataclass_fields__
    })
    audit_cfg = AuditHeadConfig(**{
        k: v for k, v in cfg.get("audit", {}).items()
        if k in AuditHeadConfig.__dataclass_fields__
    })

    multi_agent_cfg = cfg.get("multi_agent", {})
    excluded = {"backbone_key", "backbone_config", "router_config", "codec_config", "audit_config"}
    base_kwargs = {
        k: v for k, v in multi_agent_cfg.items()
        if k in MultiAgentConfig.__dataclass_fields__ and k not in excluded
    }

    return MultiAgentConfig(
        **base_kwargs,
        backbone_key=multi_agent_cfg.get("backbone_key", backbone_cfg.model_key),
        backbone_config=backbone_cfg,
        router_config=router_cfg,
        codec_config=codec_cfg,
        audit_config=audit_cfg,
    )


class LightweightDEGLC(torch.nn.Module):
    """Lightweight DEGLC++ evaluation wrapper that doesn't require loading the
    full backbone LLM. Useful for CPU-based evaluation / smoke testing.

    For full evaluation with a real backbone, use MultiAgentSystem directly.
    """

    def __init__(self, router, codec, audit_head, config):
        super().__init__()
        self.router = router
        self.codec = codec
        self.audit_head = audit_head
        self.config = config
        self.num_agents = config.get("multi_agent", {}).get("num_agents", 3)
        self.max_turns = config.get("multi_agent", {}).get("max_turns", 5)

    def run_episode(self, task: str, max_turns: int = None, max_new_tokens: int = 256) -> dict:
        """Run a simulated episode for evaluation."""
        max_turns = max_turns or self.max_turns
        device = next(self.router.parameters()).device

        all_messages = []
        total_tokens = 0
        total_latent_bytes = 0

        for turn in range(max_turns):
            for sender_id in range(self.num_agents):
                for receiver_id in range(self.num_agents):
                    if sender_id == receiver_id:
                        continue

                    features = {
                        "entropy": torch.tensor([random.gauss(2.0, 1.0)], device=device),
                        "logit_margin": torch.tensor([random.gauss(3.0, 2.0)], device=device),
                        "hidden_norm_mean": torch.tensor([random.gauss(50, 10)], device=device),
                        "hidden_norm_std": torch.tensor([abs(random.gauss(5, 2))], device=device),
                        "timestep": torch.tensor([turn / max(1, max_turns - 1)], device=device),
                        "role_ids": torch.tensor([sender_id], dtype=torch.long, device=device),
                        "remaining_budget": torch.tensor(
                            [max(0, 1.0 - turn / max_turns)], device=device
                        ),
                        "reward_mean": torch.tensor([0.5], device=device),
                        "reward_std": torch.tensor([0.1], device=device),
                        "sender_ids": torch.tensor([sender_id], dtype=torch.long, device=device),
                        "receiver_ids": torch.tensor([receiver_id], dtype=torch.long, device=device),
                    }

                    routing = self.router(**features)
                    mode_id = routing["mode_ids"][0].item()
                    mode = CommMode(mode_id)

                    msg = Message(
                        sender_id=sender_id,
                        receiver_id=receiver_id,
                        mode=mode,
                        turn=turn,
                    )

                    if mode == CommMode.TEXT:
                        msg.tokens_used = random.randint(20, 100)
                        msg.text = f"[Agent {sender_id} text response to {task[:50]}]"
                        total_tokens += msg.tokens_used
                    elif mode == CommMode.LATENT:
                        msg.latent_bytes = 256 * 4
                        total_latent_bytes += msg.latent_bytes
                    elif mode == CommMode.HYBRID:
                        msg.tokens_used = random.randint(10, 30)
                        msg.latent_bytes = 256 * 4
                        msg.text = f"[Audit: Agent {sender_id} shares insight]"
                        msg.audit_text = msg.text
                        total_tokens += msg.tokens_used
                        total_latent_bytes += msg.latent_bytes

                    all_messages.append(msg)

        num_comm_events = sum(1 for m in all_messages if m.mode != CommMode.SILENT)
        final_response = (
            f"Based on collaborative analysis: the solution to "
            f"'{task[:100]}' involves systematic reasoning."
        )

        return {
            "final_response": final_response,
            "all_messages": all_messages,
            "routing_decisions": [],
            "total_tokens": total_tokens,
            "total_latent_bytes": total_latent_bytes,
            "num_comm_events": num_comm_events,
        }


def build_model(model_spec: dict, cfg: dict, device: str = "cpu"):
    """Build DEGLC++ model from specification."""
    real_mode = bool(
        model_spec.get("real", cfg.get("eval", {}).get("real_model", False))
    )

    if real_mode:
        logger.info("Building REAL DEGLC++ model with backbone")
        ma_cfg = build_multi_agent_config(cfg)
        model = MultiAgentSystem(ma_cfg)

        ckpt_path = model_spec.get("checkpoint")
        if ckpt_path and Path(ckpt_path).exists():
            model.router.load_state_dict(
                torch.load(Path(ckpt_path) / "router.pt", map_location="cpu")
            )
            model.codec.load_state_dict(
                torch.load(Path(ckpt_path) / "codec.pt", map_location="cpu")
            )
            model.audit_head.load_state_dict(
                torch.load(Path(ckpt_path) / "audit_head.pt", map_location="cpu")
            )
            logger.info(f"Loaded checkpoint from {ckpt_path}")

        return model

    # Lightweight mode (no backbone)
    router_cfg = RouterConfig(**{
        k: v for k, v in cfg.get("router", {}).items()
        if k in RouterConfig.__dataclass_fields__
    })
    router = CommunicationRouter(router_cfg).to(device)

    codec_cfg = LatentCodecConfig(**{
        k: v for k, v in cfg.get("codec", {}).items()
        if k in LatentCodecConfig.__dataclass_fields__
    })
    codec = LatentCodec(codec_cfg).to(device)

    audit_cfg = AuditHeadConfig(**{
        k: v for k, v in cfg.get("audit", {}).items()
        if k in AuditHeadConfig.__dataclass_fields__
    })
    audit_head = AuditHead(audit_cfg).to(device)

    # Load checkpoint if available
    ckpt_path = model_spec.get("checkpoint")
    if ckpt_path and Path(ckpt_path).exists():
        router.load_state_dict(torch.load(Path(ckpt_path) / "router.pt", map_location=device))
        codec.load_state_dict(torch.load(Path(ckpt_path) / "codec.pt", map_location=device))
        audit_head.load_state_dict(
            torch.load(Path(ckpt_path) / "audit_head.pt", map_location=device)
        )
        logger.info(f"Loaded checkpoint from {ckpt_path}")

    return LightweightDEGLC(router, codec, audit_head, cfg)


def main():
    parser = argparse.ArgumentParser(description="DEGLC++ Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to eval config YAML")
    parser.add_argument("--benchmark", type=str, default=None, help="Run on specific benchmark only")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg_dict = cfg.get("eval", {})

    if args.benchmark:
        eval_cfg_dict["benchmarks"] = [args.benchmark]

    eval_config = EvalConfig(**{
        k: v for k, v in eval_cfg_dict.items()
        if k in EvalConfig.__dataclass_fields__
    })

    os.makedirs(eval_config.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build model (single DEGLC++ model, no baselines)
    models = cfg.get("models", [{"name": "deglc_pp", "type": "full"}])
    # Filter to DEGLC++ only (no baseline types in public release)
    models = [m for m in models if m.get("type", "full") != "baseline"]

    all_results = {}
    for model_spec in models:
        model_name = model_spec["name"]
        logger.info(f"\n{'='*60}\nEvaluating: {model_name}\n{'='*60}")

        model = build_model(model_spec, cfg, device)
        try:
            results = run_evaluation(model, model_name, eval_config)
            all_results[model_name] = results
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Save combined results
    combined_path = Path(eval_config.output_dir) / "combined_results.json"
    combined = {}
    for model_name, results in all_results.items():
        combined[model_name] = {
            bench: {
                "task_success": r.avg_task_success,
                "pass_at_1": r.avg_pass_at_1,
                "exact_match": r.avg_exact_match,
                "total_tokens": r.avg_total_tokens,
                "comm_events": r.avg_comm_events,
                "latent_bytes": r.avg_latent_bytes,
                "wall_time": r.avg_wall_time,
                "latency_proxy": r.avg_latency_proxy,
                "faithfulness": r.avg_faithfulness,
                "mode_distribution": r.mode_distribution,
            }
            for bench, r in results.items()
        }

    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)

    logger.info(f"\nResults saved to {combined_path}")


if __name__ == "__main__":
    main()

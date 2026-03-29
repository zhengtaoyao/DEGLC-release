"""Evaluation framework for DEGLC++.

Runs models on all three benchmarks and collects comprehensive metrics:
- Task success / pass@1 / exact match
- Total generated tokens
- Number of communication events
- Latent bytes transmitted
- Average latency (proxy)
- Auditability metrics (faithfulness of decoded latent explanations)
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from deglc_pp.data_loaders.benchmarks import (
    BenchmarkLoader, BenchmarkSample,
    MultiAgentBenchLoader, LiveCodeBenchLoader, MATH500Loader,
    load_benchmark,
)
from deglc_pp.router.communication_router import CommMode

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    benchmarks: list[str] = field(default_factory=lambda: ["multiagentbench", "livecodebench", "math500"])
    max_samples_per_benchmark: int = 500
    max_new_tokens: int = 512
    max_turns: int = 5
    data_dir: Optional[str] = None
    output_dir: str = "outputs/eval"
    seed: int = 42
    # Hardware
    batch_size: int = 1
    device: str = "cuda"


@dataclass
class EvalMetrics:
    """Comprehensive evaluation metrics for a single sample."""
    sample_id: str
    benchmark: str
    # Task performance
    task_success: float = 0.0
    pass_at_1: float = 0.0
    exact_match: float = 0.0
    # Communication metrics
    total_tokens: int = 0
    num_comm_events: int = 0
    latent_bytes: int = 0
    # Mode distribution
    mode_counts: dict = field(default_factory=lambda: {m.name: 0 for m in CommMode})
    # Latency
    wall_time_seconds: float = 0.0
    latency_proxy: float = 0.0
    # Auditability
    faithfulness_score: float = 0.0
    audit_text_quality: float = 0.0
    # Raw outputs
    prediction: str = ""
    reference: str = ""


@dataclass
class AggregateMetrics:
    """Aggregated metrics across samples for a benchmark."""
    benchmark: str
    num_samples: int = 0
    # Task performance
    avg_task_success: float = 0.0
    avg_pass_at_1: float = 0.0
    avg_exact_match: float = 0.0
    # Communication
    avg_total_tokens: float = 0.0
    avg_comm_events: float = 0.0
    avg_latent_bytes: float = 0.0
    # Mode distribution
    mode_distribution: dict = field(default_factory=dict)
    # Latency
    avg_wall_time: float = 0.0
    avg_latency_proxy: float = 0.0
    # Auditability
    avg_faithfulness: float = 0.0
    avg_audit_quality: float = 0.0


class Evaluator:
    """Evaluates models on benchmarks and produces comprehensive metrics."""

    def __init__(self, config: EvalConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

    def evaluate_model(
        self,
        model: nn.Module,
        model_name: str,
        benchmarks: Optional[list[str]] = None,
    ) -> dict[str, AggregateMetrics]:
        """Evaluate a model on specified benchmarks.

        Args:
            model: The model to evaluate (MultiAgentSystem or baseline)
            model_name: Name for logging/saving
            benchmarks: Override benchmark list

        Returns:
            Dict mapping benchmark name -> AggregateMetrics
        """
        benchmarks = benchmarks or self.config.benchmarks
        all_results = {}
        all_sample_metrics = []

        for bench_name in benchmarks:
            logger.info(f"Evaluating {model_name} on {bench_name}...")

            loader, samples = load_benchmark(
                bench_name,
                max_samples=self.config.max_samples_per_benchmark,
                data_dir=self.config.data_dir,
            )

            sample_metrics = []
            for sample in tqdm(samples, desc=f"{model_name}/{bench_name}"):
                metrics = self._evaluate_single(model, sample, loader)
                sample_metrics.append(metrics)
            all_sample_metrics.extend(sample_metrics)

            # Aggregate
            agg = self._aggregate(bench_name, sample_metrics)
            all_results[bench_name] = agg

            logger.info(
                f"{model_name}/{bench_name}: "
                f"success={agg.avg_task_success:.4f}, "
                f"tokens={agg.avg_total_tokens:.0f}, "
                f"comm_events={agg.avg_comm_events:.1f}, "
                f"latent_bytes={agg.avg_latent_bytes:.0f}"
            )

            # Incremental save after each benchmark (prevents data loss on crash/kill)
            self._save_results(model_name, all_results, all_sample_metrics)
            logger.info(f"Incremental save after {bench_name} ({len(all_results)}/{len(benchmarks)} benchmarks)")

        # Final save with all benchmarks
        self._save_results(model_name, all_results, all_sample_metrics)

        return all_results

    def _evaluate_single(
        self,
        model: nn.Module,
        sample: BenchmarkSample,
        loader: BenchmarkLoader,
    ) -> EvalMetrics:
        """Evaluate model on a single sample."""
        metrics = EvalMetrics(
            sample_id=sample.id,
            benchmark=sample.benchmark,
            reference=sample.reference,
        )

        start_time = time.time()

        try:
            # Run the model
            if hasattr(model, "run_episode"):
                result = model.run_episode(
                    task=sample.task,
                    max_turns=self.config.max_turns,
                    max_new_tokens=self.config.max_new_tokens,
                )
            else:
                # Fallback for simple models
                result = {
                    "final_response": "",
                    "all_messages": [],
                    "total_tokens": 0,
                    "total_latent_bytes": 0,
                    "num_comm_events": 0,
                }

            metrics.wall_time_seconds = time.time() - start_time
            metrics.prediction = result["final_response"]
            metrics.total_tokens = result.get("total_tokens", 0)
            metrics.num_comm_events = result.get("num_comm_events", 0)
            metrics.latent_bytes = result.get("total_latent_bytes", 0)

            # Mode distribution
            if "all_messages" in result:
                for msg in result["all_messages"]:
                    mode_name = CommMode(msg.mode).name if hasattr(msg, "mode") else "UNKNOWN"
                    metrics.mode_counts[mode_name] = metrics.mode_counts.get(mode_name, 0) + 1

            # Latency proxy: wall time normalized by token count
            if metrics.total_tokens > 0:
                metrics.latency_proxy = metrics.wall_time_seconds / metrics.total_tokens
            else:
                metrics.latency_proxy = metrics.wall_time_seconds

            # Task-specific evaluation
            eval_result = loader.evaluate(
                metrics.prediction, sample.reference, sample.metadata
            )

            # Map benchmark-specific metrics to task_success properly
            metrics.task_success = eval_result.get(
                "success",
                eval_result.get("pass_at_1",
                    eval_result.get("exact_match",
                        eval_result.get("f1", 0.0))))
            metrics.pass_at_1 = eval_result.get("pass_at_1", 0.0)
            metrics.exact_match = eval_result.get("exact_match", 0.0)

            # Auditability: check audit texts in hybrid messages
            if "all_messages" in result:
                audit_scores = []
                for msg in result["all_messages"]:
                    if hasattr(msg, "audit_text") and msg.audit_text:
                        # Simple quality: non-empty and reasonable length
                        quality = min(1.0, len(msg.audit_text.split()) / 10)
                        audit_scores.append(quality)
                if audit_scores:
                    metrics.faithfulness_score = sum(audit_scores) / len(audit_scores)
                    metrics.audit_text_quality = sum(audit_scores) / len(audit_scores)

        except Exception as e:
            logger.error(f"Error evaluating sample {sample.id}: {e}")
            metrics.wall_time_seconds = time.time() - start_time

        return metrics

    def _aggregate(
        self, benchmark: str, sample_metrics: list[EvalMetrics]
    ) -> AggregateMetrics:
        """Aggregate per-sample metrics."""
        n = len(sample_metrics)
        if n == 0:
            return AggregateMetrics(benchmark=benchmark)

        agg = AggregateMetrics(
            benchmark=benchmark,
            num_samples=n,
            avg_task_success=sum(m.task_success for m in sample_metrics) / n,
            avg_pass_at_1=sum(m.pass_at_1 for m in sample_metrics) / n,
            avg_exact_match=sum(m.exact_match for m in sample_metrics) / n,
            avg_total_tokens=sum(m.total_tokens for m in sample_metrics) / n,
            avg_comm_events=sum(m.num_comm_events for m in sample_metrics) / n,
            avg_latent_bytes=sum(m.latent_bytes for m in sample_metrics) / n,
            avg_wall_time=sum(m.wall_time_seconds for m in sample_metrics) / n,
            avg_latency_proxy=sum(m.latency_proxy for m in sample_metrics) / n,
            avg_faithfulness=sum(m.faithfulness_score for m in sample_metrics) / n,
            avg_audit_quality=sum(m.audit_text_quality for m in sample_metrics) / n,
        )

        # Mode distribution
        total_modes = {}
        for m in sample_metrics:
            for mode, count in m.mode_counts.items():
                total_modes[mode] = total_modes.get(mode, 0) + count
        total_mode_sum = sum(total_modes.values()) or 1
        agg.mode_distribution = {k: v / total_mode_sum for k, v in total_modes.items()}

        return agg

    def _save_results(
        self,
        model_name: str,
        results: dict[str, AggregateMetrics],
        per_sample: list[EvalMetrics],
    ):
        """Save evaluation results to disk."""
        out_dir = Path(self.config.output_dir) / model_name
        os.makedirs(out_dir, exist_ok=True)

        # Aggregate results
        agg_data = {}
        for bench, metrics in results.items():
            agg_data[bench] = asdict(metrics)

        with open(out_dir / "aggregate_results.json", "w") as f:
            json.dump(agg_data, f, indent=2, default=str)

        # Per-sample results
        per_sample_data = []
        for m in per_sample:
            d = asdict(m)
            # Remove large fields
            d.pop("prediction", None)
            d.pop("reference", None)
            per_sample_data.append(d)

        with open(out_dir / "per_sample_results.json", "w") as f:
            json.dump(per_sample_data, f, indent=2, default=str)

        logger.info(f"Results saved to {out_dir}")


def run_evaluation(
    model: nn.Module,
    model_name: str,
    config: EvalConfig,
) -> dict[str, AggregateMetrics]:
    """Convenience function to run evaluation."""
    evaluator = Evaluator(config)
    return evaluator.evaluate_model(model, model_name)

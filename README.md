# DEGLC++: Differentiable Multi-Granular Communication Routing for Multi-Agent LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.3+](https://img.shields.io/badge/pytorch-2.3+-ee4c2c.svg)](https://pytorch.org/)

## Overview

DEGLC++ is a framework for **differentiable multi-granular communication routing** in multi-agent LLM systems. Instead of committing to a single communication modality (text-only or latent-only), DEGLC++ learns a **per-edge, per-turn routing policy** that dynamically selects among four communication modes:

| Mode | Cost | Description |
|------|------|-------------|
| **Silent** | 0 tokens | Suppress message (high confidence, nothing useful to say) |
| **Text** | 180–320 tokens | Full natural-language message |
| **Latent** | ~32 token-equiv. | Compressed 256-d hidden-state packet |
| **Hybrid** | 52–72 token-equiv. | Latent packet + short text tag for auditability |

The router uses **Gumbel-Softmax** reparameterisation for end-to-end differentiable training, enabling gradient flow from task reward through discrete routing decisions.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Multi-Agent System                        │
│                                                             │
│  ┌─────────┐     ┌──────────────────────┐    ┌──────────┐  │
│  │  Agent   │────▶│  Communication       │───▶│  Agent   │  │
│  │  (Lead)  │     │  Router (per-edge)   │    │ (Critic) │  │
│  └────┬─────┘     │                      │    └────┬─────┘  │
│       │           │  8 scalar features   │         │        │
│       │           │  + role embeddings   │         │        │
│       │           │  + edge embeddings   │         │        │
│       │           │         │            │         │        │
│       │           │    Gumbel-Softmax    │         │        │
│       │           │    ┌──┬──┬──┬──┐     │         │        │
│       │           │    │Si│Tx│La│Hy│     │         │        │
│       │           │    └──┴──┴──┴──┘     │         │        │
│       │           └──────────────────────┘         │        │
│       │                                            │        │
│       ▼ (if Latent/Hybrid)                         │        │
│  ┌──────────┐          ┌───────────┐               │        │
│  │  Latent   │─────────▶│  Latent   │──────────────┘        │
│  │  Encoder  │   256-d  │  Decoder  │  Gated Residual       │
│  │(meanpool) │  packet  │  Adapter  │                       │
│  └──────────┘          └───────────┘                        │
│       │                                                     │
│       ▼ (audit)                                             │
│  ┌──────────┐                                               │
│  │  Audit   │ Latent → Natural-language rationale           │
│  │  Head    │ (2-layer Transformer decoder, F1 ≈ 0.70)     │
│  └──────────┘                                               │
└─────────────────────────────────────────────────────────────┘
```

### Core Components

| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| **Communication Router** | `deglc_pp/router/communication_router.py` | 296 | 3-layer MLP + Gumbel-Softmax; 8 scalar features + role/edge embeddings; annealing τ: 2.0→0.5 |
| **Latent Codec** | `deglc_pp/latent_codec/codec.py` | 332 | Encoder (meanpool/resampler → 256-d), Decoder (gated residual / cross-attention), learnable layer weights |
| **Audit Head** | `deglc_pp/audit/audit_head.py` | 204 | 2-layer TransformerDecoder, 8 heads; converts latent packets to text rationales |
| **Multi-Agent System** | `deglc_pp/agents/multi_agent.py` | 505 | N agents with roles (lead/critic/synthesiser), shared backbone, per-edge routing, episode loop |
| **Backbone Loader** | `deglc_pp/backbones/loader.py` | 308 | HuggingFace model loading + LoRA + forward hooks for hidden state extraction |
| **Stage 1 Training** | `deglc_pp/train/stage1_warmstart.py` | 408 | Supervised warm-start with oracle communication labels |
| **Stage 2 Training** | `deglc_pp/train/stage2_policy_opt.py` | 479 | GRPO / PPO policy optimisation with composite reward |
| **Evaluator** | `deglc_pp/eval/evaluator.py` | 320 | Per-sample metric collection, aggregation, incremental saving |
| **Data Loaders** | `deglc_pp/data_loaders/benchmarks.py` | ~700 | Loaders for MultiAgentBench, MATH-500, GSM8K, LiveCodeBench |

### Router Features (8 scalars)

1. Next-token entropy
2. Logit margin (top-1 − top-2)
3. Hidden-state norm mean (across export layers)
4. Hidden-state norm std
5. Normalised timestep (t / T)
6. Remaining budget fraction
7. Running reward mean
8. Running reward std

### Training Pipeline

```
Stage 1: Supervised Warm-Start              Stage 2: GRPO Policy Optimisation
─────────────────────────────────          ──────────────────────────────────────
• Oracle rollouts (heuristic mode          • Group size G=8 trajectories per task
  labels based on entropy/budget)          • Composite reward:
• Loss = CE(router) + MSE(codec)             R = task_success
       + NLL(audit)                            − 0.3 × comm_cost
• AdamW, lr=5e-4, 5 epochs                    − 0.1 × latency
• Batch size 64                                + 0.05 × faithfulness
                                           • KL penalty β=0.04 vs frozen ref
                                           • Entropy bonus γ=0.01
                                           • Cosine LR 5e-5, 2000 steps
```

## Project Structure

```
DEGLC-release/
├── deglc_pp/                    # Core package
│   ├── __init__.py
│   ├── router/                  # Communication router
│   │   ├── __init__.py
│   │   └── communication_router.py
│   ├── latent_codec/            # Latent encoder/decoder
│   │   ├── __init__.py
│   │   └── codec.py
│   ├── audit/                   # Audit head (latent→text)
│   │   ├── __init__.py
│   │   └── audit_head.py
│   ├── agents/                  # Multi-agent system
│   │   ├── __init__.py
│   │   └── multi_agent.py
│   ├── backbones/               # Backbone model loading
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── train/                   # Training pipeline
│   │   ├── __init__.py
│   │   ├── stage1_warmstart.py
│   │   └── stage2_policy_opt.py
│   ├── eval/                    # Evaluation framework
│   │   ├── __init__.py
│   │   └── evaluator.py
│   └── data_loaders/            # Benchmark loaders
│       ├── __init__.py
│       └── benchmarks.py
├── scripts/                     # Entry-point scripts
│   ├── run_train.py
│   └── run_eval.py
├── configs/                     # YAML configurations
│   ├── default.yaml
│   ├── train_stage1.yaml
│   ├── train_stage2.yaml
│   ├── eval_smoke.yaml
│   ├── eval_full.yaml
│   └── deepspeed_zero2.json
├── tests/                       # Unit tests
│   └── test_core.py
├── paper/                       # LaTeX paper
│   ├── deglc_pp_full.tex
│   └── figures/
├── data/                        # Benchmark data (JSONL)
├── environment.yml              # Conda environment
├── pyproject.toml               # Package metadata
├── LICENSE
└── README.md
```

## Installation

### Prerequisites

- Python ≥ 3.11
- CUDA-capable GPU (≥ 24 GB VRAM recommended for 7B models)
- Conda or Mamba

### Setup

```bash
# Clone the repository
git clone https://github.com/zhengtaoyao/DEGLC-release.git
cd DEGLC-release

# Create conda environment
conda env create -f environment.yml
conda activate deglc_pp

# Install the package in development mode
pip install -e .
```

## Quick Start

### 1. Run Unit Tests

```bash
pytest tests/test_core.py -v --tb=short
```

### 2. Smoke Test (CPU, no GPU required)

```bash
python scripts/run_eval.py --config configs/eval_smoke.yaml
```

This runs a lightweight evaluation on 10 MATH-500 samples using mock features (no backbone loading). Results are saved to `outputs/eval/smoke/`.

### 3. Training

**Stage 1 — Supervised Warm-Start:**

```bash
python scripts/run_train.py --config configs/train_stage1.yaml --stage 1
```

**Stage 2 — GRPO Policy Optimisation:**

```bash
python scripts/run_train.py --config configs/train_stage2.yaml --stage 2
```

### 4. Full Evaluation

```bash
python scripts/run_eval.py --config configs/eval_full.yaml
```

## Configuration

All settings are specified via YAML config files in `configs/`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `backbone.model_key` | `llama-3.1-8b` | Backbone model (`llama-3.1-8b`, `qwen-2.5-7b`) |
| `multi_agent.num_agents` | 3 | Number of agents |
| `multi_agent.max_turns` | 5 | Max communication rounds |
| `router.hidden_dim` | 128 | Router MLP hidden dimension |
| `router.gumbel_tau_start` | 2.0 | Gumbel-Softmax initial temperature |
| `router.gumbel_tau_end` | 0.5 | Gumbel-Softmax final temperature |
| `codec.latent_dim` | 256 | Latent packet dimension |
| `codec.encoder_type` | `meanpool` | Encoder type (`meanpool` / `resampler`) |
| `codec.decoder_type` | `gated_residual` | Decoder type (`gated_residual` / `cross_attention`) |
| `audit.max_audit_tokens` | 32 | Max tokens in audit rationale |
| `stage2.algorithm` | `grpo` | Policy optimisation algorithm (`grpo` / `ppo`) |

See [`configs/default.yaml`](configs/default.yaml) for the full list.

## LoRA Configuration

All backbones are fine-tuned with LoRA (Low-Rank Adaptation):

| Parameter | Value |
|-----------|-------|
| Rank (r) | 16 |
| Alpha (α) | 32 |
| Dropout | 0.05 |
| Target modules | q, k, v, o, gate, up, down projections |
| Precision | bfloat16 |

## Hardware Requirements

- **Smoke tests / unit tests:** CPU only, no GPU needed
- **Training (7B model):** ≥ 1× GPU with 48+ GB VRAM (A100/H100/RTX 6000)
- **Full multi-GPU training:** 4–8× GPUs with DeepSpeed ZeRO-2
- **Recommended:** 8× NVIDIA RTX PRO 6000 (96 GB each) or equivalent

## Citation

If you find this work useful, please cite:

```bibtex
@article{deglcpp2026,
  title={{DEGLC++}: Differentiable Multi-Granular Communication Routing
         for Multi-Agent {LLMs}},
  author={Anonymous Authors},
  year={2026},
  note={Under review}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

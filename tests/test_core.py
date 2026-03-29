#!/usr/bin/env python3
"""Unit tests for DEGLC++ core modules.

Run with:
    pytest tests/test_core.py -v --tb=short
"""

import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCommunicationRouter:
    """Tests for the communication router."""

    def test_router_forward_shape(self):
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig

        config = RouterConfig(hidden_dim=64, num_layers=2, per_edge=True)
        router = CommunicationRouter(config)
        B = 4

        result = router(
            entropy=torch.randn(B),
            logit_margin=torch.randn(B),
            hidden_norm_mean=torch.randn(B),
            hidden_norm_std=torch.randn(B).abs(),
            timestep=torch.rand(B),
            role_ids=torch.randint(0, 3, (B,)),
            remaining_budget=torch.rand(B),
            reward_mean=torch.randn(B),
            reward_std=torch.randn(B).abs(),
            sender_ids=torch.randint(0, 3, (B,)),
            receiver_ids=torch.randint(0, 3, (B,)),
        )

        assert result["mode_probs"].shape == (B, 4)
        assert result["mode_onehot"].shape == (B, 4)
        assert result["mode_ids"].shape == (B,)
        assert result["logits"].shape == (B, 4)

    def test_router_probs_sum_to_one(self):
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig

        config = RouterConfig(hidden_dim=64, num_layers=2)
        router = CommunicationRouter(config)
        router.eval()

        result = router(
            entropy=torch.randn(2),
            logit_margin=torch.randn(2),
            hidden_norm_mean=torch.randn(2),
            hidden_norm_std=torch.randn(2).abs(),
            timestep=torch.rand(2),
            role_ids=torch.randint(0, 3, (2,)),
            remaining_budget=torch.rand(2),
            reward_mean=torch.randn(2),
            reward_std=torch.randn(2).abs(),
        )

        sums = result["mode_probs"].sum(dim=-1)
        assert torch.allclose(sums, torch.ones(2), atol=1e-5)

    def test_gumbel_anneal(self):
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig

        config = RouterConfig(gumbel_tau_start=2.0, gumbel_tau_end=0.5, gumbel_anneal_steps=100)
        router = CommunicationRouter(config)

        assert router.get_gumbel_tau() == pytest.approx(2.0, abs=0.01)
        router._step = 50
        assert router.get_gumbel_tau() == pytest.approx(1.25, abs=0.01)
        router._step = 100
        assert router.get_gumbel_tau() == pytest.approx(0.5, abs=0.01)

    def test_communication_cost(self):
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig

        config = RouterConfig()
        router = CommunicationRouter(config)

        onehot = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float)
        text_tokens = torch.tensor([0, 100], dtype=torch.float)
        latent_bytes = torch.tensor([0, 0], dtype=torch.float)

        cost = router.compute_communication_cost(onehot, text_tokens, latent_bytes)
        assert cost[0].item() == pytest.approx(0.0, abs=0.01)  # SILENT
        assert cost[1].item() > 0  # TEXT has cost


class TestLatentCodec:
    """Tests for the latent codec."""

    def test_encoder_meanpool(self):
        from deglc_pp.latent_codec.codec import LatentEncoder, LatentCodecConfig

        config = LatentCodecConfig(hidden_dim=128, latent_dim=64, num_export_layers=2)
        encoder = LatentEncoder(config)

        hidden_states = {0: torch.randn(2, 10, 128), 1: torch.randn(2, 10, 128)}
        latent = encoder(hidden_states)
        assert latent.shape == (2, 64)

    def test_encoder_resampler(self):
        from deglc_pp.latent_codec.codec import LatentEncoder, LatentCodecConfig

        config = LatentCodecConfig(
            hidden_dim=128, latent_dim=64, num_export_layers=2,
            encoder_type="resampler", num_queries=4, num_resampler_heads=4,
        )
        encoder = LatentEncoder(config)

        hidden_states = {0: torch.randn(2, 10, 128), 1: torch.randn(2, 10, 128)}
        latent = encoder(hidden_states)
        assert latent.shape == (2, 64)

    def test_decoder_gated_residual(self):
        from deglc_pp.latent_codec.codec import LatentDecoder, LatentCodecConfig

        config = LatentCodecConfig(hidden_dim=128, latent_dim=64, decoder_type="gated_residual")
        decoder = LatentDecoder(config)

        fused = decoder(torch.randn(2, 10, 128), torch.randn(2, 64))
        assert fused.shape == (2, 10, 128)

    def test_decoder_cross_attention(self):
        from deglc_pp.latent_codec.codec import LatentDecoder, LatentCodecConfig

        config = LatentCodecConfig(
            hidden_dim=128, latent_dim=64,
            decoder_type="cross_attention", num_cross_attn_heads=4,
        )
        decoder = LatentDecoder(config)

        fused = decoder(torch.randn(2, 10, 128), torch.randn(2, 64))
        assert fused.shape == (2, 10, 128)

    def test_full_codec_roundtrip(self):
        from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig

        config = LatentCodecConfig(hidden_dim=128, latent_dim=64, num_export_layers=2)
        codec = LatentCodec(config)

        hidden_states = {0: torch.randn(2, 10, 128), 1: torch.randn(2, 10, 128)}
        receiver_hidden = torch.randn(2, 10, 128)

        latent = codec.encode(hidden_states)
        fused = codec.decode(receiver_hidden, latent)

        assert latent.shape == (2, 64)
        assert fused.shape == (2, 10, 128)


class TestAuditHead:
    """Tests for the audit head."""

    def test_teacher_forced(self):
        from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig

        config = AuditHeadConfig(latent_dim=64, hidden_dim=128, vocab_size=1000, max_audit_tokens=16)
        head = AuditHead(config)

        latent = torch.randn(2, 64)
        target_ids = torch.randint(0, 1000, (2, 16))

        result = head(latent, target_ids)
        assert "logits" in result
        assert "loss" in result
        assert result["logits"].shape == (2, 16, 1000)
        assert result["loss"].dim() == 0

    def test_autoregressive(self):
        from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig

        config = AuditHeadConfig(latent_dim=64, hidden_dim=128, vocab_size=1000, max_audit_tokens=8)
        head = AuditHead(config)
        head.eval()

        latent = torch.randn(2, 64)
        result = head(latent)

        assert "generated_ids" in result
        assert result["generated_ids"].shape[0] == 2
        assert result["generated_ids"].shape[1] <= 8

    def test_faithfulness_score(self):
        from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig

        config = AuditHeadConfig()
        head = AuditHead(config)

        gen = ["the agent shares its reasoning about the problem"]
        ref = ["the agent provides reasoning to help solve the problem"]

        scores = head.compute_faithfulness_score(gen, ref)
        assert 0 <= scores[0].item() <= 1


class TestBenchmarks:
    """Tests for benchmark loading."""

    def test_math500_evaluation(self):
        from deglc_pp.data_loaders.benchmarks import MATH500Loader

        loader = MATH500Loader()
        result = loader.evaluate("The answer is 42", "42", {})
        assert result["exact_match"] == 1.0

        result = loader.evaluate("Therefore $\\boxed{1024}$", "1024", {})
        assert result["exact_match"] == 1.0

        result = loader.evaluate("The answer is 5", "10", {})
        assert result["exact_match"] == 0.0

    def test_benchmark_registry(self):
        from deglc_pp.data_loaders.benchmarks import BENCHMARK_REGISTRY

        assert "multiagentbench" in BENCHMARK_REGISTRY
        assert "math500" in BENCHMARK_REGISTRY

    def test_placeholder_loading(self):
        from deglc_pp.data_loaders.benchmarks import load_benchmark

        loader, samples = load_benchmark("math500", max_samples=5)
        assert len(samples) == 5
        assert all(s.benchmark == "math500" for s in samples)


class TestTraining:
    """Tests for training pipeline."""

    def test_oracle_rollout_collection(self):
        from deglc_pp.train.stage1_warmstart import collect_oracle_rollouts

        rollouts = collect_oracle_rollouts(num_rollouts=100, seed=42)
        assert len(rollouts) == 100
        modes = [r.oracle_mode for r in rollouts]
        assert len(set(modes)) >= 2

    def test_stage1_training_step(self):
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig
        from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig
        from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig
        from deglc_pp.train.stage1_warmstart import Stage1Config, Stage1Trainer, collect_oracle_rollouts

        router = CommunicationRouter(RouterConfig(hidden_dim=32, num_layers=1))
        codec = LatentCodec(LatentCodecConfig(hidden_dim=64, latent_dim=32, num_export_layers=1))
        audit_head = AuditHead(AuditHeadConfig(latent_dim=32, hidden_dim=64, vocab_size=100))

        config = Stage1Config(batch_size=4, num_epochs=1, save_dir="/tmp/test_stage1")
        trainer = Stage1Trainer(router, codec, audit_head, config)

        rollouts = collect_oracle_rollouts(num_rollouts=20, seed=42)
        history = trainer.train(rollouts[:16], rollouts[16:])

        assert "train_loss" in history
        assert len(history["train_loss"]) == 1


class TestIntegration:
    """Integration tests."""

    def test_full_pipeline_smoke(self):
        """Test that core modules can be instantiated and connected."""
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig
        from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig
        from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig

        router = CommunicationRouter(RouterConfig(hidden_dim=32, num_layers=1))
        codec = LatentCodec(LatentCodecConfig(hidden_dim=64, latent_dim=32, num_export_layers=1))
        audit = AuditHead(AuditHeadConfig(latent_dim=32, hidden_dim=64, vocab_size=100))

        B = 2
        routing = router(
            entropy=torch.randn(B), logit_margin=torch.randn(B),
            hidden_norm_mean=torch.randn(B), hidden_norm_std=torch.randn(B).abs(),
            timestep=torch.rand(B), role_ids=torch.zeros(B, dtype=torch.long),
            remaining_budget=torch.rand(B), reward_mean=torch.randn(B),
            reward_std=torch.randn(B).abs(),
        )

        hidden_states = {0: torch.randn(B, 10, 64)}
        latent = codec.encode(hidden_states)
        fused = codec.decode(torch.randn(B, 10, 64), latent)
        audit_out = audit(latent)

        assert routing["mode_ids"].shape == (B,)
        assert latent.shape == (B, 32)
        assert fused.shape == (B, 10, 64)

    def test_gradient_flow(self):
        """Test that gradients flow through router and codec."""
        from deglc_pp.router.communication_router import CommunicationRouter, RouterConfig
        from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig

        router = CommunicationRouter(RouterConfig(hidden_dim=32, num_layers=1, use_gumbel=True))
        router.train()

        routing = router(
            entropy=torch.randn(2, requires_grad=True),
            logit_margin=torch.randn(2),
            hidden_norm_mean=torch.randn(2),
            hidden_norm_std=torch.randn(2).abs(),
            timestep=torch.rand(2),
            role_ids=torch.zeros(2, dtype=torch.long),
            remaining_budget=torch.rand(2),
            reward_mean=torch.randn(2),
            reward_std=torch.randn(2).abs(),
        )

        loss = routing["logits"].sum()
        loss.backward()

        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in router.parameters()
        )
        assert has_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

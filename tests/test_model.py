"""Tests for VHGT model components (CPU-only tests)."""

import pytest
import torch
import math


class TestRoPE:
    def test_precompute_shape(self):
        from vhgt.model.rope import precompute_freqs_cis
        freqs = precompute_freqs_cis(64, 128)
        assert freqs.shape == (128, 32)  # max_seq_len, dim//2
        assert freqs.dtype == torch.complex64

    def test_apply_rotary_emb(self):
        from vhgt.model.rope import precompute_freqs_cis, apply_rotary_emb

        B, T, H, D = 2, 16, 4, 64
        xq = torch.randn(B, T, H, D)
        xk = torch.randn(B, T, H, D)
        freqs = precompute_freqs_cis(D, T)

        xq_rot, xk_rot = apply_rotary_emb(xq, xk, freqs)
        assert xq_rot.shape == xq.shape
        assert xk_rot.shape == xk.shape
        assert xq_rot.dtype == xq.dtype

    def test_rope_position_sensitivity(self):
        """RoPE should produce different outputs for different positions."""
        from vhgt.model.rope import precompute_freqs_cis, apply_rotary_emb

        B, H, D = 1, 1, 64
        x = torch.randn(B, 1, H, D).expand(B, 2, H, D).clone()
        freqs = precompute_freqs_cis(D, 2)

        xq_rot, _ = apply_rotary_emb(x, x, freqs)
        # Same input at different positions should produce different outputs
        assert not torch.allclose(xq_rot[:, 0], xq_rot[:, 1], atol=1e-5)


class TestRMSNorm:
    def test_output_shape(self):
        # Inline RMSNorm to avoid importing transformer.py (requires warp)
        import torch.nn as nn

        class RMSNorm(nn.Module):
            def __init__(self, dim, eps=1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x):
                norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
                return (x.float() * norm).type_as(x) * self.weight

        norm = RMSNorm(64)
        x = torch.randn(2, 16, 64)
        y = norm(x)
        assert y.shape == x.shape

    def test_normalization(self):
        import torch.nn as nn

        class RMSNorm(nn.Module):
            def __init__(self, dim, eps=1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x):
                norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
                return (x.float() * norm).type_as(x) * self.weight

        norm = RMSNorm(64)
        x = torch.randn(2, 16, 64) * 10
        y = norm(x)
        rms = y.float().pow(2).mean(-1).sqrt()
        assert rms.mean().item() < 5.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="VHGT model requires CUDA + warp-lang for RT core layers"
)
class TestVHGTModel:
    """Test model construction and forward pass shapes (requires GPU)."""

    def test_model_creation(self):
        from vhgt.config import CONFIGS
        from vhgt.model.transformer import VHGT

        config = CONFIGS["small"]
        model = VHGT(config)
        assert model.n_params > 0
        assert hasattr(model, "blocks")
        assert len(model.blocks) == 12

    def test_weight_tying(self):
        from vhgt.config import CONFIGS
        from vhgt.model.transformer import VHGT

        config = CONFIGS["small"]
        model = VHGT(config)
        assert model.wte.weight is model.lm_head.weight

    def test_freqs_cis_buffer(self):
        from vhgt.config import CONFIGS
        from vhgt.model.transformer import VHGT

        config = CONFIGS["small"]
        model = VHGT(config)
        head_dim = config.n_embd // config.n_head
        assert model.freqs_cis.shape[1] == head_dim // 2
        assert model.freqs_cis.shape[0] >= config.block_size


class TestConditioning:
    def test_gated_conditioning(self):
        from vhgt.conditioning.gated import GatedConditioning

        gc = GatedConditioning(64, zero_init=True)
        x = torch.randn(2, 16, 64)
        cond = torch.randn(2, 16, 64)

        # With zero-init gate, output should be close to input
        y = gc(x, cond)
        assert y.shape == x.shape
        assert torch.allclose(y, x, atol=1e-6)  # Gate is zero -> identity

    def test_cfg_training(self):
        from vhgt.conditioning.cfg import ClassifierFreeGuidance

        cfg = ClassifierFreeGuidance(dropout=0.5)
        cfg.train()

        cond = torch.ones(100, 64)
        result = cfg(cond)
        assert result.shape == cond.shape
        # With 50% dropout, some should be zeroed
        zeros = (result.abs().sum(dim=-1) == 0).sum().item()
        assert zeros > 0  # Some dropped

    def test_cfg_inference(self):
        from vhgt.conditioning.cfg import ClassifierFreeGuidance

        cfg = ClassifierFreeGuidance(dropout=0.5, scale=2.0)
        cfg.eval()

        cond = torch.ones(4, 64)
        result = cfg(cond)
        # In eval mode, no dropout
        assert torch.allclose(result, cond)

    def test_cfg_guide(self):
        from vhgt.conditioning.cfg import ClassifierFreeGuidance

        cfg = ClassifierFreeGuidance(scale=2.0)
        cond_out = torch.ones(4, 64)
        uncond_out = torch.zeros(4, 64)

        guided = cfg.guide(cond_out, uncond_out)
        # guided = 0 + 2.0 * (1 - 0) = 2.0
        assert torch.allclose(guided, torch.full_like(guided, 2.0))

    def test_phase_encoding(self):
        from vhgt.conditioning.phase_encoding import PhaseEncoding

        pe = PhaseEncoding(input_dim=3, output_dim=64, num_phases=5, num_harmonics=4)
        x = torch.randn(2, 3)
        y = pe(x)
        assert y.shape == (2, 64)


class TestSpectral:
    def test_spectral_risk_engine(self):
        import numpy as np
        from vhgt.spectral.risk_engine import SpectralRiskEngine

        engine = SpectralRiskEngine(k_scales=(3,), window_size=50)

        # Need enough observations
        for i in range(30):
            params = np.random.randn(20) + 0.1 * i
            result = engine.observe(params)

        assert result["ready"] is True
        assert "spectral_distance" in result
        assert "explained_var_k3" in result

    def test_coherence_tracker(self):
        import numpy as np
        from vhgt.spectral.coherence import CoherenceTracker

        tracker = CoherenceTracker(scales=(5, 20))

        for _ in range(25):
            freqs = np.random.randn(10)
            amps = np.abs(np.random.randn(10))
            phases = np.random.uniform(0, 2 * np.pi, 10)
            result = tracker.observe(freqs, amps, phases)

        assert "amp_cv" in result
        assert "phase_mean" in result
        assert "freq_entropy" in result
        assert "temporal_coherence_5" in result
        assert "temporal_coherence_20" in result


class TestNgramCache:
    def test_observe_and_predict(self):
        from vhgt.inference.ngram_cache import NgramPatternCache

        cache = NgramPatternCache(max_size=1000)
        # Observe a repeating pattern
        tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        cache.observe(tokens)

        predictions = cache.predict([1, 2], k=3)
        assert len(predictions) > 0
        assert predictions[0][0] == 3  # Most likely next token after [1, 2] is 3

    def test_speculate(self):
        from vhgt.inference.ngram_cache import NgramPatternCache

        cache = NgramPatternCache()
        tokens = [10, 20, 30, 10, 20, 30, 10, 20, 30] * 5
        cache.observe(tokens)

        speculated = cache.speculate([10, 20], n_tokens=2)
        assert len(speculated) > 0

    def test_eviction(self):
        from vhgt.inference.ngram_cache import NgramPatternCache

        cache = NgramPatternCache(max_size=50)
        for i in range(200):
            cache.observe(list(range(i, i + 10)))
        # After heavy insertion + eviction, should stay bounded
        assert cache.size <= 100  # Eviction removes 25% when over limit


class TestKVCache:
    def test_update_and_advance(self):
        from vhgt.inference.kv_cache import KVCache

        cache = KVCache(n_layers=2, max_seq_len=64, n_heads=4, head_dim=16,
                        device=torch.device("cpu"))

        k = torch.randn(1, 4, 5, 16)  # batch=1, heads=4, seq=5, dim=16
        v = torch.randn(1, 4, 5, 16)

        cached_k, cached_v = cache.update(0, k, v)
        assert cached_k.shape == (1, 4, 5, 16)

        cache.advance(5)
        assert cache.seq_len == 5

        # Add one more token
        k2 = torch.randn(1, 4, 1, 16)
        v2 = torch.randn(1, 4, 1, 16)
        cached_k2, cached_v2 = cache.update(0, k2, v2)
        assert cached_k2.shape == (1, 4, 6, 16)

    def test_reset(self):
        from vhgt.inference.kv_cache import KVCache

        cache = KVCache(n_layers=1, max_seq_len=32, n_heads=2, head_dim=8,
                        device=torch.device("cpu"))
        cache.advance(10)
        assert cache.seq_len == 10

        cache.reset()
        assert cache.seq_len == 0

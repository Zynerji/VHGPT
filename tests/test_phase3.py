"""Tests for Phase 3: wave KV cache, cross-wave attention."""

import pytest
import torch
import math


class TestWaveFieldKV:
    def test_creation(self):
        from vhgt.model.wave_kv_cache import WaveFieldKV
        field = WaveFieldKV(head_dim=64, n_waves=32)
        assert field.head_dim == 64
        assert field.n_waves == 32

    def test_update_changes_state(self):
        from vhgt.model.wave_kv_cache import WaveFieldKV
        field = WaveFieldKV(head_dim=64, n_waves=32)

        initial_amps = field.amps.clone()
        kv = torch.randn(64)
        field.update(kv, position=0)

        assert not torch.allclose(field.amps, initial_amps), \
            "Wave field state should change after update"

    def test_reconstruct_shape(self):
        from vhgt.model.wave_kv_cache import WaveFieldKV
        field = WaveFieldKV(head_dim=64, n_waves=32)

        # Update with some data
        for i in range(10):
            field.update(torch.randn(64), position=i)

        # Reconstruct at positions
        positions = torch.arange(10)
        reconstructed = field.reconstruct(positions)
        assert reconstructed.shape == (10, 64)

    def test_batch_update(self):
        from vhgt.model.wave_kv_cache import WaveFieldKV
        field = WaveFieldKV(head_dim=64, n_waves=32)

        kv_vectors = torch.randn(5, 64)
        positions = torch.arange(5)
        field.update_batch(kv_vectors, positions)

        assert field.n_updates.item() == 5

    def test_reset(self):
        from vhgt.model.wave_kv_cache import WaveFieldKV
        field = WaveFieldKV(head_dim=64, n_waves=32)

        field.update(torch.randn(64), position=0)
        field.reset()

        assert field.n_updates.item() == 0
        assert field.amps.abs().sum().item() == 0


class TestWaveKVCache:
    def test_creation(self):
        from vhgt.model.wave_kv_cache import WaveKVCache
        cache = WaveKVCache(n_layers=2, n_heads=4, head_dim=64, n_waves=32, window_size=16)
        assert cache.n_layers == 2
        assert cache.n_heads == 4

    def test_update_and_reconstruct_within_window(self):
        from vhgt.model.wave_kv_cache import WaveKVCache
        cache = WaveKVCache(n_layers=1, n_heads=2, head_dim=32, n_waves=16, window_size=8)

        # Add 4 tokens (within window)
        k = torch.randn(2, 4, 32)  # [heads, seq, dim]
        v = torch.randn(2, 4, 32)
        positions = torch.arange(4)

        cache.update(layer_idx=0, k=k, v=v, positions=positions)

        # Reconstruct
        rk, rv = cache.reconstruct(layer_idx=0)
        assert rk.shape[1] == 4  # 4 positions cached
        assert rv.shape[1] == 4

    def test_window_overflow_triggers_wave_compression(self):
        from vhgt.model.wave_kv_cache import WaveKVCache
        cache = WaveKVCache(n_layers=1, n_heads=2, head_dim=32, n_waves=16, window_size=4)

        # Add 8 tokens (overflow window of 4)
        for i in range(8):
            k = torch.randn(2, 1, 32)
            v = torch.randn(2, 1, 32)
            cache.update(0, k, v, torch.tensor([i]))

        # Reconstruct should have both wave-compressed and window portions
        rk, rv = cache.reconstruct(0)
        assert rk.shape[1] == 8  # 4 old (wave) + 4 recent (window)

    def test_memory_compression(self):
        from vhgt.model.wave_kv_cache import WaveKVCache
        cache = WaveKVCache(n_layers=12, n_heads=12, head_dim=64, n_waves=128, window_size=64)

        # Simulate 1024 tokens
        for i in range(0, 1024, 16):
            k = torch.randn(12, 16, 64)
            v = torch.randn(12, 16, 64)
            cache.update(0, k, v, torch.arange(i, i + 16))

        wave_bytes = cache.memory_bytes
        standard_bytes = cache.equivalent_standard_bytes

        assert wave_bytes < standard_bytes, \
            f"Wave cache ({wave_bytes}) should be smaller than standard ({standard_bytes})"

    def test_reset(self):
        from vhgt.model.wave_kv_cache import WaveKVCache
        cache = WaveKVCache(n_layers=1, n_heads=2, head_dim=32, n_waves=16, window_size=4)

        k = torch.randn(2, 3, 32)
        v = torch.randn(2, 3, 32)
        cache.update(0, k, v, torch.arange(3))

        cache.reset()
        assert cache.current_pos == 0
        assert cache.window_fill == 0


class TestCrossWaveAttention:
    def test_creation(self):
        from vhgt.model.cross_wave import CrossWaveAttention
        cwa = CrossWaveAttention(
            n_engines=8, wave_param_dim=192,
            embed_dim=64, n_heads=4, n_layers=2
        )
        assert len(cwa.blocks) == 2

    def test_forward(self):
        from vhgt.model.cross_wave import CrossWaveAttention
        n_waves = 64
        n_engines = 4

        cwa = CrossWaveAttention(
            n_engines=n_engines,
            wave_param_dim=n_waves * 3,
            embed_dim=64, n_heads=4, n_layers=2
        )

        wave_params = [
            (torch.randn(n_waves), torch.randn(n_waves).abs(), torch.randn(n_waves))
            for _ in range(n_engines)
        ]

        modulation = cwa(wave_params)
        assert len(modulation) == n_engines
        for m in modulation:
            assert m.shape == (n_waves,)

    def test_zero_init_identity(self):
        """With zero-initialized output projection, modulation should be ~1.0."""
        from vhgt.model.cross_wave import CrossWaveAttention
        n_waves = 32
        n_engines = 2

        cwa = CrossWaveAttention(
            n_engines=n_engines,
            wave_param_dim=n_waves * 3,
            embed_dim=32, n_heads=2, n_layers=1
        )

        wave_params = [
            (torch.randn(n_waves), torch.randn(n_waves).abs(), torch.randn(n_waves))
            for _ in range(n_engines)
        ]

        modulation = cwa(wave_params)

        # Output proj is zero-init → tanh(0) = 0 → 1 + 0 = 1.0
        for m in modulation:
            assert torch.allclose(m, torch.ones_like(m), atol=1e-5), \
                f"Zero-init should give identity modulation, got mean={m.mean().item()}"

    def test_gradient_flow(self):
        from vhgt.model.cross_wave import CrossWaveAttention
        n_waves = 32
        n_engines = 2

        cwa = CrossWaveAttention(
            n_engines=n_engines,
            wave_param_dim=n_waves * 3,
            embed_dim=32, n_heads=2, n_layers=1
        )

        wave_params = [
            (torch.randn(n_waves, requires_grad=True),
             torch.randn(n_waves, requires_grad=True).abs(),
             torch.randn(n_waves, requires_grad=True))
            for _ in range(n_engines)
        ]

        modulation = cwa(wave_params)
        loss = sum(m.sum() for m in modulation)
        loss.backward()

        # Gradients should flow back to wave params
        for freqs, amps, phases in wave_params:
            assert freqs.grad is not None


class TestCrossWaveBlock:
    def test_forward_shape(self):
        from vhgt.model.cross_wave import CrossWaveBlock
        block = CrossWaveBlock(dim=64, n_heads=4)

        x = torch.randn(1, 8, 64)  # batch=1, 8 engines, dim=64
        y = block(x)
        assert y.shape == (1, 8, 64)

    def test_non_causal_attention(self):
        """All tokens should attend to all other tokens."""
        from vhgt.model.cross_wave import CrossWaveBlock
        block = CrossWaveBlock(dim=64, n_heads=4)

        # Two different orderings should give the same output
        # (up to floating point, since attention is permutation-equivariant)
        x = torch.randn(1, 4, 64)
        y1 = block(x)

        # Permute input
        perm = torch.tensor([2, 0, 3, 1])
        x_perm = x[:, perm, :]
        y2 = block(x_perm)

        # Output should be permuted version of y1
        y1_perm = y1[:, perm, :]
        assert torch.allclose(y1_perm, y2, atol=1e-4), \
            "Non-causal attention should be permutation-equivariant"

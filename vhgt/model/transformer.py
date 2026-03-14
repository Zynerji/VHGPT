"""Main VHGT transformer model with RT Core procedural weights."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vhgt.config import ModelConfig
from vhgt.model.attention import RTCoreAttention
from vhgt.model.mlp import RTCoreSwiGLU
from vhgt.model.moe import RTCoreMoELayer
from vhgt.model.rope import precompute_freqs_cis


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class VHGTBlock(nn.Module):
    """Transformer block with RT core wave layers.

    Pre-norm architecture: RMSNorm -> Attention -> Residual -> RMSNorm -> MLP -> Residual.

    Args:
        config: Model configuration.
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        wave = config.wave

        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = RTCoreAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            num_waves=wave.num_waves,
            mesh_resolution=wave.mesh_resolution,
            use_rope=config.use_rope,
        )
        self.ln_2 = RMSNorm(config.n_embd)

        # Use MoE layer if enabled, standard MLP otherwise
        if config.moe.enabled:
            self.mlp = RTCoreMoELayer(
                n_embd=config.n_embd,
                num_waves=wave.num_waves,
                mesh_resolution=wave.mesh_resolution,
                mlp_ratio=config.mlp_ratio,
                n_experts=config.moe.n_experts,
                n_experts_active=config.moe.n_experts_active,
                shared_expert=config.moe.shared_expert,
            )
            self._is_moe = True
        else:
            self.mlp = RTCoreSwiGLU(
                n_embd=config.n_embd,
                num_waves=wave.num_waves,
                mesh_resolution=wave.mesh_resolution,
                mlp_ratio=config.mlp_ratio,
            )
            self._is_moe = False

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_kv_cache = self.attn(
            self.ln_1(x), freqs_cis=freqs_cis, kv_cache=kv_cache, start_pos=start_pos
        )
        x = x + attn_out
        mlp_out = self.mlp(self.ln_2(x))
        # MoE returns (output, aux_loss); standard MLP returns just output
        if isinstance(mlp_out, tuple):
            mlp_out, self._last_aux_loss = mlp_out
        else:
            self._last_aux_loss = torch.tensor(0.0, device=x.device)
        x = x + mlp_out
        return x, new_kv_cache

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        return (
            self.attn.wave_health_loss(target_cv)
            + self.mlp.wave_health_loss(target_cv)
        )

    @property
    def aux_loss(self) -> torch.Tensor:
        """MoE auxiliary load balancing loss (0.0 if not MoE)."""
        return getattr(self, '_last_aux_loss', torch.tensor(0.0))


class VHGT(nn.Module):
    """VHGT Language Model with RT Core procedural weights.

    A GPT-style transformer where all linear projections are replaced
    with RT-accelerated wave generators. Weights are generated on-the-fly
    via wp.mesh_query_ray() — never stored in memory.

    Args:
        config: Model configuration (use CONFIGS presets or custom ModelConfig).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embedding (standard, weight-tied with lm_head)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)

        # RoPE frequencies
        head_dim = config.n_embd // config.n_head
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(head_dim, config.block_size * 2),
            persistent=False,
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            VHGTBlock(config, layer_idx=i) for i in range(config.n_layer)
        ])

        # Final norm
        self.ln_f = RMSNorm(config.n_embd)

        # Output head (weight-tied with embedding)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        # Count parameters
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list | None]:
        """Forward pass.

        Args:
            idx: Input token indices [batch, seq].
            targets: Target token indices [batch, seq] (optional).
            kv_caches: List of (k, v) caches per layer (for inference).
            start_pos: Position offset for KV cache.

        Returns:
            (logits, loss, new_kv_caches).
        """
        B, T = idx.size()

        # Token embeddings (no positional — RoPE handles position)
        x = self.wte(idx)

        # Get RoPE frequencies for this sequence
        freqs_cis = self.freqs_cis[start_pos : start_pos + T]

        # Transformer blocks
        new_kv_caches = []
        for i, block in enumerate(self.blocks):
            kv_cache = kv_caches[i] if kv_caches is not None else None
            x, new_kv = block(x, freqs_cis=freqs_cis, kv_cache=kv_cache, start_pos=start_pos)
            new_kv_caches.append(new_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss, new_kv_caches

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        """Total wave health regularization loss across all blocks."""
        return sum(block.wave_health_loss(target_cv) for block in self.blocks)

    def aux_loss(self) -> torch.Tensor:
        """Total MoE auxiliary load balancing loss across all blocks."""
        return sum(block.aux_loss for block in self.blocks)

    def get_wave_metrics(self) -> dict:
        """Get wave health metrics from first block for monitoring."""
        return self.blocks[0].attn.c_attn.wave_health_metrics()

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_kv_cache: bool = True,
        wave_kv_manager: "WaveKVManager | None" = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively.

        Args:
            idx: Conditioning tokens [batch, seq].
            max_new_tokens: Number of tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering (None for no filtering).
            use_kv_cache: Whether to use KV cache for faster generation.
            wave_kv_manager: Optional WaveKVManager for wave-encoded KV cache.
                When provided, uses compressed wave fields instead of standard
                KV cache. Falls back to standard cache if None.

        Returns:
            Generated token indices [batch, seq + max_new_tokens].
        """
        def _sample(logits):
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

        if wave_kv_manager is not None:
            # Wave KV cache: compressed O(n_waves) memory
            wave_kv_manager.reset()
            T = idx.size(1)

            # Prefill: process prompt through all layers with wave cache
            logits, _, new_kv_caches = self(idx, start_pos=0)
            for i, new_kv in enumerate(new_kv_caches):
                wave_kv_manager.absorb(i, new_kv, n_new=T)
            wave_kv_manager.step()

            idx = torch.cat((idx, _sample(logits)), dim=1)

            # Decode: one token at a time with wave-compressed history
            for _ in range(1, max_new_tokens):
                start_pos = wave_kv_manager.seq_len
                kv_caches = [
                    wave_kv_manager.get_kv(i)
                    for i in range(self.config.n_layer)
                ]
                logits, _, new_kv_caches = self(
                    idx[:, -1:], kv_caches=kv_caches, start_pos=start_pos,
                )
                for i, new_kv in enumerate(new_kv_caches):
                    wave_kv_manager.absorb(i, new_kv, n_new=1)
                wave_kv_manager.step()

                idx = torch.cat((idx, _sample(logits)), dim=1)

        elif use_kv_cache:
            # Standard KV cache: exact, O(seq x dim) memory
            logits, _, kv_caches = self(idx, start_pos=0)
            idx = torch.cat((idx, _sample(logits)), dim=1)

            for i in range(1, max_new_tokens):
                start_pos = idx.size(1) - 1
                logits, _, kv_caches = self(
                    idx[:, -1:], kv_caches=kv_caches, start_pos=start_pos,
                )
                idx = torch.cat((idx, _sample(logits)), dim=1)
        else:
            # No KV cache: full recompute each step
            for _ in range(max_new_tokens):
                idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
                logits, _, _ = self(idx_cond)
                idx = torch.cat((idx, _sample(logits)), dim=1)

        return idx

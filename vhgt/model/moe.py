"""Mixture of Experts layer with RT core wave-generated expert weights.

Each expert is an RTCoreSwiGLU instance whose weights are procedurally generated
via RT core wave engines. Expert weights are NEVER stored -- they are generated
on-the-fly from compact wave parameters (~29K params per expert instead of ~2M
dense weights). This is the key to scaling VHGT to 1T-100T parameter equivalents
while keeping memory footprint bounded.

Architecture per RTCoreMoELayer:
    1. Router: nn.Linear(n_embd, n_experts) -> top-k softmax -> expert selection
    2. Active experts: top-k RTCoreSwiGLU instances (wave-generated weights)
    3. Shared expert: one always-active RTCoreSwiGLU for representational stability
    4. Output: weighted sum of selected expert outputs + shared expert output

Load balancing follows DeepSeek-V3 style auxiliary-loss-free balancing via a
bias term added to router logits during training. An optional auxiliary loss
is also provided for early training stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vhgt.model.mlp import RTCoreSwiGLU


class ExpertRouter(nn.Module):
    """Top-k gating router with load balancing.

    Routes tokens to the top-k experts based on learned affinity scores.
    Supports both auxiliary loss (standard) and bias-based (DeepSeek-V3 style)
    load balancing strategies.

    Args:
        n_embd: Input embedding dimension.
        n_experts: Total number of routable experts.
        n_experts_active: Number of experts selected per token (top-k).
        aux_loss_weight: Weight for auxiliary load balancing loss. Set to 0
            to rely entirely on bias-based balancing.
    """

    def __init__(
        self,
        n_embd: int,
        n_experts: int,
        n_experts_active: int,
        aux_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.n_experts_active = n_experts_active
        self.aux_loss_weight = aux_loss_weight

        self.gate = nn.Linear(n_embd, n_experts, bias=False)

        # DeepSeek-V3 style: learned bias added to router logits during
        # training to steer load balance without gradient distortion.
        self.register_buffer(
            "expert_bias", torch.zeros(n_experts), persistent=True
        )

        # EMA of expert load fractions for bias-based balancing.
        self.register_buffer(
            "expert_load_ema", torch.ones(n_experts) / n_experts, persistent=True
        )
        self.ema_decay: float = 0.99

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route tokens to experts.

        Args:
            x: Input tensor of shape ``[batch, seq, n_embd]``.

        Returns:
            Tuple of:
              - ``weights``: Gating weights for selected experts
                ``[batch * seq, n_experts_active]``.
              - ``indices``: Expert indices for selected experts
                ``[batch * seq, n_experts_active]``.
              - ``aux_loss``: Auxiliary load balancing loss (scalar).
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)

        # Router logits with optional bias for load balancing.
        logits = self.gate(x_flat)  # [B*T, n_experts]
        if self.training:
            logits = logits + self.expert_bias

        # Top-k selection.
        top_k_logits, indices = torch.topk(
            logits, self.n_experts_active, dim=-1
        )  # [B*T, k]
        weights = F.softmax(top_k_logits, dim=-1)  # [B*T, k]

        # Compute auxiliary load balancing loss.
        aux_loss = self._compute_aux_loss(logits)

        # Update expert load EMA and bias (no grad, training only).
        if self.training:
            self._update_load_balance(indices, B * T)

        return weights, indices, aux_loss

    def _compute_aux_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """Switch Transformer style auxiliary loss.

        Encourages each expert to receive roughly equal traffic by penalizing
        the dot product of per-expert routing probability and per-expert
        token fraction.

        Args:
            logits: Raw router logits ``[n_tokens, n_experts]``.

        Returns:
            Scalar auxiliary loss.
        """
        if self.aux_loss_weight == 0.0:
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        # Per-expert routing probability (mean over tokens).
        routing_probs = F.softmax(logits, dim=-1)  # [N, E]
        mean_probs = routing_probs.mean(dim=0)  # [E]

        # Per-expert token fraction (fraction of tokens where expert is in top-k).
        _, top_indices = torch.topk(logits, self.n_experts_active, dim=-1)
        one_hot = F.one_hot(top_indices, self.n_experts).float()  # [N, k, E]
        token_fraction = one_hot.sum(dim=1).mean(dim=0)  # [E]

        # Auxiliary loss: N * sum(f_i * p_i) -- penalizes concentration.
        aux_loss = self.n_experts * (mean_probs * token_fraction).sum()
        return self.aux_loss_weight * aux_loss

    @torch.no_grad()
    def _update_load_balance(self, indices: torch.Tensor, n_tokens: int) -> None:
        """Update expert load EMA and adjust bias for balance.

        Uses DeepSeek-V3 strategy: track exponential moving average of expert
        load fractions and nudge the bias term to equalize usage.

        Args:
            indices: Selected expert indices ``[n_tokens, k]``.
            n_tokens: Total number of tokens in this batch.
        """
        # Current load: fraction of tokens routed to each expert.
        counts = torch.zeros(
            self.n_experts, device=indices.device, dtype=torch.float32
        )
        counts.scatter_add_(
            0,
            indices.reshape(-1),
            torch.ones(indices.numel(), device=indices.device, dtype=torch.float32),
        )
        load_fraction = counts / (n_tokens * self.n_experts_active)

        # Update EMA.
        self.expert_load_ema.mul_(self.ema_decay).add_(
            load_fraction, alpha=1 - self.ema_decay
        )

        # Adjust bias: increase for underloaded experts, decrease for overloaded.
        target = 1.0 / self.n_experts
        deviation = target - self.expert_load_ema
        self.expert_bias.add_(deviation * 0.1)


class RTCoreMoELayer(nn.Module):
    """Mixture of Experts MLP layer with RT core wave-generated experts.

    Replaces the standard RTCoreSwiGLU MLP in transformer blocks. Each expert
    is an independent RTCoreSwiGLU instance with its own wave engine and wave
    parameters. Expert weights are generated procedurally via RT core
    ray-mesh intersection -- they are never stored in memory.

    The shared expert provides a dense, always-active pathway that stabilizes
    training and ensures a minimum representational capacity regardless of
    routing decisions.

    Args:
        n_embd: Embedding dimension.
        num_waves: Number of wave components per projection in each expert.
        mesh_resolution: RT mesh grid resolution for wave engines.
        mlp_ratio: SwiGLU intermediate dimension ratio.
        n_experts: Total number of routable experts.
        n_experts_active: Number of experts selected per token.
        shared_expert: Whether to include an always-active shared expert.
        aux_loss_weight: Weight for auxiliary load balancing loss.
    """

    def __init__(
        self,
        n_embd: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        mlp_ratio: float = 8 / 3,
        n_experts: int = 8,
        n_experts_active: int = 2,
        shared_expert: bool = True,
        aux_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.n_experts = n_experts
        self.n_experts_active = n_experts_active
        self.has_shared_expert = shared_expert

        # Router: tiny standard nn.Linear, not wave-generated.
        self.router = ExpertRouter(
            n_embd=n_embd,
            n_experts=n_experts,
            n_experts_active=n_experts_active,
            aux_loss_weight=aux_loss_weight,
        )

        # Routable experts: each has its OWN wave engine with separate
        # wave parameters (frequencies, amplitudes, phases).
        self.experts = nn.ModuleList([
            RTCoreSwiGLU(
                n_embd=n_embd,
                num_waves=num_waves,
                mesh_resolution=mesh_resolution,
                mlp_ratio=mlp_ratio,
            )
            for _ in range(n_experts)
        ])

        # Shared expert: always active, added to gated output.
        self.shared_expert: RTCoreSwiGLU | None = None
        if shared_expert:
            self.shared_expert = RTCoreSwiGLU(
                n_embd=n_embd,
                num_waves=num_waves,
                mesh_resolution=mesh_resolution,
                mlp_ratio=mlp_ratio,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through MoE layer.

        For each token, routes to top-k experts, computes weighted sum of
        expert outputs, and adds the shared expert output.

        Args:
            x: Input tensor ``[batch, seq, n_embd]``.

        Returns:
            Tuple of:
              - Output tensor ``[batch, seq, n_embd]``.
              - Auxiliary load balancing loss (scalar, add to training loss).
        """
        B, T, D = x.shape

        # Route tokens to experts.
        weights, indices, aux_loss = self.router(x)
        # weights: [B*T, k], indices: [B*T, k]

        x_flat = x.reshape(B * T, D)  # [N, D]
        output = torch.zeros_like(x_flat)  # [N, D]

        # Process each expert: gather tokens, run expert, scatter results.
        # This avoids running all experts on all tokens.
        for expert_idx in range(self.n_experts):
            # Find which (token, slot) pairs route to this expert.
            mask = indices == expert_idx  # [N, k]
            token_mask = mask.any(dim=-1)  # [N]

            if not token_mask.any():
                continue

            # Gather tokens assigned to this expert.
            expert_input = x_flat[token_mask]  # [n_selected, D]

            # Run expert (wave-generated weights, not stored).
            # Unsqueeze to [n_selected, 1, D] for the SwiGLU forward.
            expert_output = self.experts[expert_idx](expert_input)  # [n_selected, D]

            # Compute per-token weight for this expert.
            # Sum weights across slots where this expert was selected.
            expert_weights = (weights * mask.float()).sum(dim=-1)  # [N]
            selected_weights = expert_weights[token_mask]  # [n_selected]

            # Weighted scatter-add.
            output[token_mask] += expert_output * selected_weights.unsqueeze(-1)

        # Add shared expert output (always active, unweighted).
        if self.shared_expert is not None:
            shared_output = self.shared_expert(x_flat)  # [N, D]
            output = output + shared_output

        return output.reshape(B, T, D), aux_loss

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        """Aggregate wave health loss across all experts (routable + shared).

        Wave health loss encourages diversity in wave amplitudes by penalizing
        low coefficient of variation. This prevents amplitude collapse, which
        would make the wave engine degenerate to near-zero weight matrices.

        Args:
            target_cv: Target coefficient of variation for wave amplitudes.

        Returns:
            Scalar wave health loss summed across all experts.
        """
        total = torch.tensor(0.0)

        for expert in self.experts:
            health = expert.wave_health_loss(target_cv)
            if total.device != health.device:
                total = total.to(health.device)
            total = total + health

        if self.shared_expert is not None:
            total = total + self.shared_expert.wave_health_loss(target_cv)

        return total

    def expert_usage_stats(self) -> dict[str, float]:
        """Return current expert load balance statistics.

        Useful for monitoring during training. Returns the EMA of expert
        load fractions and the coefficient of variation (lower is more balanced).

        Returns:
            Dictionary with load balance metrics.
        """
        ema = self.router.expert_load_ema
        cv = ema.std() / (ema.mean() + 1e-8)
        return {
            "expert_load_cv": cv.item(),
            "expert_load_min": ema.min().item(),
            "expert_load_max": ema.max().item(),
            "expert_bias_norm": self.router.expert_bias.norm().item(),
        }

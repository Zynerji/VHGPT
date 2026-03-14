"""Classifier-Free Guidance (CFG) wrapper."""

import torch
import torch.nn as nn


class ClassifierFreeGuidance(nn.Module):
    """Classifier-Free Guidance for controllable generation.

    During training, drops conditioning with probability `dropout` to
    train both conditional and unconditional pathways. At inference,
    combines them: output = uncond + scale * (cond - uncond).

    Args:
        dropout: Probability of dropping conditioning during training.
        scale: Guidance scale at inference (1.0 = no guidance).
    """

    def __init__(self, dropout: float = 0.15, scale: float = 1.5):
        super().__init__()
        self.dropout = dropout
        self.scale = scale

    def forward(
        self,
        condition: torch.Tensor,
        null_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply CFG dropout during training, pass through at inference.

        Args:
            condition: Conditioning tensor.
            null_condition: Null/unconditioned tensor (zeros if None).

        Returns:
            Conditioning tensor with dropout applied during training.
        """
        if self.training:
            mask = torch.rand(condition.shape[0], 1, device=condition.device) > self.dropout
            mask = mask.expand_as(condition).float()
            if null_condition is None:
                null_condition = torch.zeros_like(condition)
            return condition * mask + null_condition * (1.0 - mask)
        return condition

    def guide(
        self,
        cond_output: torch.Tensor,
        uncond_output: torch.Tensor,
    ) -> torch.Tensor:
        """Apply classifier-free guidance at inference.

        Args:
            cond_output: Conditional model output.
            uncond_output: Unconditional model output.

        Returns:
            Guided output.
        """
        return uncond_output + self.scale * (cond_output - uncond_output)

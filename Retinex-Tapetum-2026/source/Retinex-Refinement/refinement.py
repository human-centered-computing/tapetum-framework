"""Independent Test 4: residual refinement of an already reconstructed image."""

import torch
from torch import nn

from model import ColorRefinement  # unchanged Retinex-Tapetum residual head


class Refinement(nn.Module):
    """Exactly two inputs: RGB I_base and signed single-channel high frequency.

    The original ColorRefinement architecture is reused; only its input
    width is changed from 13 to 4. With base=128 in the prior full model,
    the refinement head used 64 hidden channels.
    """
    def __init__(self, hidden_channels: int = 64):
        super().__init__()
        self.refine_net = ColorRefinement(in_ch=4, base=hidden_channels)

    def forward(self, i_base: torch.Tensor, high_frequency: torch.Tensor):
        if i_base.ndim != 4 or i_base.shape[1] != 3:
            raise ValueError("I_base must be [N, 3, H, W].")
        if high_frequency.ndim != 4 or high_frequency.shape[1] != 1:
            raise ValueError("High frequency must be [N, 1, H, W].")
        if i_base.shape[0] != high_frequency.shape[0] or i_base.shape[2:] != high_frequency.shape[2:]:
            raise ValueError("I_base and high frequency must have matching batch and spatial dimensions.")
        if i_base.device != high_frequency.device or i_base.dtype != high_frequency.dtype:
            raise ValueError("I_base and high frequency must have matching device and dtype.")

        refine_input = torch.cat([i_base, high_frequency], dim=1)
        residual = self.refine_net(refine_input)
        refined = torch.clamp(i_base + residual, 0.0, 1.0)

        return {
            "base": i_base,
            "high_frequency": high_frequency,
            "residual": residual,
            "refined": refined,
        }

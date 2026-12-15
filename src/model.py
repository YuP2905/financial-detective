from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    override,
)

if TYPE_CHECKING:
    from torch import Tensor

import torch.nn as nn
import torch.nn.functional as F

from src.load import FEATURES


class ActionValueNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
    ):
        super().__init__()

        # Each stage has its own network. The final observation entry selects
        # that network, leaving D - 1 inputs for H hidden units and F ratios.
        self.hidden: nn.Linear = nn.Linear(input_dim, hidden_dim)
        self.output: nn.Linear = nn.Linear(hidden_dim, len(FEATURES))

    @override
    def forward(self, observation: "Tensor"):
        # Preserve the batch axis during training and accept a single (D,) state
        # at inference. The caller masks already observed ratios before selection.
        hidden = F.silu(
            self.hidden.forward(observation[..., :-1])  # (..., D - 1) -> (..., H)
        )
        return self.output.forward(hidden)  # (..., F), one score per ratio

from __future__ import annotations
from typing import (
    override,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from src.configs import ModelConfig
    from src.dataset import QueryData

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.load import FEATURES


class FingerprintEncoder(nn.Module):
    def __init__(self, config: "ModelConfig"):
        super().__init__()

        # A partial query and a complete report use the same two layers.
        self.fc1: nn.Linear = nn.Linear(
            2 * len(FEATURES),
            config.hidden_dim
        )
        self.fc2: nn.Linear = nn.Linear(
            config.hidden_dim,
            config.embedding_dim
        )

    @override
    def forward(
        self,
        batch: "QueryData",
    ):
        # B: reports in this batch, F: financial ratios per report (10).
        # Evaluation stacks all masks of a company as consecutive query rows.
        device = self.fc1.weight.device
        values = torch.as_tensor(
            batch.values,
            device=device
        ) # (B, F), standardized ratios
        visible = torch.as_tensor(
            batch.visible,
            device=device
        ) # (B, F), True for observed ratios

        # A ratio at the training mean and a hidden ratio both map to 0.
        # The second half of each row tells the encoder which zeros are observed.
        inputs = torch.cat(
            (
                values.masked_fill(~visible, 0), # (B, F)
                visible.float(),                 # (B, F)
            ),
            dim=1,
        ) # (B, F) + (B, F) -> (B, 2F)

        # Default widths: 20 -> 64 -> 32. Normalize each fingerprint separately.
        hidden = F.silu(self.fc1.forward(inputs)) # (B, 2F) -> (B, hidden_dim)
        return F.normalize(
            self.fc2.forward(hidden), # (B, hidden_dim) -> (B, embedding_dim)
            dim=1
        ) # (B, embedding_dim)

    def similarity(
        self,
        query: "QueryData",
        gallery: "QueryData",
    ):
        # Each row scores one query against all G historical reports.
        # With D = embedding_dim, the dot product of unit vectors gives cosine similarity.
        return self.forward(query) @ self.forward(gallery).T # (Q, D) @ (D, G) -> (Q, G)

    def score(
        self,
        query: "QueryData",
        gallery: "QueryData",
    ):
        with torch.inference_mode():
            scores = self.similarity(query, gallery) # (Q, G)

            # Both methods use the same NumPy ranking code on CPU.
            return np.asarray(
                scores.cpu().numpy(),
                dtype=np.float32
            ) # (Q, G)

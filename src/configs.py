from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Tuple

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from src.load import FEATURES


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class DataConfig:
    # The file manifest lists report paths relative to this directory.
    data_dir: Path = Path("data/financial_csv_500_companies")

    # Split by company before selecting years. All reports of a company stay together.
    split_seed: int = 42

    def __post_init__(self):
        if self.split_seed < 0:
            raise ValueError(
                "Split seed must be non-negative."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class EvalConfig:
    # Each budget counts all visible ratios, including the initial three.
    budgets: "Tuple[int, ...]" = (3, 4, 5)

    # Equal scores keep the shuffled column order, independent of policy training.
    gallery_seed: int = 42

    def __post_init__(self):
        if self.gallery_seed < 0:
            raise ValueError(
                "Gallery seed must be non-negative."
            )

        if (
            not self.budgets
            or len(set(self.budgets)) != len(self.budgets)
            or any(not 1 <= k <= len(FEATURES) for k in self.budgets)
        ):
            raise ValueError(
                f"Provide distinct clue budgets between 1 and {len(FEATURES)}."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class InvestigationConfig:
    # Start with three ratios for free. Two acquisitions give a final budget of five.
    initial_clues: int = 3
    steps: int = 2

    # Summarize the leading candidates for the policy, but rank the full gallery.
    top_k: int = 5

    # Greedy and linear FQI penalize the slopes, not the intercept.
    ridge: float = 0.001

    # Neural FQI uses seed + visible count for initialization and minibatch order.
    seed: int = 3407
    hidden_dim: int = 64
    epochs: int = 6
    batch_size: int = 4096 # Query-mask pairs per optimizer step
    lr: float = 0.003
    weight_decay: float = 0.01

    # Resample firms, keeping all starting triples of each selected firm together.
    bootstrap_seed: int = 3407
    bootstrap_samples: int = 10_000

    @property
    def observation_dim(self):
        # Shape: (4 * F + 2,) = (42,) for F = 10 ratios. The four F-wide blocks
        # hold values, visibility, candidate means and standard deviations.
        # The last two entries are the top-two score gap and remaining steps.
        width = len(FEATURES)
        return 4 * width + 2

    def __post_init__(self):
        # A one-dimensional cosine only compares signs, not relative magnitudes.
        if (
            self.initial_clues < 2
            or not 1 <= self.steps <= len(FEATURES) - self.initial_clues
        ):
            raise ValueError(
                f"Provide at least two clues and one step, at most {len(FEATURES)} in total."
            )

        if self.top_k < 2:
            raise ValueError(
                "Candidate summaries require at least two reports."
            )

        if not 0 <= self.seed < 2**64 - len(FEATURES):
            raise ValueError(
                "Policy seeds including the stage offset must fit in 64 bits."
            )

        if (
            not isfinite(self.lr)
            or self.lr <= 0
            or not isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError(
                "Use a finite positive learning rate and finite non-negative weight decay."
            )

        if not isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError(
                "The ridge penalty must be finite and positive."
            )

        if min(self.epochs, self.batch_size, self.hidden_dim) <= 0:
            raise ValueError(
                "Epochs, batch size and hidden dimension must be positive."
            )

        if self.bootstrap_seed < 0 or self.bootstrap_samples <= 0:
            raise ValueError(
                "Bootstrap requires a non-negative seed and a positive number of draws."
            )

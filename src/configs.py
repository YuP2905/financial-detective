from __future__ import annotations
from typing import (
    Literal,
    Optional,
    Tuple,
)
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
    data_dir: Path = Path("data/financial_csv_500_companies") # Source reports and file manifest
    output_dir: Path = Path("data/processed") # Ratio audit and cached fingerprints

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
class ModelConfig:
    # The input width is fixed by the data: F ratios and F visibility flags.
    hidden_dim: int = 64
    embedding_dim: int = 32 # Width of both query and gallery fingerprints

    def __post_init__(self):
        if self.hidden_dim <= 0 or self.embedding_dim <= 0:
            raise ValueError(
                "Hidden and embedding dimensions must be positive."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class TrainConfig:
    # Torch.manual_seed(3407) is all you need. Source: https://arxiv.org/abs/2109.08203
    seed: int = 3407 # Weight initialization, year pairs and query masks

    # Each epoch samples one pair per company and makes one optimizer step.
    epochs: int = 300
    lr: float = 0.003
    weight_decay: float = 0.01

    temperature: float = 0.1 # Divide cosine scores by this value before cross-entropy.
    eval_interval: int = 30 # Validate every N epochs and always at the last epoch.

    def __post_init__(self):
        if not 0 <= self.seed < 2**64:
            raise ValueError(
                "Training seed must be an unsigned 64-bit integer."
            )

        if self.epochs <= 0 or self.eval_interval <= 0:
            raise ValueError(
                "Epochs and evaluation interval must be positive."
            )

        # Zero disables weight decay, but is invalid for the learning rate and temperature.
        if not all(isfinite(v) and v > 0 for v in (self.lr, self.temperature)):
            raise ValueError(
                "Learning rate and temperature must be finite and positive."
            )
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError(
                "Weight decay must be finite and non-negative."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class EvalConfig:
    # Training cycles through these counts. Evaluation tries every subset of each size.
    budgets: Tuple[int, ...] = (3, 5, 10)
    gallery_seed: int = 42 # Fix the tie order independently of the training seed.

    def __post_init__(self):
        if self.gallery_seed < 0:
            raise ValueError(
                "Gallery seed must be non-negative."
            )

        # Repeating a budget would give it extra weight in the validation MRR.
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
    # Leave the original encoder experiment alone unless --investigate is supplied.
    split: Optional[Literal["val", "test"]] = None

    # Start with three ratios for free. Two acquisitions give a final budget of five.
    initial_clues: int = 3
    steps: int = 2
    top_k: int = 5 # Historical candidates used to estimate disagreement per ratio

    def __post_init__(self):
        # A one-dimensional cosine only compares signs, not relative magnitudes.
        if self.initial_clues < 2 or not 1 <= self.steps <= len(FEATURES) - self.initial_clues:
            raise ValueError(
                f"Provide at least two clues and one step, at most {len(FEATURES)} in total."
            )

        if self.top_k < 2:
            raise ValueError(
                "Candidate disagreement requires at least two reports."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class RuntimeConfig:
    device: str = "auto" # auto, cpu, cuda or cuda:N. Only auto can fall back to CPU.

    # --no-save skips the run directory, but still allows the processed data cache.
    save_results: bool = True
    results_dir: Path = Path("results")

    cpu_threads: int = 1 # Keep the small CPU batches single-threaded by default.

    def __post_init__(self):
        if self.cpu_threads <= 0:
            raise ValueError(
                "CPU thread count must be positive."
            )


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class ExperimentConfig:
    # These defaults also apply when running without command line overrides.
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    evaluation: EvalConfig = EvalConfig()
    investigation: InvestigationConfig = InvestigationConfig()
    runtime: RuntimeConfig = RuntimeConfig()

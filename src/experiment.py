from __future__ import annotations
from typing import (
    Optional,
    Sequence,
)
from argparse import (
    ArgumentParser,
    Namespace,
)
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from platform import python_version
from tempfile import mkdtemp
import json
import re
import subprocess
import numpy as np
import torch

from src.configs import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    RuntimeConfig,
    TrainConfig,
)


class _Options(Namespace):
    # Keep the defaults in the config classes. argparse updates only the supplied fields.
    def __init__(self, defaults: ExperimentConfig):
        super().__init__()

        # The split seed assigns companies, not annual reports. Changing model
        # initialization should never move a company into or out of the test set.
        self.data_dir: Path = defaults.data.data_dir
        self.output_dir: Path = defaults.data.output_dir
        self.split_seed: int = defaults.data.split_seed

        self.hidden_dim: int = defaults.model.hidden_dim
        self.embedding_dim: int = defaults.model.embedding_dim

        self.seed: int = defaults.train.seed
        self.epochs: int = defaults.train.epochs
        self.lr: float = defaults.train.lr
        self.weight_decay: float = defaults.train.weight_decay
        self.temperature: float = defaults.train.temperature
        self.eval_interval: int = defaults.train.eval_interval

        # A CLI override supplies a list, while the default is a tuple. Preserve
        # the order here because training cycles through the budgets in that order.
        self.budgets: Sequence[int] = defaults.evaluation.budgets
        self.gallery_seed: int = defaults.evaluation.gallery_seed

        self.device: str = defaults.runtime.device
        self.cpu_threads: int = defaults.runtime.cpu_threads
        self.save_results: bool = defaults.runtime.save_results
        self.results_dir: Path = defaults.runtime.results_dir


def parse_config(argv: Optional[Sequence[str]] = None):
    parser = ArgumentParser(
        description="Run the financial fingerprint pilot.",
        allow_abbrev=False,
    )

    # The data cache is shared across runs. A new split seed invalidates it.
    _ = parser.add_argument("--data-dir", type=Path)
    _ = parser.add_argument(
        "--output-dir",
        type=Path,
        help="Processed data cache, independent of --no-save.",
    )
    _ = parser.add_argument("--split-seed", type=int)

    # The encoder derives its input width from the financial ratios.
    _ = parser.add_argument("--hidden-dim", type=int)
    _ = parser.add_argument("--embedding-dim", type=int)

    _ = parser.add_argument(
        "--seed",
        type=int,
        help="Training only. Does not change the company split or gallery order.",
    )
    _ = parser.add_argument("--epochs", type=int)
    _ = parser.add_argument("--lr", type=float)
    _ = parser.add_argument("--weight-decay", type=float)
    _ = parser.add_argument("--temperature", type=float)
    _ = parser.add_argument("--eval-interval", type=int)

    # Preserve the order supplied by the user, e.g. --budgets 5 3 10.
    _ = parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        help="Clue counts for training, validation and testing.",
    )
    _ = parser.add_argument("--gallery-seed", type=int)

    _ = parser.add_argument(
        "--device",
        help="auto, cpu, cuda or cuda:N"
    )
    _ = parser.add_argument("--cpu-threads", type=int)

    _ = parser.add_argument("--results-dir", type=Path)
    _ = parser.add_argument(
        "--no-save",
        dest="save_results",
        action="store_false",
        help="Log metrics without creating a run directory.",
    )

    args = parser.parse_args(
        argv,
        namespace=_Options(ExperimentConfig())
    )

    # Rebuild the frozen configs so CLI overrides go through the same validation as defaults.
    try:
        return ExperimentConfig(
            data=DataConfig(
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                split_seed=args.split_seed,
            ),

            model=ModelConfig(
                hidden_dim=args.hidden_dim,
                embedding_dim=args.embedding_dim,
            ),
            train=TrainConfig(
                seed=args.seed,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                temperature=args.temperature,
                eval_interval=args.eval_interval,
            ),

            evaluation=EvalConfig(
                budgets=tuple(args.budgets),
                gallery_seed=args.gallery_seed,
            ),
            runtime=RuntimeConfig(
                device=args.device,
                save_results=args.save_results,
                results_dir=args.results_dir,
                cpu_threads=args.cpu_threads,
            ),
        )
    except ValueError as error:
        parser.error(str(error))


def resolve_device(requested: str):
    # Respect an explicit CPU request even if a GPU is available.
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")

    # Check the spelling first so cuda:-1 is reported as an invalid request even
    # on a machine without CUDA. A valid request can still fail the hardware check.
    if requested not in ("auto", "cuda") and not re.fullmatch(r"cuda:[0-9]+", requested):
        raise ValueError(
            f"Invalid device {requested!r}. Choose auto, cpu, cuda or cuda:N."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested {requested}, but CUDA is unavailable."
        )

    # Bare cuda uses the current device, which need not be cuda:0. An explicit
    # cuda:N selects an index among the devices visible to this process.
    index = (
        int(requested[5:]) if requested.startswith("cuda:")
        else torch.cuda.current_device()
    )
    if index >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device {index} is not available."
        )

    return torch.device("cuda", index)


def _git(*args: str):
    # Look up the code revision relative to this project, not the caller's working directory.
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # A source archive may have no Git metadata. Unknown is different from clean.
        return None


def create_run(config: ExperimentConfig, device: torch.device):
    # Return before reading Git metadata or creating directories. The caller has
    # already prepared the dataset, and metrics still go to the terminal.
    if not config.runtime.save_results:
        return None

    # The audit includes excluded rows and their reasons. Two runs can use the
    # same cache path but different reports, splits or exclusion decisions.
    audit = config.data.output_dir / "annual_ratios.csv"
    status = _git("status", "--porcelain")

    # Keep both the requested device (e.g. auto) and the one used (e.g. cuda:0).
    snapshot = {
        **asdict(config),
        "method": "contrastive",
        "resolved_device": str(device),

        "python": python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),

        # An empty status means clean. None means Git could not tell us. A dirty
        # flag warns that checking out HEAD alone will not restore the working tree.
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "annual_ratios_sha256": sha256(audit.read_bytes()).hexdigest(),
    }

    # The random suffix keeps runs started in the same second in separate directories.
    parent = config.runtime.results_dir / "contrastive"
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime("%Y%m%d_%H%M%S_")
    directory = Path(
        mkdtemp(
            prefix=prefix,
            dir=parent
        )
    )

    # Write the settings before the first epoch or episode. A failed run still
    # leaves the exact arguments and data fingerprint needed to investigate it.
    _ = (directory / "config.json").write_text(
        json.dumps(
            snapshot,
            default=str,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    return directory

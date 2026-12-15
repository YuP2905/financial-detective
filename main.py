from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        List,
        Literal,
        Optional,
    )

from argparse import (
    ArgumentParser,
    Namespace,
)
from pathlib import Path
import torch

from src.configs import (
    DataConfig,
    EvalConfig,
    InvestigationConfig,
)
from src.dataset import prepare_history
from src.history import History
from src.investigate import investigate


class Options(Namespace):
    # Use the same report limit and weighting rule for training and validation.
    history: int = 1
    pool: "Literal['mean', 'recency']" = "mean"

    # Only validation changes when we move the cutoff or restrict the cohort.
    gap: int = 1
    cohort_by: "Optional[int]" = None
    results_dir: "Optional[Path]" = None

    @property
    def output_dir(self):
        if self.results_dir is not None:
            return self.results_dir

        # The gap study fixes the cohort at 2016. Its one-year gap has fewer
        # firms than the main experiment, so it must not overwrite mean-1.
        root = Path("results/paper")
        if self.cohort_by == 2016 and self.history == 1 and self.pool == "mean":
            return root / f"gap-{self.gap}"

        # Keep the same directory on reruns, including non-default cutoffs.
        name = f"{self.pool}-{self.history}"
        if self.gap != 1:
            name += f"-gap-{self.gap}"
        if self.cohort_by is not None:
            name += f"-cohort-{self.cohort_by}"

        return root / name


def parse_options(argv: "Optional[List[str]]" = None):
    parser = ArgumentParser(
        description="Identify the firms behind 2024 annual reports using five ratios.",
        allow_abbrev=False,
    )

    # A limit counts valid reports, not calendar years. Zero keeps all reports.
    _ = parser.add_argument(
        "--history",
        type=int,
        help="Latest N reports per firm (default: 1; 0: all)",
    )
    _ = parser.add_argument(
        "--pool",
        choices=("mean", "recency"),
        help="Equal or inverse-age weights",
    )

    # The gap study keeps the 2016 cohort even when newer reports are eligible.
    _ = parser.add_argument(
        "--gap",
        type=int,
        help="Minimum age of validation reports in fiscal years (default: 1)",
    )
    _ = parser.add_argument(
        "--cohort-by",
        type=int,
        help="Require a valid report by this year (2016 for the gap study)",
    )

    _ = parser.add_argument(
        "--results-dir",
        type=Path,
        help="Override the fixed output directory (default experiment: results/paper/mean-1)",
    )

    return parser.parse_args(argv, namespace=Options())


def main():
    # Check the history window and source manifest before creating any output.
    args = parse_options()
    history = History(
        limit=args.history,
        pool=args.pool,
        gap=args.gap,
        cohort_by=args.cohort_by,
    )

    source = DataConfig()
    if not (source.data_dir / "financial_csv_columns.csv").is_file():
        raise FileNotFoundError(
            f"Extract the course dataset under {source.data_dir} before running the experiment."
        )

    # Keep one row per valid report. Only training rows determine the scaling
    # of the ten ratios shared by the queries and historical fingerprints.
    torch.set_num_threads(1)
    output = args.output_dir
    data = prepare_history(
        data_dir=source.data_dir,
        output_dir=output,
        seed=source.split_seed,
    )

    # All policies see the same starting triples and shuffled candidate order.
    investigate(
        data,
        InvestigationConfig(),
        gallery_seed=EvalConfig().gallery_seed,
        output_dir=output,
        history=history,
    )


if __name__ == "__main__":
    main()

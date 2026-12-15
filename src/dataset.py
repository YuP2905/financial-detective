from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path
    from typing import (
        Dict,
        List,
        Literal,
        Optional,
    )
    from numpy.typing import NDArray
    from src.load import AnnualReport

    type Split = Literal["train", "val", "test"]

from dataclasses import dataclass
from tqdm import tqdm
import csv
import numpy as np

from src.load import (
    FEATURES,
    get_report_paths,
    read_annual_reports,
)

# Training statistics and policies use reports through 2022. Validation uses
# a later query year and a separate historical cutoff for each experiment.
TRAIN_END_YEAR = 2022
VALIDATION_YEAR = 2024

# These companies were inspected during data preparation. Never use them
# to estimate performance on unseen companies.
EXAMPLE_CODES = {"000020", "000040", "005930", "021320", "004440"}


@dataclass(
    kw_only=True,
    repr=True,
    slots=True,
)
class QueryData:
    # Only the mask distinguishes hidden entries from visible standardized zeros.
    values: "NDArray[np.float32]"  # shape: (num_queries, num_features)
    visible: "NDArray[np.bool_]"   # shape: (num_queries, num_features), True: observed


@dataclass(
    kw_only=True,
    repr=True,
    slots=True,
)
class FingerprintData:
    # One row per (stock_code, year). These three fields are not model inputs.
    stock_code: "NDArray[np.str_]"  # shape: (num_reports,)
    year: "NDArray[np.int16]"       # shape: (num_reports,)
    split: "NDArray[np.str_]"       # shape: (num_reports,)

    ratios: "NDArray[np.float32]"   # shape: (num_reports, num_features)
    mean: "NDArray[np.float32]"     # shape: (num_features,)
    std: "NDArray[np.float32]"      # shape: (num_features,)

    def indices(
        self,
        split: "Literal['train', 'val']",
        year: "Optional[int]" = None,
    ):
        # Keep indices into the original report matrix, not a renumbered subset.
        rows = np.equal(self.split, split)
        if year is not None:
            rows &= np.equal(self.year, year)
        return np.flatnonzero(rows)  # (num_selected_reports,)


def split_companies(
    codes: "List[str]",
    seed: int,
):
    # Sorting makes the seeded split independent of manifest order. Only firms
    # not used during data preparation can enter validation or the holdout.
    shuffled = sorted(set(codes) - EXAMPLE_CODES)
    np.random.default_rng(seed).shuffle(shuffled)

    # 500 companies: 75 val, 125 test, 300 train (including EXAMPLE_CODES).
    val_end = round(len(codes) * 0.15)
    test_end = val_end + round(len(codes) * 0.25)

    splits: "Dict[str, Split]" = {code: "train" for code in codes}
    for code in shuffled[:val_end]:
        splits[code] = "val"
    for code in shuffled[val_end:test_end]:
        splits[code] = "test"

    return splits


def select_years(
    reports: "Dict[int, AnnualReport]",
    split: "Literal['train', 'val']",
):
    # Include missing years in the audit, but never pull in later fiscal years.
    end = TRAIN_END_YEAR if split == "train" else VALIDATION_YEAR

    # year -> first exclusion reason. An empty string means the report is kept.
    reasons: "Dict[int, str]" = {}
    for year in range(2016, end + 1):
        report = reports.get(year)
        if report is None:
            reasons[year] = "no_annual_report"
        elif report.disclosed.year != year + 1:
            # e.g. a 2022 report corrected in 2025 was not available in 2023.
            reasons[year] = "outside_disclosure_window"
        else:
            reasons[year] = report.exclusion_reason()

    # A training pair needs an earlier fingerprint and a later query from the
    # same firm. Validation pairs are matched only after applying the requested gap.
    usable = [year for year, reason in reasons.items() if not reason]
    if split == "train" and len(usable) == 1:
        reasons[usable[0]] = "no_valid_partner"

    return reasons


def prepare_history(
    data_dir: "Path",
    output_dir: "Path",
    seed: int,
):
    # Assign all years of a firm to one split before checking report availability.
    paths = get_report_paths(data_dir)
    splits = split_companies(list(paths), seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "history_ratios.csv"
    codes: "List[str]" = []
    years: "List[int]" = []
    ratios: "List[List[Optional[float]]]" = []

    # The CSV includes excluded company-years. Only selected rows go into the array.
    with audit_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow((
            "stock_code",
            "split",
            "year",
            "disclosed",
            "excluded_reason",
            *FEATURES,
        ))

        progress = tqdm(
            sorted(paths),
            desc="Processing annual reports",
            total=len(paths),
            unit="company",
            dynamic_ncols=True,
            leave=False,
            disable=None,
        )
        for code in progress:
            # The held-out firms are counted in the split but their files stay closed.
            split = splits[code]
            if split == "test":
                continue

            reports = read_annual_reports(paths[code])
            reasons = select_years(reports, split)

            for year, reason in reasons.items():
                # A missing report leaves all ratio cells blank. A rejected report
                # can still contain valid amounts that explain the exclusion.
                report = reports.get(year)
                disclosed = report.disclosed if report else None
                values: "List[Optional[float]]" = (
                    report.ratios() if report else [None] * len(FEATURES)
                )
                writer.writerow((
                    code,
                    split,
                    year,
                    disclosed,
                    reason,
                    *values,
                ))

                if reason:
                    continue

                codes.append(code)
                years.append(year)
                ratios.append(values)

            progress.set_postfix_str(f"kept={len(ratios)}", refresh=False)

    # All 10 ratios must be available before masking any clues.
    matrix = np.asarray(ratios, dtype=np.float32)  # (num_reports, num_features)
    labels = np.asarray(
        [splits[code] for code in codes],
        dtype=np.str_,
    )  # (num_reports,)
    if set(labels) != {"train", "val"} or not np.isfinite(matrix).all():
        raise ValueError(
            f"Empty training or validation split, or invalid ratios. Check {audit_path}"
        )

    # Reduce over training reports (axis 0), keeping one mean and scale per ratio.
    # The gallery and queries share these statistics, including in validation.
    train = matrix[np.equal(labels, "train")]  # (num_train_reports, num_features)
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)  # (num_features,)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)  # (num_features,)
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(np.equal(std, 0))
    ):
        raise ValueError(
            f"Invalid training statistics or constant feature. Check {audit_path}"
        )

    return FingerprintData(
        stock_code=np.asarray(codes, dtype=np.str_),
        year=np.asarray(years, dtype=np.int16),
        split=labels,
        ratios=matrix,
        mean=mean,
        std=std,
    )

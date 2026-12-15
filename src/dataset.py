from __future__ import annotations
from typing import (
    Dict,
    List,
    Literal,
    Optional,
    cast,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from numpy.lib.npyio import NpzFile
    from numpy.typing import NDArray
    from src.load import AnnualReport

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tqdm import tqdm
import csv
import numpy as np

from src.load import (
    FEATURES,
    get_report_paths,
    read_annual_reports,
)
from src.logger import logger

type Split = Literal["train", "val", "test"]

GALLERY_YEAR = 2022
TRAIN_END_YEAR = GALLERY_YEAR
VALIDATION_YEAR = 2024
QUERY_YEAR = {
    "val": 2024,   # 2022 -> 2024
    "test": 2025,  # 2022 -> 2025
}

# These companies were inspected when designing the pilot. Never use them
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
        split: Split,
        year: Optional[int] = None,
    ):
        # e.g. indices("test", 2022) for the gallery, indices("test", 2025) for queries.
        rows = np.equal(self.split, split)
        if year is not None:
            rows &= np.equal(self.year, year)
        return np.flatnonzero(rows)

    def observe(
        self,
        indices: "NDArray[np.intp]",
        budget: int,
        seed: int,
    ):
        if not 1 <= budget <= len(FEATURES):
            raise ValueError(
                f"Invalid clue budget: {budget}"
            )

        ratios = self.ratios[indices] # (num_queries, num_features)

        # Assign each feature a random rank per query. With the same seed and
        # row order, budget=5 keeps the 3 clues from budget=3 and adds 2 more.
        rng = np.random.default_rng(seed)
        ranks = rng.random(ratios.shape).argsort(axis=1) # 0, ..., num_features - 1
        visible = ranks < budget # (num_queries, num_features)

        # Mask after normalization. Otherwise a hidden value becomes -mean / std.
        values = (ratios - self.mean) / self.std
        values[~visible] = 0

        return QueryData(
            values=values,
            visible=visible,
        )

def split_companies(
    codes: List[str],
    seed: int,
):
    # Split by company before filtering years. All reports from one company
    # belong to the same split, including the 2022 gallery reports.
    shuffled = sorted(set(codes) - EXAMPLE_CODES)
    np.random.default_rng(seed).shuffle(shuffled)

    # 500 companies: 75 val, 125 test, 300 train (including EXAMPLE_CODES).
    val_end = round(len(codes) * 0.15)
    test_end = val_end + round(len(codes) * 0.25)

    splits: Dict[str, Split] = {code: "train" for code in codes}
    for code in shuffled[:val_end]:
        splits[code] = "val"
    for code in shuffled[val_end:test_end]:
        splits[code] = "test"
    return splits


def select_years(
    reports: Dict[int, "AnnualReport"],
    split: Split,
    *,
    temporal: bool = False,
):
    if split == "train":
        years = range(2016, GALLERY_YEAR + 1)
    elif temporal and split == "val":
        # Eligibility depends on the query year and cutoff, not a 2022 anchor.
        years = range(2016, QUERY_YEAR[split] + 1)
    else:
        years = (GALLERY_YEAR, QUERY_YEAR[split])

    # year -> first exclusion reason. An empty string means the report is kept.
    reasons: Dict[int, str] = {}
    for year in years:
        report = reports.get(year)
        if report is None:
            reasons[year] = "no_annual_report"
        elif report.disclosed.year != year + 1:
            # e.g. a 2022 report corrected in 2025 was not available in 2023.
            reasons[year] = "outside_disclosure_window"
        else:
            reasons[year] = report.exclusion_reason()

    # A single year cannot form a positive pair. For val/test, drop the
    # corresponding gallery entry as well if the query is missing (and vice versa).
    usable = [year for year, reason in reasons.items() if not reason]
    if len(usable) == 1 and not (temporal and split == "val"):
        reasons[usable[0]] = "no_valid_partner"
    return reasons


def _build_dataset(
    paths: Dict[str, List[Path]],
    audit_path: Path,
    seed: int,
    *,
    temporal: bool = False,
):
    splits = split_companies(
        list(paths),
        seed=seed,
    )
    codes: List[str] = []
    years: List[int] = []
    ratios: List[List[Optional[float]]] = []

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
            split = splits[code]
            if temporal and split == "test":
                continue
            reports = read_annual_reports(paths[code])
            reasons = select_years(reports, split, temporal=temporal)

            for year, reason in reasons.items():
                report = reports.get(year)
                disclosed = report.disclosed if report else None
                values: List[Optional[float]] = (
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
    matrix = np.asarray(ratios, dtype=np.float32) # (num_reports, num_features)
    labels = np.asarray(
        [splits[code] for code in codes],
        dtype=np.str_,
    ) # (num_reports,)
    expected = {"train", "val"} if temporal else {"train", "val", "test"}
    if set(labels) != expected or not np.isfinite(matrix).all():
        raise ValueError(
            "Empty split or invalid ratios. Check annual_ratios.csv"
        )

    # Use the same training statistics for the gallery and queries.
    train = matrix[np.equal(labels, "train")] # (num_train_reports, num_features)
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32) # (num_features,)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32) # (num_features,)
    if np.any(np.equal(std, 0)):
        raise ValueError(
            "Constant training feature. Check annual_ratios.csv"
        )

    return FingerprintData(
        stock_code=np.asarray(codes, dtype=np.str_),
        year=np.asarray(years, dtype=np.int16),
        split=labels,
        ratios=matrix,
        mean=mean,
        std=std,
    )


def prepare_history(
    data_dir: Path,
    output_dir: Path,
    seed: int,
):
    # Do not reuse the two-year validation cache or open held-out test reports.
    output_dir.mkdir(parents=True, exist_ok=True)
    return _build_dataset(
        get_report_paths(data_dir),
        output_dir / "history_ratios.csv",
        seed,
        temporal=True,
    )


def prepare_data(
    data_dir: Path,
    output_dir: Path,
    seed: int,
):
    paths = get_report_paths(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "fingerprints.npz"
    audit_path = output_dir / "annual_ratios.csv"

    # Include both preprocessing modules, so changing a rule invalidates
    # the old split and normalization even if the source CSVs are unchanged.
    digest = sha256(str(seed).encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("load.py").read_bytes())
    digest.update((data_dir / "financial_csv_columns.csv").read_bytes())
    report_paths = [path for files in paths.values() for path in files]
    progress = tqdm(
        report_paths,
        desc="Checking report files",
        total=len(report_paths),
        unit="file",
        dynamic_ncols=True,
        leave=False,
        disable=None,
    )
    for path in progress:
        digest.update(path.read_bytes())
    key = digest.hexdigest()

    # The CSV and NPZ must come from the same run.
    if cache_path.is_file() and audit_path.is_file():
        audit_key = sha256(audit_path.read_bytes()).hexdigest()
        # np.load also accepts .npy. This cache is a .npz with mixed dtypes.
        with cast(
            "NpzFile[np.generic]",
            np.load(cache_path, allow_pickle=False),
        ) as cache:
            if str(cache["key"]) == key and str(cache["audit_key"]) == audit_key:
                logger.info(f"Loading cached fingerprints from {cache_path}")
                return FingerprintData(
                    stock_code=np.asarray(cache["stock_code"], dtype=np.str_),
                    year=np.asarray(cache["year"], dtype=np.int16),
                    split=np.asarray(cache["split"], dtype=np.str_),
                    ratios=np.asarray(cache["ratios"], dtype=np.float32),
                    mean=np.asarray(cache["mean"], dtype=np.float32),
                    std=np.asarray(cache["std"], dtype=np.float32),
                )

    logger.info(f"Building fingerprints from {len(report_paths)} files for {len(paths)} companies.")
    data = _build_dataset(
        paths,
        audit_path,
        seed=seed,
    )
    np.savez_compressed(
        cache_path,
        key=key,
        audit_key=sha256(audit_path.read_bytes()).hexdigest(),
        seed=seed,
        features=FEATURES,
        stock_code=data.stock_code,
        year=data.year,
        split=data.split,
        ratios=data.ratios,
        mean=data.mean,
        std=data.std,
    )
    logger.info(f"Saved {cache_path} and {audit_path}")
    return data

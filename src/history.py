from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Literal,
        Optional,
        Tuple,
    )
    from numpy.typing import NDArray
    from src.dataset import FingerprintData

from dataclasses import dataclass
import numpy as np

from src.dataset import (
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
)


@dataclass(
    frozen=True,
    slots=True,
    kw_only=True,
)
class History:
    # Keep the latest valid report by default. Zero keeps all eligible reports.
    limit: int = 1
    pool: "Literal['mean', 'recency']" = "mean"  # Equal or inverse-age weights

    # Only validation uses the minimum age in fiscal years. For paired comparisons,
    # require a valid report by cohort_by so both cutoffs admit the same firms.
    gap: int = 1
    cohort_by: "Optional[int]" = None

    def __post_init__(self):
        if self.limit < 0 or self.pool not in ("mean", "recency"):
            raise ValueError(
                "Choose a non-negative report limit and mean or recency pooling."
            )

        # The earliest available fiscal year is 2016, even for the oldest cohort.
        if not 1 <= self.gap <= VALIDATION_YEAR - 2016:
            raise ValueError(
                f"Validation gap must be between 1 and {VALIDATION_YEAR - 2016} years."
            )
        if (
            self.cohort_by is not None
            and not 2016 <= self.cohort_by <= VALIDATION_YEAR - self.gap
        ):
            raise ValueError(
                f"Common cohort year must be between 2016 and {VALIDATION_YEAR - self.gap}."
            )


@dataclass(
    frozen=True,
    slots=True,
    kw_only=True,
)
class Snapshot:
    # G candidates, F ratios, N matched queries. A training candidate may have
    # no query this year, so N can be smaller than G.
    codes: "List[str]"              # (G,), shuffled gallery order
    years: "List[Tuple[int, ...]]"  # G tuples of selected years, oldest to newest
    available: "List[int]"          # (G,), report counts before applying the limit
    values: "NDArray[np.float32]"   # (G, F), one pooled fingerprint per candidate
    queries: "NDArray[np.intp]"     # (N,), original report rows in stock code order


def snapshot(
    data: "FingerprintData",
    history: History,
    seed: int,
    *,
    training_year: "Optional[int]" = None,
):
    # A training query sees the prefix ending before its own fiscal year.
    # Staleness experiments vary only the validation cutoff, keeping fits fixed.
    if training_year is None:
        split: "Literal['train', 'val']" = "val"
        year = VALIDATION_YEAR
        cutoff = year - history.gap
    else:
        if not 2016 < training_year <= TRAIN_END_YEAR:
            raise ValueError(
                f"Training queries must be between 2017 and {TRAIN_END_YEAR}."
            )
        split = "train"
        year = training_year
        cutoff = year - 1

    # Index original rows by company and year. A report between the cutoff
    # and the query year is neither history nor a query for this snapshot.
    past: "Dict[str, Dict[int, int]]" = {}
    queries: "Dict[str, int]" = {}
    for index in data.indices(split):
        row = int(index)
        code = data.stock_code.item(row)
        fiscal = data.year.item(row)

        if fiscal == year:
            if code in queries:
                raise ValueError(
                    f"Duplicate query: {code} in {year}."
                )
            queries[code] = row
        elif 2016 <= fiscal <= cutoff:
            rows = past.setdefault(code, {})
            if fiscal in rows:
                raise ValueError(
                    f"Duplicate historical report: {code} in {fiscal}."
                )
            rows[fiscal] = row

    # A positive match needs both a query and an earlier report from the same firm.
    # Check cohort eligibility before limiting the number of reports per fingerprint.
    matched = sorted(queries.keys() & past.keys())
    if split == "val" and history.cohort_by is not None:
        matched = [c for c in matched if min(past[c]) <= history.cohort_by]

    # Training negatives need no future report. Validation uses exactly one query
    # per candidate and requires at least one alternative to the correct firm.
    codes = sorted(past) if split == "train" else matched.copy()
    if split == "val" and len(codes) < 2:
        raise ValueError(
            f"Insufficient history for {year} queries with cutoff {cutoff}."
        )

    # Shuffle only the gallery, leaving query order fixed for paired comparisons.
    np.random.default_rng(seed).shuffle(codes)
    values = np.empty(
        (len(codes), len(data.mean)),
        dtype=np.float32,
    )  # (G, F)
    years: "List[Tuple[int, ...]]" = []
    for j, code in enumerate(codes):
        # A cap of two means two actual reports, not two calendar slots.
        selected = sorted(past[code])
        if history.limit:
            selected = selected[-history.limit:]
        years.append(tuple(selected))

        # H is the number of selected reports for this company. Standardize
        # each ratio with training statistics before pooling over years (axis 0).
        indices = [past[code][t] for t in selected]
        reports = (data.ratios[indices] - data.mean) / data.std  # (H, F)
        if len(selected) == 1:
            values[j] = reports[0]
        elif history.pool == "mean":
            values[j] = reports.mean(axis=0, dtype=np.float64)
        else:
            # Inverse fiscal age, normalized within company. Gaps are not filled.
            weights = 1.0 / np.asarray(
                [year - t for t in selected],
                dtype=np.float64,
            )  # (H,)
            values[j] = (weights / weights.sum()) @ reports  # (H,) @ (H, F) -> (F,)

    return Snapshot(
        codes=codes,
        years=years,
        available=[len(past[c]) for c in codes],
        values=values,
        queries=np.asarray(
            [queries[c] for c in matched],
            dtype=np.intp,
        ),
    )

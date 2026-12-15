from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import (
        List,
        Literal,
    )
    from numpy.typing import NDArray
    from src.configs import EvalConfig
    from src.dataset import FingerprintData
    from src.history import Snapshot

from dataclasses import dataclass
from itertools import combinations
import numpy as np

from src.dataset import (
    VALIDATION_YEAR,
    QueryData,
)
from src.load import FEATURES


@dataclass(
    kw_only=True,
    repr=True,
    slots=True,
)
class Ranking:
    # Rows index N query companies. Columns index M visibility masks per company.
    rank: "NDArray[np.intp]"  # (N, M), position of the correct company, starting at 1
    top1: "NDArray[np.intp]"  # (N, M), column of the predicted company, starting at 0

    @property
    def mrr(self):
        # Every company has the same M masks, so each company contributes equally.
        return float((1.0 / self.rank).mean())

    def recall(self, k: int):
        # Each query has exactly one matching fingerprint in the gallery.
        return float(np.less_equal(self.rank, k).mean())


@dataclass(
    kw_only=True,
    repr=True,
    slots=True,
)
class RetrievalSet:
    split: "Literal['val']"
    budget: int  # Number of visible ratios per query

    # G fingerprints, N query companies, M masks per company, F ratios.
    gallery: QueryData  # (G, F), complete fingerprints in shuffled order
    query: QueryData    # (N * M, F), row i * M + j belongs to company i and mask j

    gallery_codes: "List[str]"  # (G,)
    query_codes: "List[str]"    # (N,)
    target: "NDArray[np.intp]"  # (N,), correct gallery column for all M masks of each company
    clues: "List[str]"          # (M,), ratio names in the same order as the masks

    def rank_scores(
        self,
        scores: "NDArray[np.float32] | NDArray[np.float64]",
    ):
        # Each masked query must have one finite score for every candidate.
        n, m = len(self.target), len(self.clues)
        if (
            scores.shape != (n * m, len(self.gallery_codes))
            or not np.isfinite(scores).all()
        ):
            raise ValueError(
                f"Invalid retrieval scores: {scores.shape}"
            )

        # Sort gallery columns within each query. Ties keep the seeded gallery order.
        order = np.argsort(
            -scores,
            axis=1,  # (N * M, G), highest score first
            kind="stable",
        ).reshape(
            n,
            m,
            -1,
        )  # (N, M, G), gallery columns in descending score order

        # e.g. order = [2, 0, 1], target = 0: the correct report ranks 2nd, top1 is column 2.
        match = np.equal(
            order,
            self.target[:, None, None],  # (N, 1, 1), shared across masks and rank positions
        )  # (N, M, G), one True per ranking along axis 2

        return Ranking(
            rank=np.argmax(match, axis=2) + 1,
            top1=order[:, :, 0],
        )


def retrieval_sets(
    data: "FingerprintData",
    split: str,
    config: "EvalConfig",
    *,
    snapshot: "Snapshot",
):
    # Reject training rows and other fiscal years before pairing by stock code.
    query_rows = snapshot.queries  # (N,), indices into the original report matrix
    if (
        split != "val"
        or query_rows.ndim != 1
        or np.any(query_rows < 0)
        or np.any(query_rows >= len(data.year))
        or not np.equal(data.split[query_rows], split).all()
        or not np.equal(data.year[query_rows], VALIDATION_YEAR).all()
    ):
        raise ValueError(
            f"Expected a validation snapshot with {VALIDATION_YEAR} queries."
        )

    # Rebuild the code-to-column mapping after shuffling. Every query needs one match.
    gallery_codes = snapshot.codes
    query_codes = [
        data.stock_code.item(query_rows.item(i))
        for i in range(len(query_rows))
    ]
    columns = {code: i for i, code in enumerate(gallery_codes)}
    if (
        len(columns) < 2
        or len(columns) != len(gallery_codes)
        or len(columns) != len(query_rows)
        or set(columns) != set(query_codes)
    ):
        raise ValueError(
            "Expected one fingerprint and one query per validation company."
        )

    target = np.asarray(
        [columns[code] for code in query_codes],
        dtype=np.intp,
    )  # (N,), target[i] is a gallery column, not a row in the source data

    # Historical fingerprints are already standardized and fully visible. Apply
    # the same training statistics to each query before masking any ratios.
    gallery = QueryData(
        values=snapshot.values,
        visible=np.ones_like(snapshot.values, dtype=np.bool_),
    )
    values = (data.ratios[query_rows] - data.mean) / data.std  # (N, F)
    if (
        gallery.values.shape != (len(columns), len(FEATURES))
        or not np.isfinite(gallery.values).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Expected complete, finite fingerprints and queries."
        )

    # For 3, 4 and 5 clues, each company has 120, 210 and 252 masks, respectively.
    sets: "List[RetrievalSet]" = []
    for budget in config.budgets:
        subsets = list(
            combinations(
                range(len(FEATURES)),
                budget,
            )
        )

        # Each subset defines one mask. Keep its ratio names in feature order
        # so a recorded clue list identifies the exact visible columns.
        masks = np.zeros(
            (len(subsets), len(FEATURES)),
            dtype=np.bool_,
        )  # (M, F), True means the ratio is visible
        clues: "List[str]" = []
        for i, subset in enumerate(subsets):
            masks[i, list(subset)] = True
            clues.append("|".join(FEATURES[j] for j in subset))

        # Broadcast the same M masks across firms. Zero out hidden entries after
        # standardization, so they reveal neither an amount nor a feature mean.
        masked = np.where(
            masks[None, :, :],   # (1, M, F)
            values[:, None, :],  # (N, 1, F)
            np.float32(0),
        )  # (N, M, F)

        # Flatten company and mask axes together. Repeat the mask block in the
        # same order so rank_scores can recover each company's M rankings.
        query = QueryData(
            values=masked.reshape(-1, len(FEATURES)),      # (N * M, F)
            visible=np.tile(masks, (len(query_rows), 1)),  # (N * M, F)
        )

        sets.append(
            RetrievalSet(
                split=split,
                budget=budget,
                gallery=gallery,
                query=query,
                gallery_codes=gallery_codes,
                query_codes=query_codes,
                target=target,
                clues=clues,
            )
        )

    return sets

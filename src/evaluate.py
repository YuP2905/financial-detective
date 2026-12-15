from __future__ import annotations
from typing import (
    List,
    Literal,
    Optional,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from pathlib import Path
    from src.configs import EvalConfig
    from src.dataset import FingerprintData
    from src.history import Snapshot
    from src.model import FingerprintEncoder

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
import csv
import numpy as np

from src.baseline import masked_cosine
from src.dataset import (
    GALLERY_YEAR,
    QUERY_YEAR,
    QueryData,
)
from src.load import FEATURES
from src.logger import logger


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
    split: "Literal['val', 'test']"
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
    split: Literal["val", "test"],
    config: "EvalConfig",
    *,
    snapshot: Optional["Snapshot"] = None,
):
    if snapshot is None:
        gallery_rows = data.indices(split, GALLERY_YEAR)
        query_rows = data.indices(split, QUERY_YEAR[split])
        np.random.default_rng(config.gallery_seed).shuffle(gallery_rows)
        gallery_codes = [data.stock_code.item(int(i)) for i in gallery_rows]
        gallery = data.observe(
            gallery_rows,
            budget=len(FEATURES),
            seed=config.gallery_seed,
        ) # (G, F)
    else:
        if split != "val":
            raise ValueError(
                "Historical snapshots are for validation only."
            )
        gallery_codes = snapshot.codes
        query_rows = snapshot.queries
        gallery = QueryData(
            values=snapshot.values,
            visible=np.ones_like(snapshot.values, dtype=np.bool_),
        )

    # Rebuild the code-to-column mapping after shuffling. Every query needs one match.
    query_codes = [data.stock_code.item(int(i)) for i in query_rows]
    columns = {code: i for i, code in enumerate(gallery_codes)}
    if (
        not columns
        or len(columns) != len(gallery_codes)
        or len(columns) != len(query_rows)
        or set(columns) != set(query_codes)
    ):
        raise ValueError(
            f"Expected one gallery and one query per company in {split}."
        )

    target = np.asarray(
        [columns[code] for code in query_codes],
        dtype=np.intp,
    ) # (N,)

    # Only the newer reports are masked.
    values = (data.ratios[query_rows] - data.mean) / data.std # (N, F)

    # For 3, 5 and 10 clues, each company has 120, 252 and 1 query masks, respectively.
    sets: List[RetrievalSet] = []
    for budget in config.budgets:
        subsets = list(
            combinations(
                range(len(FEATURES)),
                budget
            )
        )

        # Keep the readable clue names aligned with the mask rows for the rankings CSV.
        masks = np.zeros(
            (len(subsets), len(FEATURES)),
            dtype=np.bool_
        ) # (M, F)
        clues: List[str] = []
        for i, subset in enumerate(subsets):
            masks[i, list(subset)] = True
            clues.append("|".join(FEATURES[j] for j in subset))

        # Apply the same M masks to every company before flattening the first two axes.
        masked = np.where(
            masks[None, :, :],  # (1, M, F)
            values[:, None, :], # (N, 1, F)
            np.float32(0),
        ) # (N, M, F)

        query = QueryData(
            values=masked.reshape(-1, len(FEATURES)),     # (N * M, F)
            visible=np.tile(masks, (len(query_rows), 1)), # (N * M, F)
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


def evaluate(
    model: "FingerprintEncoder",
    sets: List[RetrievalSet],
    output_dir: Optional["Path"],
):
    split = sets[0].split

    with ExitStack() as files:
        metrics = rankings = None
        if output_dir is not None:
            summary = output_dir / f"{split}_metrics.csv"
            cases = output_dir / f"{split}_rankings.csv"

            metrics = csv.writer(
                files.enter_context(
                    summary.open(
                        "w",
                        newline="",
                        encoding="utf-8",
                    )
                )
            )
            rankings = csv.writer(
                files.enter_context(
                    cases.open(
                        "w",
                        newline="",
                        encoding="utf-8",
                    )
                )
            )

            # One summary row per method and budget, one paired row per query.
            metrics.writerow((
                "method",
                "budget",
                "companies",
                "masks",
                "recall_1",
                "recall_5",
                "mrr",
            ))
            rankings.writerow((
                "stock_code",
                "budget",
                "clues",
                "cosine_rank",
                "contrastive_rank",
                "cosine_top1",
                "contrastive_top1",
            ))

        for batch in sets:
            budget = batch.budget

            # Use identical query masks, candidate order and tie handling for both methods.
            cosine = batch.rank_scores(
                masked_cosine(
                    batch.query,
                    batch.gallery.values,
                )
            )
            learned = batch.rank_scores(
                model.score(
                    batch.query,
                    batch.gallery,
                )
            )

            for name, result in (("cosine", cosine), ("contrastive", learned)):
                r1, r5, mrr = result.recall(1), result.recall(5), result.mrr
                if metrics is not None:
                    metrics.writerow((
                        name,
                        budget,
                        *result.rank.shape,
                        r1,
                        r5,
                        mrr,
                    ))

                logger.info(
                    f"{split:4} | {name:11} | {budget:2} clues | R@1 {r1:.2%} | R@5 {r5:.2%} | MRR {mrr:.4f}"
                )

            if rankings is None:
                continue

            # Convert predicted gallery columns back to stock codes, including misses.
            for i, code in enumerate(batch.query_codes):
                for j, clues in enumerate(batch.clues):
                    rankings.writerow((
                        code,
                        budget,
                        clues,
                        cosine.rank.item(i, j),
                        learned.rank.item(i, j),
                        batch.gallery_codes[cosine.top1.item(i, j)],
                        batch.gallery_codes[learned.top1.item(i, j)],
                    ))

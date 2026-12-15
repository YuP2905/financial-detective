from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        List,
        assert_type,
    )
    from numpy.typing import NDArray
    from src.evaluate import RetrievalSet

from unittest import TestCase
import numpy as np

from src.baseline import masked_cosine
from src.configs import EvalConfig
from src.dataset import (
    FingerprintData,
    QueryData,
)
from src.evaluate import (
    Ranking,
    retrieval_sets,
)
from src.history import (
    History,
    snapshot,
)
from src.load import FEATURES


def make_data():
    # Interleave splits and reverse query order. Neither validation firm needs
    # a report for a specific historical year, and one skips the latest year.
    return FingerprintData(
        stock_code=np.array(["A", "001", "B", "002", "A", "002", "B", "001"]),
        year=np.array(
            [2021, 2023, 2018, 2020, 2019, 2024, 2022, 2024],
            dtype=np.int16,
        ),
        split=np.array(["train", "val"] * 4),
        ratios=np.random.default_rng(7).normal(
            size=(8, len(FEATURES)), # (8, F), rows alternate between train and val
        ).astype(np.float32),
        mean=np.full(
            len(FEATURES),
            0.5,
            dtype=np.float32,
        ),
        std=np.full(
            len(FEATURES),
            0.25,
            dtype=np.float32,
        ),
    )


if TYPE_CHECKING:
    # Check the public path from a validation snapshot to ranks and metrics.
    data = make_data()
    config = EvalConfig()
    batches = assert_type(
        retrieval_sets(
            data,
            "val",
            config,
            snapshot=snapshot(data, History(), config.gallery_seed),
        ),
        "List[RetrievalSet]",
    )

    batch = batches[0]
    scores = assert_type(
        masked_cosine(batch.query, batch.gallery.values),
        "NDArray[np.float64]",
    )
    ranking = assert_type(batch.rank_scores(scores), Ranking)
    _ = assert_type(ranking.rank, "NDArray[np.intp]")
    _ = assert_type(ranking.mrr, float)


class RetrievalTest(TestCase):
    def test_mask_both_norms_and_handle_zero_vectors(self):
        # The third ratio is hidden. Its large values must not affect either
        # norm, and the second query has no direction in the visible subspace.
        query = QueryData(
            values=np.array([[3, 4, 900], [0, 0, 8]], dtype=np.float32),
            visible=np.array([[True, True, False]] * 2),
        )
        gallery = np.array(
            [[3, 4, -900], [-1, 0, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        # (2, 3): two queries against three candidates, not three features.
        np.testing.assert_allclose(
            masked_cosine(query, gallery),
            [[1, -0.6, 0], [0, 0, 0]],
        )

    def test_each_company_sees_every_mask_and_matches_by_code(self):
        data = make_data()
        config = EvalConfig(budgets=(3, 4, 5))
        view = snapshot(data, History(), config.gallery_seed)
        batches = retrieval_sets(data, "val", config, snapshot=view)

        # Every firm contributes C(10, budget) distinct visible sets. The query
        # matrix flattens (firms, masks, ratios) to (2 * count, 10).
        for budget, count, batch in zip(
            config.budgets,
            (120, 210, 252),
            batches,
            strict=True,
        ):
            self.assertEqual(len(set(batch.clues)), count)
            self.assertEqual(batch.query.values.shape, (2 * count, 10))
            np.testing.assert_array_equal(batch.query.visible.sum(axis=1), budget)
            np.testing.assert_array_equal(batch.query.values[~batch.query.visible], 0)

            # The target is the shuffled column of the issuing firm, not its row.
            self.assertEqual(batch.query_codes, ["001", "002"])
            self.assertEqual(batch.gallery_codes, ["002", "001"])
            np.testing.assert_array_equal(batch.target, [1, 0])

            # Both sides must use the training mean and standard deviation.
            np.testing.assert_array_equal(
                batch.gallery.values,
                (data.ratios[[3, 1]] - data.mean) / data.std,
            )
            np.testing.assert_array_equal(
                batch.query.values[0, :budget],
                (data.ratios[7, :budget] - data.mean[:budget]) / data.std[:budget],
            )

            # Equal scores keep the shuffled gallery order, even for a zero query.
            scores = np.zeros((2 * count, 2), dtype=np.float32)
            result = batch.rank_scores(scores)
            self.assertEqual(result.recall(1), 0.5)
            self.assertEqual(result.mrr, 0.75)

            # Only the first firm's masks need a higher score in column 1.
            scores[:count, 1] = 1
            self.assertEqual(batch.rank_scores(scores).mrr, 1.0)

            # Reject incomplete score blocks and undefined similarities.
            with self.assertRaises(ValueError):
                _ = batch.rank_scores(scores[:-1])
            scores[0, 0] = np.nan
            with self.assertRaises(ValueError):
                _ = batch.rank_scores(scores)

    def test_reject_missing_identity_and_duplicate_gallery(self):
        data = make_data()
        config = EvalConfig()
        view = snapshot(data, History(), config.gallery_seed)

        for code in ("003", view.codes[1]):
            view.codes[0] = code
            with self.assertRaises(ValueError):
                _ = retrieval_sets(data, "val", config, snapshot=view)

    def test_reject_wrong_query_year_or_split(self):
        data = make_data()
        config = EvalConfig()
        view = snapshot(data, History(), config.gallery_seed)

        # Try a historical row, a training row and both out-of-range boundaries.
        for index in (1, 0, -1, len(data.year)):
            view.queries[0] = index
            with self.assertRaises(ValueError):
                _ = retrieval_sets(data, "val", config, snapshot=view)

    def test_metrics_at_top_five_boundary(self):
        result = Ranking(
            rank=np.array([[1, 5, 6]], dtype=np.intp),
            top1=np.array([[0, 1, 2]], dtype=np.intp),
        )
        self.assertAlmostEqual(result.recall(1), 1 / 3)
        self.assertAlmostEqual(result.recall(5), 2 / 3)
        self.assertAlmostEqual(result.mrr, (1 + 1 / 5 + 1 / 6) / 3)

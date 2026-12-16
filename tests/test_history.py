from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import csv
import numpy as np

from main import parse_options
from src.configs import InvestigationConfig
from src.dataset import FingerprintData
from src.detective_env import training_cases
from src.history import (
    History,
    snapshot,
)
from src.investigate import investigate
from src.load import FEATURES


def panel():
    # A, B, C have one, two and three past reports. D has only a query.
    # Mix fiscal years within each firm so selection cannot rely on row order.
    years = [
        2021, 2019, 2019, 2020, 2020, # Training: X, X, Y, X, Y
        2024, 2023,                   # A
        2021, 2024, 2023,             # B
        2024, 2017, 2020, 2023,       # C
        2024,                         # D
    ]
    values = [10, 2, 6, 4, 8, 100, 7, 0, 101, 12, 102, 2, 4, 9, 103]

    # Broadcast (15, 1) across F ratios. Every column then gives the same
    # hand-checkable history, including the real zero in B's 2021 report.
    return FingerprintData(
        stock_code=np.array(list("XXYXYAABBBCCCCD")),
        split=np.array(["train"] * 5 + ["val"] * 10),
        year=np.array(years, dtype=np.int16),
        ratios=(
            np.asarray(values, dtype=np.float32)[:, None]
            * np.ones(len(FEATURES), dtype=np.float32)
        ), # (15, F), one row per firm-year
        mean=np.zeros(len(FEATURES), dtype=np.float32),
        std=np.ones(len(FEATURES), dtype=np.float32),
    )


class HistoryTest(TestCase):
    def test_counts_gaps_and_weights(self):
        data = panel()
        full = snapshot(data, History(limit=0), 42)

        # D has no earlier report. Locate the remaining firms after shuffling.
        self.assertEqual(set(full.codes), {"A", "B", "C"})
        a, b, c = (full.codes.index(code) for code in "ABC")

        self.assertEqual(full.years[a], (2023,))
        self.assertEqual(full.values.item(a, 0), 7)
        self.assertEqual(full.years[b], (2021, 2023))
        self.assertEqual(full.values.item(b, 0), 6)
        self.assertEqual(full.values.item(c, 0), 5)

        # For C, 2020 and 2023 have ages 4 and 1. Their normalized weights
        # are 1/5 and 4/5, so (4 + 4 * 9) / 5 = 8. The 2017 report drops out.
        recent = snapshot(
            data,
            History(limit=2, pool="recency"),
            42,
        )
        self.assertEqual(recent.codes, full.codes)
        self.assertEqual(recent.available[c], 3)
        self.assertEqual(recent.years[c], (2020, 2023))
        self.assertEqual(recent.values.item(c, 0), 8)
        self.assertEqual(recent.values.item(b, 0), 9)
        self.assertEqual(recent.values.item(a, 0), 7)

    def test_rolling_prefix_never_contains_query_or_future(self):
        data = panel()
        cases = training_cases(data, 42, history=History(limit=0))
        self.assertEqual(len(cases), 3)

        # Map each query value to its own firm's mean before that fiscal year.
        expected = {4.0: 2, 8.0: 6, 10.0: 3}
        for case in cases:
            self.assertEqual(
                case.gallery.item(case.target, 0),
                expected[case.query.item(0)],
            )

        # Neither the last training query nor any validation report belongs
        # to a training gallery. The validation gap must not affect it either.
        data.ratios[0, :] = 9000
        data.ratios[data.indices("val"), :] = -9000
        changed = training_cases(
            data,
            42,
            history=History(limit=0, gap=3),
        )

        for left, right in zip(cases, changed, strict=True):
            self.assertTrue(np.array_equal(left.gallery, right.gallery))

    def test_common_cohort_and_actual_cutoff(self):
        data = panel()

        # Both views require history by 2022. Only the second may use 2023.
        older = snapshot(data, History(gap=2, limit=1), 42)
        now = snapshot(data, History(cohort_by=2022, limit=1), 42)

        self.assertEqual(set(older.codes), {"B", "C"})
        self.assertEqual(now.codes, older.codes)
        self.assertEqual(older.years[older.codes.index("C")], (2020,))
        self.assertEqual(now.years[now.codes.index("C")], (2023,))

        # Alter all reports beyond the old cutoff, including the query itself.
        data.ratios[data.indices("val", 2023), :] = -1000
        data.ratios[data.indices("val", 2024), :] = 1000
        again = snapshot(data, History(gap=2, limit=1), 42)
        self.assertTrue(np.array_equal(older.values, again.values))

        # Reject impossible cutoffs and cohorts too small for ranking.
        with self.assertRaises(ValueError):
            _ = History(gap=0)
        with self.assertRaises(ValueError):
            _ = History(gap=9)
        with self.assertRaises(ValueError):
            _ = History(gap=3, cohort_by=2022)
        with self.assertRaises(ValueError):
            _ = snapshot(data, History(gap=7), 42)

    def test_default_run_uses_latest_report_and_five_clues(self):
        args = parse_options([])
        self.assertEqual(
            (args.history, args.pool, args.gap, args.cohort_by),
            (1, "mean", 1, None),
        )
        self.assertEqual(parse_options(["--history", "0"]).history, 0)

        config = InvestigationConfig()
        self.assertEqual((config.initial_clues, config.steps), (3, 2))

        # C has three historical values (2, 4, 9). The default keeps only 9.
        view = snapshot(panel(), History(), 42)
        self.assertEqual(view.years, [(2023,)] * 3)
        self.assertEqual(view.values.item(view.codes.index("C"), 0), 9)

    def test_fixed_output_directories(self):
        root = Path("results/paper")
        self.assertEqual(parse_options([]).output_dir, root / "mean-1")

        # The main experiment and the fixed cohort both use a one-year gap.
        # Keep their different populations in separate output directories.
        for gap in range(1, 9):
            args = parse_options(["--cohort-by", "2016", "--gap", str(gap)])
            self.assertEqual(args.output_dir, root / f"gap-{gap}")

        for pool in ("mean", "recency"):
            for limit in (0, 1, 2, 3, 5):
                args = parse_options(["--history", str(limit), "--pool", pool])
                self.assertEqual(args.output_dir, root / f"{pool}-{limit}")

        # A custom cutoff or explicit path must not replace the main results.
        self.assertEqual(
            parse_options(["--gap", "2"]).output_dir,
            root / "mean-1-gap-2",
        )
        self.assertEqual(
            parse_options(["--results-dir", "custom"]).output_dir,
            Path("custom"),
        )

    def test_audit_and_terminal_predictions_match_one_gallery(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            investigate(
                panel(),
                InvestigationConfig(initial_clues=8),
                gallery_seed=42,
                output_dir=out,
                history=History(limit=2),
            )

            # The limit is a cap, not a requirement to have two reports.
            with (out / "val_history.csv").open(encoding="utf-8") as file:
                rows = {r["stock_code"]: r for r in csv.DictReader(file)}
            self.assertEqual(rows["C"]["years"], "2020|2023")
            self.assertEqual(rows["A"]["used"], "1")

            # At ten visible ratios every selection order yields the same ranking.
            with (out / "val_metrics.csv").open(encoding="utf-8") as file:
                finals = [r for r in csv.DictReader(file) if r["budget"] == "10"]
            self.assertEqual({r["companies"] for r in finals}, {"3"})
            self.assertEqual(len({r["recall_1"] for r in finals}), 1)

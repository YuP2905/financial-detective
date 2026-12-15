from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Optional,
        Tuple,
        assert_type,
    )
    from numpy.typing import NDArray
    from src.dataset import (
        QueryData,
        Split,
        prepare_data,
    )
    from src.load import get_report_paths

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from src.dataset import (
    EXAMPLE_CODES,
    FingerprintData,
    select_years,
    split_companies,
)
from src.load import (
    FEATURES,
    AnnualReport,
    read_annual_reports,
)


if TYPE_CHECKING:
    # Check the types seen by callers. No report files are read during tests.
    paths = assert_type(get_report_paths(Path()), Dict[str, List[Path]])
    reports = read_annual_reports(paths["000020"])
    report = assert_type(reports[2022], AnnualReport)
    _ = assert_type(report.ratios(), List[Optional[float]])
    _ = assert_type(split_companies(list(paths), seed=42), Dict[str, Split])

    data = assert_type(
        prepare_data(
            Path(),
            Path(),
            seed=42,
        ),
        FingerprintData,
    )
    indices = assert_type(
        data.indices("test", 2025),
        np.ndarray[Tuple[int], np.dtype[np.intp]],
    )
    query = assert_type(
        data.observe(
            indices,
            budget=3,
            seed=42,
        ),
        QueryData,
    )
    _ = assert_type(query.values, NDArray[np.float32])
    _ = assert_type(query.visible, NDArray[np.bool_])


def make_report(
    year: int,
):
    # A valid report can contain both an operating loss and an accumulated deficit.
    return AnnualReport(
        year=year,
        receipt=f"{year + 1}0315000001_11011",
        amounts={
            **dict.fromkeys(FEATURES, 1),
            "Assets": 100,
            "CurrentAssets": 20,
            "RetainedEarnings": -5,
            "OperatingIncomeLoss": -3,
        },
    )


class AnnualReportTest(TestCase):
    def test_merge_by_year_and_keep_real_zero(self):
        # In 2025, Revenue moved to 손익계산서. The old column is still present.
        header = (
            "item,element_id,currency,2022,2025\n"
            "rcept_no_reprt_code,,,20230315000001_11011,20260315000001_11011\n"
        )

        with TemporaryDirectory() as folder:
            balance = Path(folder) / "a_재무상태표(별도).csv"
            income = Path(folder) / "a_포괄손익계산서(별도).csv"
            other = Path(folder) / "a_손익계산서(별도).csv"

            # Zero is a reported amount. A dash and a firm-specific identifier
            # must both leave the corresponding standard ratio missing.
            _ = balance.write_text(
                header
                + "A,ifrs-full_Assets,KRW,100,200\n"
                + "B,ifrs_Inventories,KRW,0,-\n"
                + "C,entity123_CashAndCashEquivalents,KRW,5,7\n",
                encoding="utf-8-sig",
            )

            # The blank 2025 cell must not erase revenue from the other statement.
            _ = income.write_text(
                header + "R,ifrs_Revenue,KRW,50,\n",
                encoding="utf-8",
            )
            _ = other.write_text(
                "item,element_id,currency,2025\n"
                + "rcept_no_reprt_code,,,20260315000001_11011\n"
                + "R,ifrs-full_Revenue,KRW,170\n",
                encoding="utf-8",
            )

            reports = read_annual_reports([income, other, balance])

        # Cash (company-specific item), Inventories (0 vs. -), PPE, Revenue.
        self.assertEqual(
            reports[2022].ratios()[:4],
            [None, 0, None, 0.5],
        )
        self.assertEqual(
            reports[2025].ratios()[:4],
            [None, None, None, 0.85],
        )

    def test_keep_losses_but_reject_invalid_balances(self):
        report = make_report(2022)
        self.assertEqual(report.exclusion_reason(), "")
        report.amounts["Inventories"] = -1
        self.assertEqual(report.exclusion_reason(), "negative_balance")
        report.amounts["Assets"] = 0
        self.assertEqual(report.ratios(), [None] * len(FEATURES))

    def test_late_gallery_disclosure_excludes_both_sides(self):
        reports = {year: make_report(year) for year in (2022, 2024, 2025)}
        self.assertEqual(
            select_years(reports, "val"),
            {2022: "", 2024: ""},
        )

        # A 2026 correction cannot be used to build the 2022 gallery.
        reports[2022].receipt = "20260315000001_11011"
        self.assertEqual(
            select_years(reports, "test"),
            {
                2022: "outside_disclosure_window",
                2025: "no_valid_partner",
            },
        )


class FingerprintTest(TestCase):
    def test_split_is_independent_of_manifest_order(self):
        codes = [f"{i:06d}" for i in range(500)] + list(EXAMPLE_CODES)
        codes = sorted(set(codes))
        split = split_companies(codes, seed=42)
        self.assertEqual(split, split_companies(codes[::-1], seed=42))
        self.assertTrue(all(split[code] == "train" for code in EXAMPLE_CODES))

    def test_mask_budget_is_nested_and_hides_values(self):
        # Each visible value should be (1 - 0.5) / 0.25 = 2, each hidden value 0.
        data = FingerprintData(
            stock_code=np.array(["0072Z0", "000020"]),
            year=np.array([2022, 2022], dtype=np.int16),
            split=np.array(["train", "train"]),
            ratios=np.ones((2, len(FEATURES)), dtype=np.float32),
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
        indices = data.indices("train", 2022)
        small = data.observe(
            indices,
            budget=3,
            seed=42,
        )
        large = data.observe(
            indices,
            budget=5,
            seed=42,
        )

        # Increasing the budget must not hide any of the first 3 clues.
        np.testing.assert_array_equal(small.visible.sum(axis=1), 3)
        np.testing.assert_array_equal(large.visible.sum(axis=1), 5)
        self.assertFalse(np.any(small.visible & ~large.visible))
        np.testing.assert_array_equal(small.values[~small.visible], 0)
        np.testing.assert_array_equal(small.values[small.visible], 2)
        with self.assertRaises(ValueError):
            _ = data.observe(
                indices,
                budget=0,
                seed=42,
            )

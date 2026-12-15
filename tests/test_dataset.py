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
    from src.dataset import (
        FingerprintData,
        Split,
    )
    from src.load import get_report_paths

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import csv
import numpy as np

from src.dataset import (
    EXAMPLE_CODES,
    prepare_history,
    select_years,
    split_companies,
)
from src.load import (
    FEATURES,
    AnnualReport,
    read_annual_reports,
)


if TYPE_CHECKING:
    # Verify the manifest and report types without opening the course dataset.
    paths = assert_type(
        get_report_paths(Path()),
        "Dict[str, List[Path]]",
    )
    reports = read_annual_reports(paths["000020"])
    report = assert_type(reports[2022], AnnualReport)
    _ = assert_type(report.ratios(), "List[Optional[float]]")

    # Company codes remain strings. Array indexing uses integer row positions.
    _ = assert_type(
        split_companies(list(paths), seed=42),
        "Dict[str, Split]",
    )
    data = assert_type(
        prepare_history(
            Path(),
            Path(),
            seed=42,
        ),
        "FingerprintData",
    )
    _ = assert_type(
        data.indices("val", 2024),
        "np.ndarray[Tuple[int], np.dtype[np.intp]]",
    )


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

        # Every ratio shares the same denominator.
        report.amounts["Assets"] = 0
        self.assertEqual(report.ratios(), [None] * len(FEATURES))

    def test_late_disclosures_and_split_cutoffs(self):
        reports = {
            year: make_report(year)
            for year in (2015, 2020, 2022, 2023, 2024, 2025)
        }

        # The late filing leaves 2020 without a second usable training year.
        reports[2022].receipt = "20250315000001_11011"
        train = select_years(reports, "train")
        self.assertEqual(list(train), list(range(2016, 2023)))
        self.assertEqual(train[2022], "outside_disclosure_window")
        self.assertEqual(train[2020], "no_valid_partner")

        val = select_years(reports, "val")
        self.assertEqual(list(val), list(range(2016, 2025)))
        self.assertEqual(val[2021], "no_annual_report")
        self.assertEqual(val[2022], "outside_disclosure_window")
        self.assertEqual(
            [year for year, reason in val.items() if not reason],
            [2020, 2023, 2024],
        )


class FingerprintTest(TestCase):
    def test_split_is_independent_of_manifest_order(self):
        # Include the inspected firms in the 500, not in addition to them.
        codes = [
            f"{i:06d}"
            for i in range(10000, 10500 - len(EXAMPLE_CODES))
        ] + list(EXAMPLE_CODES)
        split = split_companies(codes, seed=42)

        self.assertEqual(split, split_companies(codes[::-1], seed=42))
        self.assertTrue(all(split[code] == "train" for code in EXAMPLE_CODES))
        self.assertEqual(
            [list(split.values()).count(s) for s in ("train", "val", "test")],
            [300, 75, 125],
        )

    def test_prepare_history_skips_held_out_firms_and_uses_training_statistics(self):
        paths = {code: [Path(code)] for code in "ABCDEFGH"}
        splits = split_companies(list(paths), seed=42)
        seen: "List[str]" = []

        def read(files: "List[Path]"):
            # Fail at the point of access, even if the report is filtered out later.
            code = files[0].name
            seen.append(code)
            self.assertNotEqual(splits[code], "test")

            # Training revenue ratios are 1/100 and 1/200. A validation outlier
            # would change both the mean and standard deviation if it leaked in.
            reports = {year: make_report(year) for year in range(2021, 2025)}
            reports[2022].amounts["Assets"] = 200
            if splits[code] == "val":
                reports[2024].amounts["Revenue"] = 99999
            return reports

        with (
            TemporaryDirectory() as folder,
            patch("src.dataset.get_report_paths", return_value=paths),
            patch("src.dataset.read_annual_reports", side_effect=read),
        ):
            root = Path(folder)
            data = prepare_history(root, root, seed=42)
            with (root / "history_ratios.csv").open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(seen, [code for code in paths if splits[code] != "test"])
        self.assertEqual({row["stock_code"] for row in rows}, set(seen))
        self.assertEqual(len(data.indices("train")), 10)
        self.assertEqual(len(data.indices("val")), 4)

        # Column 3 is Revenue. Statistics have shape (F,), one value per ratio.
        self.assertEqual(data.mean.item(3), np.float32(0.0075))
        self.assertEqual(data.std.item(3), np.float32(0.0025))

    def test_constant_training_feature_is_rejected(self):
        paths = {code: [Path(code)] for code in "ABCDEFGH"}
        reports = {year: make_report(year) for year in range(2021, 2025)}

        # Identical reports give zero variance, so z-scores are undefined.
        with (
            TemporaryDirectory() as folder,
            patch("src.dataset.get_report_paths", return_value=paths),
            patch("src.dataset.read_annual_reports", return_value=reports),
        ):
            with self.assertRaises(ValueError):
                _ = prepare_history(Path(folder), Path(folder), seed=42)

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Optional,
        Set,
    )

from dataclasses import (
    dataclass,
    field,
)
from datetime import date
from pathlib import Path
import csv

# Each ratio uses total assets as its denominator. Keep this order for the CSV,
# the feature axis of every fingerprint, and the corresponding visibility mask.
FEATURES = (
    "CashAndCashEquivalents",    # 0
    "Inventories",               # 1
    "PropertyPlantAndEquipment",  # 2
    "Revenue",                   # 3
    "CurrentAssets",             # 4
    "Liabilities",               # 5
    "CurrentLiabilities",        # 6
    "OperatingIncomeLoss",       # 7
    "ProfitLoss",                # 8
    "RetainedEarnings",          # 9
)

# Assets is the denominator. Equity is only used to check the balance sheet.
INCOME_ITEMS = {"Revenue", "OperatingIncomeLoss", "ProfitLoss"}
BALANCE_ITEMS = (set(FEATURES) - INCOME_ITEMS) | {"Assets", "Equity"}

# e.g. ifrs_Inventories and ifrs-full_Inventories refer to the same item.
# Matching by suffix alone would also accept company-specific items.
ELEMENT_IDS = {
    prefix + name: name
    for name in BALANCE_ITEMS | {"Revenue", "ProfitLoss"}
    for prefix in ("ifrs-full_", "ifrs_")
}
ELEMENT_IDS["dart_OperatingIncomeLoss"] = "OperatingIncomeLoss"


@dataclass(
    kw_only=True,
    repr=True,
    slots=True,
)
class AnnualReport:
    year: int
    receipt: str  # e.g. 20230315000001_11011
    amounts: "Dict[str, int]" = field(default_factory=lambda: {})  # KRW, missing items omitted
    conflicts: "Set[str]" = field(default_factory=lambda: set())

    @property
    def disclosed(self):
        # The first 8 digits are the filing date, not the fiscal year end.
        return date.fromisoformat(self.receipt[:8])

    def ratios(self):
        # Without a reliable denominator, none of the ten ratios is defined.
        ratios: "List[Optional[float]]" = [None] * len(FEATURES)
        assets = self.amounts.get("Assets", 0)
        if assets <= 0 or "Assets" in self.conflicts:
            return ratios

        # Leave missing or conflicting items blank in the CSV. 0 is valid.
        for i, name in enumerate(FEATURES):
            if name in self.amounts and name not in self.conflicts:
                ratios[i] = self.amounts[name] / assets
        return ratios

    def exclusion_reason(self):
        # Return only the first failed check for each company-year in the audit.
        # Some columns in the 결산 files have a quarterly report code (11014).
        if not self.receipt.endswith("_11011"):
            return "non_annual_receipt"
        if self.conflicts:
            return "conflict:" + ",".join(sorted(self.conflicts))

        # A missing input is not a clue the policy can choose to reveal.
        values = self.amounts
        if values.get("Assets", 0) <= 0:
            return "invalid_assets"

        missing = [name for name in FEATURES if name not in values]
        if missing:
            return "missing:" + ",".join(missing)

        # Equity and retained earnings can be negative, e.g. accumulated losses.
        non_negative_items = BALANCE_ITEMS - {"Equity", "RetainedEarnings"}
        if any(values[name] < 0 for name in non_negative_items):
            return "negative_balance"

        # Cash and inventories are already included in current assets.
        if (
            values["CashAndCashEquivalents"] + values["Inventories"] > values["CurrentAssets"]
            or values["CurrentAssets"] + values["PropertyPlantAndEquipment"] > values["Assets"]
            or values["CurrentLiabilities"] > values["Liabilities"]
        ):
            return "inconsistent_subtotal"

        # Assets = Liabilities + Equity, even when liabilities exceed assets.
        if "Equity" in values:
            difference = values["Assets"] - values["Liabilities"] - values["Equity"]
            if abs(difference) > 1:  # Allow one won of rounding.
                return "unbalanced_statement"
        return ""


def get_report_paths(
    data_dir: Path,
):
    paths: "Dict[str, List[Path]]" = {}
    manifest = data_dir / "financial_csv_columns.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            # Register each stock code before filtering files. Firms with no eligible
            # reports still count toward the original company split.
            code = row["종목코드"]
            if code not in paths:
                paths[code] = []

            # Compare only separate (별도) annual statements (결산). Keep both
            # income statement formats, since a firm can switch between years.
            path = Path(row["샘플 내 파일 경로"])
            if path.parent.name != "separate" or "_결산_" not in path.name:
                continue
            if not path.name.endswith(".csv") or not any(
                f"_{table}(별도)_" in path.name
                for table in ("재무상태표", "손익계산서", "포괄손익계산서")
            ):
                continue

            # Verify the directory and filename against the same stock code.
            expected = Path(
                "companies",
                code,
                "csv",
                "financial_report",
                code,
                "separate",
            )
            if (
                not code.isalnum()
                or path.parent != expected
                or not path.name.startswith(code + "_")
            ):
                raise ValueError(
                    f"Unexpected report path for {code}: {path}"
                )
            paths[code].append(data_dir / path)

    return paths


def read_annual_reports(
    paths: "List[Path]",
):
    # One company, one report per year. For 004440, Revenue is in
    # 포괄손익계산서 in 2022 and 손익계산서 in 2025. Both files are needed.
    reports: "Dict[int, AnnualReport]" = {}
    for path in paths:
        items = BALANCE_ITEMS if "_재무상태표(" in path.name else INCOME_ITEMS
        with path.open(encoding="utf-8-sig", newline="") as file:
            # The second row identifies filings, not financial amounts. Each fiscal
            # year column after the three metadata fields needs its own receipt.
            reader = csv.reader(file)
            header = next(reader)
            receipts = next(reader)
            if (
                header[:3] != ["item", "element_id", "currency"]
                or receipts[0] != "rcept_no_reprt_code"
                or len(header) != len(receipts)
            ):
                raise ValueError(
                    f"Invalid annual report header: {path}"
                )

            # Match each column to its fiscal year before processing amounts.
            # e.g. 000040 has 2016, 2018, 2019, 2021, ...
            columns: "List[AnnualReport]" = []
            for year_text, receipt in zip(
                header[3:],
                receipts[3:],
                strict=True,
            ):
                year = int(year_text)
                if year not in reports:
                    reports[year] = AnnualReport(
                        year=year,
                        receipt=receipt,
                    )

                # Reuse the same report across tables. A different receipt means
                # these columns cannot safely be treated as one filing.
                report = reports[year]
                if report.receipt != receipt:
                    report.conflicts.add("receipt")
                columns.append(report)

            # item is the Korean display name. Use element_id across companies.
            for _, element_id, currency, *amounts in reader:
                name = ELEMENT_IDS.get(element_id)
                if name is None or name not in items:
                    continue

                # Align by this file's year columns, not the order in other tables.
                for report, raw in zip(
                    columns,
                    amounts,
                    strict=True,
                ):
                    # A blank or dash is missing. A reported zero is an amount.
                    if raw.strip() in ("", "-"):
                        continue
                    if currency != "KRW":
                        report.conflicts.add(f"currency:{name}")
                        continue

                    # ProfitLoss can appear in both income statements. Do not
                    # sum it twice or overwrite a different amount.
                    value = int(raw)
                    if name not in report.amounts:
                        report.amounts[name] = value
                    elif report.amounts[name] != value:
                        report.conflicts.add(name)

    return reports

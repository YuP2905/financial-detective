from __future__ import annotations
from pathlib import Path

from src.dataset import prepare_data
from src.logger import logger


DATA_DIR = Path("data/financial_csv_500_companies")
OUTPUT_DIR = Path("data/processed")
SEED = 42


def main():
    data = prepare_data(
        data_dir=DATA_DIR,
        output_dir=OUTPUT_DIR,
        seed=SEED,
    )
    logger.info(f"Financial fingerprints: {data.ratios.shape} | {OUTPUT_DIR}")

    # Count companies separately. A training company can have 2 to 7 reports.
    for split in ("train", "val", "test"):
        indices = data.indices(split)
        company_count = len(set(data.stock_code[indices]))
        logger.info(f"{split:5} | {company_count} companies | {len(indices)} reports")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Failed to prepare financial fingerprints.")
        raise SystemExit(1) from None

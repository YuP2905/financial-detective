from __future__ import annotations
import torch

from src.dataset import prepare_data
from src.evaluate import (
    evaluate,
    retrieval_sets,
)
from src.experiment import (
    create_run,
    parse_config,
    resolve_device,
)
from src.investigate import investigate
from src.logger import logger
from src.train import train


def main():
    # Reject an unavailable device before reading the financial reports.
    config = parse_config()
    investigation = config.investigation
    device = resolve_device(config.runtime.device if investigation.split is None else "cpu")
    torch.set_num_threads(config.runtime.cpu_threads)
    logger.info(f"Device: {config.runtime.device} -> {device}")

    # Changing the training seed alone must not reshuffle the companies.
    data = prepare_data(
        data_dir=config.data.data_dir,
        output_dir=config.data.output_dir,
        seed=config.data.split_seed,
    )
    logger.info(f"Financial fingerprints: {data.ratios.shape} | {config.data.output_dir}")

    # Count companies separately. A training company can have 2 to 7 reports.
    for split in ("train", "val", "test"):
        indices = data.indices(split)
        company_count = len(set(data.stock_code[indices]))
        logger.info(f"{split:5} | {company_count} companies | {len(indices)} reports")

    # The run snapshot uses the ratio audit written during data preparation.
    run_dir = create_run(config, device)

    # Hold the retriever fixed while comparing ways to spend the same clue budget.
    if investigation.split is not None:
        investigate(
            data,
            investigation,
            gallery_seed=config.evaluation.gallery_seed,
            output_dir=run_dir,
        )
        return

    # Build the validation masks once and reuse them at every checkpoint.
    validation = retrieval_sets(
        data,
        "val",
        config.evaluation,
    )

    model = train(
        data,
        validation,
        train_config=config.train,
        model_config=config.model,
        device=device,
        output_dir=run_dir,
    )

    # Compare the selected encoder and the cosine baseline on the same queries.
    evaluate(
        model,
        validation,
        output_dir=run_dir,
    )

    # Test queries are built only after model selection is complete.
    test = retrieval_sets(
        data,
        "test",
        config.evaluation,
    )
    evaluate(
        model,
        test,
        output_dir=run_dir,
    )

    if run_dir is not None:
        logger.info(
            f"Saved configuration, checkpoint, training history, metrics and rankings to {run_dir}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Financial fingerprint experiment failed.")
        raise SystemExit(1) from None

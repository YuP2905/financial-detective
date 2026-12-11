from __future__ import annotations
from typing import (
    Dict,
    List,
    Optional,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from pathlib import Path
    from torch import Tensor
    from torch.optim import Optimizer
    from src.configs import (
        ModelConfig,
        TrainConfig,
    )
    from src.dataset import FingerprintData
    from src.evaluate import RetrievalSet

from contextlib import nullcontext
from copy import deepcopy
from random import Random
from tqdm import tqdm
import csv
import numpy as np
import torch
import torch.nn.functional as F

from src.load import FEATURES
from src.logger import logger
from src.model import FingerprintEncoder


def training_companies(data: "FingerprintData"):
    # One pair per company per epoch, even when some companies have more reports.
    groups: Dict[str, List[int]] = {}
    for row in data.indices("train"):
        groups.setdefault(data.stock_code.item(int(row)), []).append(int(row))

    if len(groups) < 2 or any(len(rows) < 2 for rows in groups.values()):
        raise ValueError(
            "Contrastive training requires at least two companies with two reports each."
        )

    return list(groups.values())


def sample_pairs(
    data: "FingerprintData",
    groups: List[List[int]],
    rng: Random,
):
    # Store row indices, not the reports. Position i refers to the same company on both sides.
    gallery = np.empty(len(groups), dtype=np.intp) # (B,), earlier years
    query = np.empty_like(gallery)                 # (B,), later years

    for i, rows in enumerate(groups):
        a, b = rng.sample(rows, 2)
        gallery[i], query[i] = (a, b) if data.year.item(a) < data.year.item(b) else (b, a)

    return gallery, query


def train_step(
    logits: "Tensor",
    target: "Tensor",
    optimizer: "Optimizer",
):
    # Each query row has B candidate columns and one correct column.
    loss = F.cross_entropy(logits, target) # (B, B), (B,) -> scalar
    if not torch.isfinite(loss):
        raise ValueError(
            "Non-finite contrastive loss."
        )

    optimizer.zero_grad()
    torch.autograd.backward(loss)
    optimizer.step()

    return float(loss.item())


def train(
    data: "FingerprintData",
    validation: List["RetrievalSet"],
    train_config: "TrainConfig",
    model_config: "ModelConfig",
    device: torch.device,
    output_dir: Optional["Path"],
):
    # Keep the same budget order in the training cycle and the validation history.
    budgets = [batch.budget for batch in validation]
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or any(batch.split != "val" for batch in validation)
    ):
        raise ValueError(
            "Model selection requires one validation set per clue budget."
        )

    # Python samples the year pairs. The query mask uses a separate seed per epoch.
    seed = train_config.seed
    rng = Random(seed)

    # Initialize weights on CPU before transferring to the selected device.
    _ = torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = FingerprintEncoder(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )

    # Only training pairs are aligned. Validation and test galleries are shuffled.
    groups = training_companies(data)
    target = torch.arange(
        len(groups),
        device=device
    ) # (B,), target[i] = i

    epochs = train_config.epochs
    best_mrr = float("-inf")
    best_epoch = 0
    best_model = model
    logger.info(f"Training on {len(groups)} companies | {device} | seed={seed}")

    # One row per validation window, with one MRR column per clue budget.
    history = (output_dir / "training.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) if output_dir is not None else nullcontext()
    with history as file:
        writer = csv.writer(file) if file is not None else None
        if writer is not None:
            writer.writerow((
                "epoch",
                "mean_loss",
                *(f"mrr_{budget}" for budget in budgets),
                "val_mrr",
            ))

        loss_sum = 0.0
        last_eval = 0
        progress = tqdm(
            range(1, epochs + 1),
            desc="Training fingerprints",
            total=epochs,
            unit="epoch",
            dynamic_ncols=True,
            leave=False,
            disable=None,
        )

        for epoch in progress:
            _ = model.train()
            gallery_rows, query_rows = sample_pairs(
                data,
                groups,
                rng,
            )

            # All queries in a batch have the same budget, but may reveal different ratios.
            budget = budgets[(epoch - 1) % len(budgets)]
            gallery = data.observe(
                gallery_rows,
                budget=len(FEATURES),
                seed=seed,
            ) # (B, F), complete history
            query = data.observe(
                query_rows,
                budget=budget,
                seed=seed + epoch,
            ) # (B, F), only `budget` ratios visible per row

            # Query-to-gallery InfoNCE: each off-diagonal entry is another company.
            logits = model.similarity(query, gallery) / train_config.temperature # (B, B)
            loss_sum += train_step(
                logits,
                target,
                optimizer,
            )

            if epoch % train_config.eval_interval and epoch != epochs:
                continue

            # Average over budgets, not individual queries. Otherwise 5 clues (252 masks)
            # would contribute 252 times as much as 10 clues (one mask).
            _ = model.eval()
            scores = [
                batch.rank_scores(
                    model.score(
                        batch.query,
                        batch.gallery
                    )
                ).mrr
                for batch in validation
            ]
            mrr = sum(scores) / len(scores)

            # The final validation window can be shorter than eval_interval.
            mean_loss = loss_sum / (epoch - last_eval)
            last_eval = epoch
            if writer is not None:
                writer.writerow((
                    epoch,
                    mean_loss,
                    *scores,
                    mrr,
                ))

            # Copy the weights before the next update. A tie keeps the earlier epoch.
            if mrr > best_mrr:
                best_model = deepcopy(model)
                best_mrr = mrr
                best_epoch = epoch

            progress.set_postfix_str(
                f"loss={mean_loss:.4f}, val_mrr={mrr:.4f}",
                refresh=False,
            )
            loss_sum = 0.0

    logger.info(f"Selected epoch {best_epoch} | mean validation MRR {best_mrr:.4f}")
    if output_dir is None:
        return best_model

    # Inference needs the same feature order and training statistics as the encoder.
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "epoch": best_epoch,
            "seed": seed,
            "features": FEATURES,
            "mean": torch.as_tensor(data.mean),
            "std": torch.as_tensor(data.std),
        },
        output_dir / "encoder.pt",
    )

    return best_model

from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        List,
        Tuple,
        assert_type,
    )
    from numpy.typing import NDArray
    from torch import Tensor
    from src.evaluate import RetrievalSet

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import csv
import numpy as np
import torch

from src.baseline import masked_cosine
from src.configs import (
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from src.dataset import (
    FingerprintData,
    QueryData,
)
from src.evaluate import (
    Ranking,
    evaluate,
    retrieval_sets,
)
from src.experiment import (
    create_run,
    parse_config,
    resolve_device,
)
from src.load import FEATURES
from src.model import FingerprintEncoder
from src.train import (
    sample_pairs,
    train,
    train_step,
    training_companies,
)


def make_data():
    # Deliberately interleave splits, reverse years and mix the query order.
    return FingerprintData(
        stock_code=np.array(["A", "001", "B", "002", "A", "002", "B", "001"]),
        year=np.array(
            [2021, 2022, 2018, 2022, 2019, 2024, 2022, 2024],
            dtype=np.int16,
        ),
        split=np.array(["train", "val"] * 4),
        ratios=np.random.default_rng(7).normal(size=(8, len(FEATURES))).astype(np.float32),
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
    config = assert_type(parse_config([]), ExperimentConfig)
    device = assert_type(resolve_device("cpu"), torch.device)
    run_dir = assert_type(create_run(config, device), Path | None)
    data = make_data()
    groups = assert_type(training_companies(data), List[List[int]])
    gallery_rows, query_rows = sample_pairs(
        data,
        groups,
        Random(42),
    )
    _ = assert_type(
        gallery_rows,
        np.ndarray[Tuple[int], np.dtype[np.intp]],
    )
    _ = assert_type(
        query_rows,
        np.ndarray[Tuple[int], np.dtype[np.intp]],
    )
    batches = assert_type(
        retrieval_sets(
            data,
            "val",
            config.evaluation,
        ),
        List[RetrievalSet],
    )
    batch = batches[0]
    model = assert_type(
        train(
            data,
            batches,
            config.train,
            config.model,
            device,
            run_dir,
        ),
        FingerprintEncoder,
    )
    _ = assert_type(model.forward(batch.query), Tensor)
    _ = assert_type(model.similarity(batch.query, batch.gallery), Tensor)
    scores = assert_type(
        model.score(batch.query, batch.gallery),
        NDArray[np.float32],
    )
    _ = assert_type(
        masked_cosine(batch.query, batch.gallery.values),
        NDArray[np.float64],
    )
    ranking = assert_type(batch.rank_scores(scores), Ranking)
    _ = assert_type(ranking.rank, NDArray[np.intp])
    _ = assert_type(ranking.mrr, float)


class RetrievalTest(TestCase):
    def test_mask_both_norms_and_handle_zero_vectors(self):
        query = QueryData(
            values=np.array([[3, 4, 900], [0, 0, 8]], dtype=np.float32),
            visible=np.array([[True, True, False]] * 2),
        )
        gallery = np.array(
            [[3, 4, -900], [-1, 0, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            masked_cosine(query, gallery),
            [[1, -0.6, 0], [0, 0, 0]],
        )

    def test_each_company_sees_every_mask_and_matches_by_code(self):
        data = make_data()
        batches = retrieval_sets(
            data,
            "val",
            EvalConfig(gallery_seed=0),
        )
        for budget, count, batch in zip(
            (3, 5, 10),
            (120, 252, 1),
            batches,
            strict=True,
        ):
            self.assertEqual(len(set(batch.clues)), count)
            self.assertEqual(batch.query.values.shape, (2 * count, 10))
            np.testing.assert_array_equal(
                batch.query.visible.sum(axis=1),
                budget,
            )
            np.testing.assert_array_equal(
                batch.query.values[~batch.query.visible],
                0,
            )
            self.assertEqual(batch.query_codes, ["002", "001"])
            self.assertEqual(batch.gallery_codes, ["001", "002"])
            np.testing.assert_array_equal(batch.target, [1, 0])

            # Equal scores keep the shuffled gallery order, even for a zero query.
            scores = np.zeros((2 * count, 2), dtype=np.float32)
            result = batch.rank_scores(scores)
            self.assertEqual(result.recall(1), 0.5)
            self.assertEqual(result.mrr, 0.75)
            scores[:count, 1] = 1
            self.assertEqual(batch.rank_scores(scores).mrr, 1.0)
            scores[0, 0] = np.nan
            with self.assertRaises(ValueError):
                _ = batch.rank_scores(scores)

    def test_reject_missing_identity_and_duplicate_gallery(self):
        data = make_data()
        for code in ("003", "002"):
            data.stock_code[1] = code
            with self.assertRaises(ValueError):
                _ = retrieval_sets(
                    data,
                    "val",
                    EvalConfig(),
                )

    def test_metrics_at_top_five_boundary(self):
        result = Ranking(
            rank=np.array([[1, 5, 6]], dtype=np.intp),
            top1=np.array([[0, 1, 2]], dtype=np.intp),
        )
        self.assertAlmostEqual(result.recall(1), 1 / 3)
        self.assertAlmostEqual(result.recall(5), 2 / 3)
        self.assertAlmostEqual(result.mrr, (1 + 1 / 5 + 1 / 6) / 3)

    def test_train_only_distinct_companies_and_chronological_pairs(self):
        data = make_data()
        groups = training_companies(data)
        gallery, query = sample_pairs(
            data,
            groups,
            Random(42),
        )
        np.testing.assert_array_equal(gallery, [4, 2])
        np.testing.assert_array_equal(query, [0, 6])
        np.testing.assert_array_equal(
            data.stock_code[gallery],
            data.stock_code[query],
        )

    def test_encoder_masks_hidden_values_and_updates_weights(self):
        data = make_data()
        history, recent = sample_pairs(
            data,
            training_companies(data),
            Random(42),
        )
        query = data.observe(
            recent,
            budget=3,
            seed=42,
        )
        gallery = data.observe(
            history,
            budget=10,
            seed=42,
        )
        _ = torch.default_generator.manual_seed(42)
        model = FingerprintEncoder(ModelConfig())
        before = model.score(query, gallery)
        query.values[~query.visible] = 999
        np.testing.assert_array_equal(before, model.score(query, gallery))
        weight = model.fc1.weight.detach().clone()
        logits = model.similarity(query, gallery) / 0.1
        loss = train_step(
            logits,
            torch.arange(len(recent)),
            torch.optim.AdamW(model.parameters()),
        )
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(weight, model.fc1.weight))


class ExperimentTest(TestCase):
    def test_cli_overrides_keep_seeds_independent(self):
        self.assertEqual(parse_config([]), ExperimentConfig())
        config = parse_config([
            "--seed", "123", "--epochs", "5", "--lr", "0.002", "--temperature", "0.07",
            "--hidden-dim", "16", "--embedding-dim", "8", "--budgets", "4", "2",
            "--device", "cuda:1", "--no-save",
        ])
        self.assertEqual(config.data.split_seed, 42)
        self.assertEqual(config.evaluation.gallery_seed, 42)
        self.assertEqual(config.evaluation.budgets, (4, 2))
        self.assertEqual(config.train.seed, 123)
        self.assertEqual(config.train.epochs, 5)
        self.assertEqual(config.train.lr, 0.002)
        self.assertEqual(config.train.temperature, 0.07)
        self.assertEqual(config.model, ModelConfig(hidden_dim=16, embedding_dim=8))
        self.assertEqual(config.runtime.device, "cuda:1")
        self.assertFalse(config.runtime.save_results)

    def test_reject_invalid_hyperparameters(self):
        for budgets in ((), (0,), (11,), (2, 2)):
            with self.assertRaises(ValueError):
                _ = EvalConfig(budgets=budgets)
        for temperature in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _ = TrainConfig(temperature=temperature)
        with self.assertRaises(ValueError):
            _ = TrainConfig(eval_interval=0)
        with self.assertRaises(ValueError):
            _ = TrainConfig(epochs=0)
        with self.assertRaises(ValueError):
            _ = ModelConfig(embedding_dim=0)

    def test_only_auto_can_fall_back_to_cpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            for name in ("cuda", "cuda:0"):
                with self.assertRaises(RuntimeError):
                    _ = resolve_device(name)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.device_count", return_value=2),
        ):
            self.assertEqual(str(resolve_device("cpu")), "cpu")
            self.assertEqual(str(resolve_device("auto")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda:1")), "cuda:1")
            for name in ("cuda:2", "cuda:-1", "cpu:0", "invalid"):
                with self.assertRaises(ValueError):
                    _ = resolve_device(name)

    def test_separate_runs_and_partial_validation_window(self):
        data = make_data()
        device = resolve_device("cpu")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _ = (root / "annual_ratios.csv").write_text("fixture", encoding="utf-8")
            args = [
                "--output-dir", folder, "--results-dir", folder, "--device", "cpu",
                "--budgets", "2", "10", "--epochs", "3", "--eval-interval", "2",
            ]
            config = parse_config(args)
            validation = retrieval_sets(
                data,
                "val",
                config.evaluation,
            )
            directory = create_run(config, device)
            assert directory is not None
            self.assertNotEqual(directory, create_run(config, device))
            self.assertTrue((directory / "config.json").is_file())
            with patch("src.train.train_step", side_effect=[1.0, 3.0, 5.0]):
                model = train(
                    data,
                    validation,
                    config.train,
                    config.model,
                    device,
                    directory,
                )
            self.assertFalse(model.training)
            self.assertTrue((directory / "encoder.pt").is_file())
            with (directory / "training.csv").open(encoding="utf-8") as file:
                header, first, last = csv.reader(file)
            self.assertEqual(header, ["epoch", "mean_loss", "mrr_2", "mrr_10", "val_mrr"])
            self.assertEqual(first[:2], ["2", "2.0"])
            self.assertEqual(last[:2], ["3", "5.0"])

    def test_no_save_and_short_run(self):
        data = make_data()
        with TemporaryDirectory() as folder:
            config = parse_config([
                "--no-save", "--results-dir", folder, "--epochs", "1", "--budgets", "10",
            ])
            device = resolve_device("cpu")
            directory = create_run(config, device)
            self.assertIsNone(directory)
            validation = retrieval_sets(
                data,
                "val",
                config.evaluation,
            )
            model = train(
                data,
                validation,
                config.train,
                config.model,
                device,
                directory,
            )
            self.assertFalse(model.training)
            evaluate(
                model,
                validation,
                directory,
            )
            self.assertEqual(list(Path(folder).iterdir()), [])

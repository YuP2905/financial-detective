from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        assert_type,
    )
    from numpy.typing import NDArray

from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from gymnasium.utils.env_checker import check_env
import csv
import numpy as np

from src.configs import (
    EvalConfig,
    InvestigationConfig,
)
from src.dataset import FingerprintData
from src.detective_env import (
    SPREAD,
    ActionMask,
    Case,
    DetectiveEnv,
    Observation,
    training_cases,
)
from src.evaluate import retrieval_sets
from src.experiment import (
    create_run,
    parse_config,
    resolve_device,
)
from src.investigate import (
    disagreement,
    investigate,
    reference_ranks,
    rollout,
)
from src.load import FEATURES


def make_data():
    # A has three reports, B two. Both 2019 and 2020 can serve as training galleries.
    # Reverse the validation query order so that row number cannot be used as a label.
    return FingerprintData(
        stock_code=np.array(["A", "B", "A", "B", "A", "C", "D", "D", "C"]),
        year=np.array([2021, 2020, 2019, 2019, 2020, 2022, 2022, 2024, 2024], dtype=np.int16),
        split=np.array(["train"] * 5 + ["val"] * 4),
        ratios=np.random.default_rng(7).normal(size=(9, len(FEATURES))).astype(np.float32),
        mean=np.zeros(len(FEATURES), dtype=np.float32),
        std=np.ones(len(FEATURES), dtype=np.float32),
    )


def make_case():
    # The first three ratios tie. Only the fourth separates the two companies.
    query = np.zeros(len(FEATURES), dtype=np.float32)
    query[[0, 3]] = 1
    gallery = np.stack((query, query))
    gallery[0, 3] = -1

    return Case(
        query=query,
        gallery=gallery,
        target=1,
    )


if TYPE_CHECKING:
    pairs = assert_type(training_cases(make_data(), 42), List[Case])
    simulation = DetectiveEnv(pairs, InvestigationConfig())
    start, metadata = simulation.reset(seed=3407)
    _ = assert_type(start, NDArray[np.float32])
    available = assert_type(metadata["action_mask"], NDArray[np.int8])
    action = assert_type(simulation.action_space.sample(mask=available), np.int64)
    observation, reward, terminated, truncated, info = simulation.step(action)
    _ = assert_type(observation, NDArray[np.float32])
    _ = assert_type(reward, float)
    _ = assert_type(info["action_mask"], NDArray[np.int8])
    _ = assert_type(simulation.evidence(), Dict[str, float])


class DetectiveEnvTest(TestCase):
    def test_gymnasium_contract_and_masked_sampling(self):
        env = DetectiveEnv([make_case()], InvestigationConfig())
        check_env(env, skip_render_check=True)

        _ = env.action_space.seed(42)
        observation, info = env.reset(seed=3407)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(set(info), {"action_mask"})

        for remaining in (1, 0):
            mask = info["action_mask"]
            index = env.action_space.sample(mask=mask)
            self.assertEqual(mask.item(int(index)), 1)

            observation, _, terminated, truncated, info = env.step(index)
            self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(observation.item(-1), remaining)
            self.assertEqual(terminated, remaining == 0)
            self.assertFalse(truncated)

        env.close()

    def test_hidden_values_and_labels_cannot_change_the_observation(self):
        case = make_case()
        other = replace(case, query=case.query.copy(), target=0)
        other.query[4:] = 1234

        first = DetectiveEnv([case], InvestigationConfig())
        second = DetectiveEnv([other], InvestigationConfig())
        a, _ = first.reset(options={"initial": (0, 1, 2)})
        b, _ = second.reset(options={"initial": (0, 1, 2)})
        self.assertTrue(np.array_equal(a, b))
        self.assertNotEqual(first.rank, second.rank)

        # Even when the two rewards differ, the next observation must still agree.
        left, left_reward, _, _, _ = first.step(3)
        right, right_reward, _, _, _ = second.step(3)
        self.assertEqual(left_reward, 0.5)
        self.assertEqual(right_reward, -0.5)
        self.assertTrue(np.array_equal(left, right))

        # The difference only becomes public after acquiring ratio 4.
        self.assertNotEqual(
            first.step(4)[0].item(4),
            second.step(4)[0].item(4),
        )

    def test_action_mask_reward_and_budget(self):
        env = DetectiveEnv([make_case()], InvestigationConfig())
        start, info = env.reset(options={"initial": (0, 1, 2)})
        self.assertEqual(start.shape, (42,))
        self.assertEqual(start.dtype, np.float32)
        self.assertEqual(start.item(-1), 2)
        self.assertEqual(int(info["action_mask"].sum()), 7)
        self.assertEqual(disagreement(start, info["action_mask"]), 3)
        self.assertEqual(env.prediction, 0)
        before = env.rank

        # Editing a returned observation must not buy a clue or affect a later reset.
        start[:] = 100
        info["action_mask"][:] = 0
        first, reward, terminated, _, _ = env.step(3)
        self.assertFalse(terminated)
        self.assertEqual(first.item(-1), 1)
        self.assertEqual(first.item(0), 1)
        self.assertEqual(first.item(4), 0)
        self.assertEqual(env.rank, 1)

        _, last_reward, terminated, _, info = env.step(4)
        self.assertTrue(terminated)
        self.assertFalse(info["action_mask"].any())
        self.assertAlmostEqual(reward + last_reward, 1 / env.rank - 1 / before)
        with self.assertRaises(RuntimeError):
            _ = env.step(5)

        _ = env.reset(options={"initial": (0, 1, 2)})
        self.assertEqual(env.rank, before)

    def test_illegal_actions_do_not_advance_time(self):
        env = DetectiveEnv([make_case()], InvestigationConfig())
        with self.assertRaises(RuntimeError):
            _ = env.step(4)

        for initial in ((0, 1), (1, 1, 2), (-1, 0, 1), (0, 1, 10)):
            with self.assertRaises(ValueError):
                _ = env.reset(options={"initial": initial})

        start, _ = env.reset(options={"initial": (0, 1, 2)})
        for action in (-1, 10, True):
            with self.assertRaises(ValueError):
                _ = env.step(action)

        # Unmasked random samples may repeat. A submitted evaluation policy may not.
        again, reward, _, _, _ = env.step(1)
        self.assertTrue(np.array_equal(start, again))
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.step(3)[0].item(-1), 1)

        with self.assertRaises(ValueError):
            _ = list(
                rollout(
                    env,
                    (0, 1, 2),
                    lambda _obs, _mask: 1,
                )
            )

    def test_candidate_pool_is_variable_but_observation_width_is_fixed(self):
        case = make_case()
        gallery = np.tile(case.gallery, (4, 1)) # (2, F) -> (8, F)
        gallery[5:, 4] = 1234

        # The stable tie order keeps the last three rows outside the top five.
        env = DetectiveEnv([replace(case, gallery=gallery)], InvestigationConfig())
        start, _ = env.reset(options={"initial": (0, 1, 2)})
        self.assertEqual(start.shape, (42,))
        self.assertEqual(start.item(2 * len(FEATURES) + 4), 0)
        self.assertEqual(start[SPREAD].item(4), 0)

        gallery[0, 4] = np.nan
        with self.assertRaises(ValueError):
            _ = replace(case, gallery=gallery)

    def test_leave_one_out_explains_prediction_not_label(self):
        # The fourth clue flips the winner. Explain that prediction even when wrong.
        env = DetectiveEnv([replace(make_case(), target=0)], InvestigationConfig())
        _ = env.reset(options={"initial": (0, 1, 2)})
        _ = env.step(3)
        contributions = env.evidence()

        self.assertEqual(set(contributions), set(FEATURES[:4]))
        self.assertAlmostEqual(contributions[FEATURES[3]], 1.0)
        self.assertAlmostEqual(contributions[FEATURES[0]], -1.0)
        self.assertEqual(env.prediction, 1)
        self.assertEqual(env.rank, 2)

    def test_same_year_training_galleries_and_reproducible_sampling(self):
        data = make_data()
        # Encode year and identity for this test only, so we can audit every pairing.
        data.ratios[:, 0] = data.year
        data.ratios[:, 1] = np.arange(9) % 2
        cases = training_cases(data, 42)
        self.assertEqual(len(cases), 4)
        for case in cases:
            year = case.gallery.item(0, 0)
            self.assertTrue(np.equal(case.gallery[:, 0], year).all())
            self.assertLess(year, case.query.item(0))
            self.assertLessEqual(case.query.item(0), 2021)
            self.assertEqual(case.query.item(1), case.gallery.item(case.target, 1))

        env = DetectiveEnv(cases, InvestigationConfig())
        left, _ = env.reset(seed=3407)
        right, _ = env.reset(seed=3407)
        self.assertTrue(np.array_equal(left, right))


class InvestigationTest(TestCase):
    def test_oracle_is_restricted_to_reachable_masks(self):
        (batch,) = retrieval_sets(
            make_data(),
            "val",
            EvalConfig(budgets=(9,)),
        )
        starts = list(combinations(range(len(FEATURES)), 8))
        ranks, oracle = reference_ranks(batch, starts)

        # Each eight-clue start can reach exactly two of the ten nine-clue masks.
        masks = list(combinations(range(len(FEATURES)), 9))
        for j, start in enumerate(starts):
            indices = [k for k, mask in enumerate(masks) if set(start).issubset(mask)]
            for i in range(len(batch.target)):
                best = min(ranks.item(i, k) for k in indices)
                self.assertEqual(oracle.item(i, j), best)

    def test_policy_interface_and_separate_outputs(self):
        calls = 0

        def select(observation: Observation, mask: ActionMask):
            nonlocal calls
            calls += 1
            self.assertEqual(observation.item(-1), 1)
            return int(np.argmax(mask))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            _ = (root / "annual_ratios.csv").write_text("fixture", encoding="utf-8")
            config = parse_config([
                "--investigate", "--initial-clues", "9", "--steps", "1",
                "--output-dir", folder, "--results-dir", folder,
            ])
            self.assertEqual(config.investigation.split, "val")
            directory = create_run(config, resolve_device("cpu"))
            assert directory is not None
            self.assertEqual(directory.parent.name, "investigation")

            investigate(
                make_data(),
                config.investigation,
                gallery_seed=42,
                output_dir=directory,
                policy=select,
            )
            self.assertEqual(calls, 20)
            with (directory / "val_metrics.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            # With only one action left, all policies and the oracle must agree.
            self.assertEqual(len(rows), 10)
            self.assertEqual(len({r["mrr"] for r in rows if r["budget"] == "10"}), 1)
            self.assertTrue((directory / "val_evidence.csv").is_file())
            self.assertTrue((directory / "val_trajectories.csv").is_file())
            self.assertFalse((directory / "test_metrics.csv").exists())

    def test_invalid_budgets_and_candidate_counts(self):
        for initial, steps in ((0, 2), (1, 2), (3, 0), (9, 2)):
            with self.assertRaises(ValueError):
                _ = InvestigationConfig(initial_clues=initial, steps=steps)

        with self.assertRaises(ValueError):
            _ = InvestigationConfig(top_k=1)

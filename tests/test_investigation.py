from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Tuple,
        assert_type,
    )
    from numpy.typing import NDArray
    from src.acquisition import FittedPolicies
    from src.model import ActionValueNet

from dataclasses import replace
from itertools import (
    combinations,
    permutations,
)
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from gymnasium.utils.env_checker import check_env
import csv
import numpy as np
import torch

from src.acquisition import (
    action_values,
    fit_network,
    fit_policies,
    masked_loss,
    neural_values,
    training_table,
    value_policy,
)
from src.configs import (
    EvalConfig,
    InvestigationConfig,
)
from src.dataset import FingerprintData
from src.detective_env import (
    SPREAD,
    Case,
    DetectiveEnv,
    training_cases,
)
from src.evaluate import retrieval_sets
from src.history import (
    History,
    snapshot,
)
from src.investigate import (
    investigate,
    paired_interval,
    reference_ranks,
    rollout,
    temporal_drift,
)
from src.load import FEATURES


def make_data():
    # A has two queries, B one. Their first reports serve only as history.
    # Reverse the validation query order so that row number cannot be used as a label.
    return FingerprintData(
        stock_code=np.array(["A", "B", "A", "B", "A", "C", "D", "D", "C"]),
        year=np.array(
            [2021, 2020, 2019, 2019, 2020, 2023, 2023, 2024, 2024],
            dtype=np.int16,
        ),
        split=np.array(["train"] * 5 + ["val"] * 4),
        ratios=np.random.default_rng(7).normal(
            size=(9, len(FEATURES)), # (9, F), five training and four validation reports
        ).astype(np.float32),
        mean=np.zeros(len(FEATURES), dtype=np.float32),
        std=np.ones(len(FEATURES), dtype=np.float32),
    )


def make_case():
    # The first three ratios tie. Only the fourth separates the two companies.
    query = np.zeros(len(FEATURES), dtype=np.float32) # (F,)
    query[[0, 3]] = 1

    gallery = np.stack((query, query)) # (2, F), the second row is the true match
    gallery[0, 3] = -1

    return Case(
        query=query,
        gallery=gallery,
        target=1,
    )


if TYPE_CHECKING:
    # Follow an action from the reset mask through the environment step.
    pairs = assert_type(
        training_cases(make_data(), 42, history=History()),
        "List[Case]",
    )
    simulation = DetectiveEnv(pairs, InvestigationConfig())
    start, metadata = simulation.reset(seed=3407)
    _ = assert_type(start, "np.ndarray[Tuple[int], np.dtype[np.float32]]")
    available = assert_type(metadata["action_mask"], "NDArray[np.int8]")

    action = assert_type(simulation.action_space.sample(mask=available), np.int64)
    observation, reward, terminated, truncated, info = simulation.step(action)
    _ = assert_type(observation, "np.ndarray[Tuple[int], np.dtype[np.float32]]")
    _ = assert_type(reward, float)
    _ = assert_type(info["action_mask"], "NDArray[np.int8]")

    # The linear fit stores weights. The neural fit stores one network per stage.
    fitted = assert_type(
        fit_policies(pairs, InvestigationConfig()),
        "FittedPolicies",
    )
    _ = assert_type(fitted.fqi, "NDArray[np.float64]")
    _ = assert_type(fitted.neural_fqi, "List[ActionValueNet]")
    _ = assert_type(value_policy(fitted.neural_fqi)(start, available), int)


class DetectiveEnvTest(TestCase):
    def test_gymnasium_contract_and_masked_sampling(self):
        env = DetectiveEnv([make_case()], InvestigationConfig())
        check_env(env, skip_render_check=True)

        _ = env.action_space.seed(42)
        observation, info = env.reset(seed=3407)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(set(info), {"action_mask"})

        # Sampling from the current mask must consume exactly one clue per step.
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
        other = replace(
            case,
            query=case.query.copy(),
            target=0,
        )
        other.query[4:] = 1234

        first = DetectiveEnv([case], InvestigationConfig())
        second = DetectiveEnv([other], InvestigationConfig())
        a, _ = first.reset(options={"initial": (0, 1, 2)})
        b, _ = second.reset(options={"initial": (0, 1, 2)})
        self.assertTrue(np.array_equal(a, b))
        self.assertNotEqual(first.rank, second.rank)

        # One prediction is correct and the other wrong, but neither outcome
        # can be disclosed while the agent still has a decision to make.
        left, left_reward, _, _, _ = first.step(3)
        right, right_reward, _, _, _ = second.step(3)
        self.assertEqual((left_reward, right_reward), (0.0, 0.0))
        self.assertTrue(np.array_equal(left, right))

        # The difference only becomes public after acquiring ratio 4.
        self.assertNotEqual(
            first.step(4)[0].item(4),
            second.step(4)[0].item(4),
        )

    def test_action_mask_reward_and_budget(self):
        env = DetectiveEnv([make_case()], InvestigationConfig())
        start, info = env.reset(options={"initial": (0, 1, 2)})

        # Four blocks of ten ratios plus the score gap and remaining budget.
        # The only difference between candidates is the sign of ratio 3.
        self.assertEqual(start.shape, (42,))
        self.assertEqual(start.dtype, np.float32)
        self.assertEqual(start.item(-1), 2)
        self.assertEqual(int(info["action_mask"].sum()), 7)
        self.assertEqual(start[SPREAD].item(3), 1.0)
        self.assertEqual(env.prediction, 0)
        before = env.rank

        # Editing a returned observation must not reveal a clue or affect a later reset.
        start[:] = 100
        info["action_mask"][:] = 0

        first, reward, terminated, _, _ = env.step(3)
        self.assertFalse(terminated)
        self.assertEqual(first.item(-1), 1)
        self.assertEqual(first.item(0), 1)
        self.assertEqual(first.item(4), 0)
        self.assertEqual(env.rank, 1)

        # The second reveal ends the episode and closes every action.
        _, last_reward, terminated, _, info = env.step(4)
        self.assertTrue(terminated)
        self.assertFalse(info["action_mask"].any())
        self.assertEqual((reward, last_reward), (0.0, 1.0))

        with self.assertRaises(RuntimeError):
            _ = env.step(5)

        _ = env.reset(options={"initial": (0, 1, 2)})
        self.assertEqual(env.rank, before)

    def test_only_the_final_identity_counts(self):
        # Both paths start with the correct prediction. Only one retains it.
        case = replace(make_case(), target=0)
        env = DetectiveEnv([case], InvestigationConfig())

        for action, expected in ((3, 0.0), (5, 1.0)):
            _ = env.reset(options={"initial": (0, 1, 2)})
            self.assertEqual(env.rank, 1)

            _, reward, done, _, _ = env.step(4)
            self.assertFalse(done)
            self.assertEqual(reward, 0.0)

            _, reward, done, _, _ = env.step(action)
            self.assertTrue(done)
            self.assertEqual(reward, expected)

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

    def test_training_uses_one_query_per_report_and_reproducible_sampling(self):
        data = make_data()

        # Encode year and identity for this test only, so we can audit every pairing.
        data.ratios[:, 0] = data.year
        data.ratios[:, 1] = np.equal(data.stock_code, "A")
        cases = training_cases(data, 42, history=History())
        self.assertEqual(len(cases), 3)

        for case in cases:
            self.assertTrue((case.gallery[:, 0] < case.query.item(0)).all())
            self.assertLessEqual(case.query.item(0), 2021)
            self.assertEqual(case.query.item(1), case.gallery.item(case.target, 1))

        # Replaying the seed must reproduce both the sampled case and its clues.
        env = DetectiveEnv(cases, InvestigationConfig())
        left, _ = env.reset(seed=3407)
        right, _ = env.reset(seed=3407)
        self.assertTrue(np.array_equal(left, right))


class AcquisitionTest(TestCase):
    def test_training_labels_match_gymnasium(self):
        cases = training_cases(make_data(), 42, history=History())
        config = InvestigationConfig(initial_clues=7, steps=2)
        table = training_table(cases, config)

        # Replay every legal two-step path. Different reveal orders must agree
        # whenever they produce the same set of visible ratios.
        for i, case in enumerate(cases):
            env = DetectiveEnv([case], config)

            for start in combinations(range(10), config.initial_clues):
                hidden = [j for j in range(10) if j not in start]

                for actions in permutations(hidden, config.steps):
                    obs, _ = env.reset(options={"initial": start})
                    clues = start

                    for action in actions:
                        # Index (mask, training query, :) to recover one (D,) state.
                        row = table.index[clues]
                        np.testing.assert_allclose(
                            obs,
                            table.observations[row, i, :],
                            atol=1e-6,
                        )

                        # The new mask determines the label, but only a terminal
                        # transition exposes that label as a reward.
                        obs, reward, done, _, _ = env.step(action)
                        clues = tuple(sorted((*clues, action)))
                        correct = table.correct.item(table.index[clues], i)
                        self.assertEqual(correct, float(env.prediction == case.target))
                        self.assertEqual(reward, correct if done else 0.0)

    def test_no_validation_data_in_training(self):
        data = make_data()
        config = InvestigationConfig(initial_clues=7, steps=2)
        cases = training_cases(data, 42, history=History())
        original = fit_policies(cases, config)

        # Overwrite every validation ratio and refit with the same seeds.
        data.ratios[data.indices("val"), :] = 1234
        changed = training_cases(data, 42, history=History())
        refit = fit_policies(changed, config)

        self.assertTrue(np.array_equal(temporal_drift(cases), temporal_drift(changed)))
        self.assertTrue(np.array_equal(original.greedy, refit.greedy))
        self.assertTrue(np.array_equal(original.fqi, refit.fqi))

        # Compare the action scores at each stage on the same observation.
        obs, _ = DetectiveEnv(cases, config).reset(seed=123)
        for before, after in zip(original.neural_fqi, refit.neural_fqi, strict=True):
            self.assertTrue(
                np.array_equal(
                    neural_values(obs, before),
                    neural_values(obs, after),
                )
            )

    def test_masked_loss_ignores_visible_actions(self):
        # Shape (1, 3): one state and three actions. The first is visible, so
        # only the last two contribute to the mean loss (3² + 1²) / 2 = 5.
        values = torch.tensor([[100.0, 3.0, -1.0]], requires_grad=True)
        loss = masked_loss(
            values,
            torch.zeros_like(values),
            torch.tensor([[True, False, False]]),
        )
        self.assertEqual(loss.item(), 5.0)

        # The visible action must receive no gradient despite its large error.
        torch.autograd.backward(loss)
        assert values.grad is not None
        self.assertTrue(torch.equal(values.grad, torch.tensor([[0.0, 3.0, -1.0]])))

    def test_neural_backup_uses_legal_successor_values(self):
        cases = training_cases(make_data(), 42, history=History())
        config = InvestigationConfig(
            initial_clues=7,
            steps=3,
            epochs=2,
            batch_size=32,
        )
        table = training_table(cases, config)
        fitted = fit_policies(cases, config)

        # Reconstruct each backup from the actual next policy, one successor at a
        # time. A visible action with a higher value must not enter the target.
        for h in (1, 2):
            budget = 10 - h - 1
            future: "Dict[Tuple[int, ...], NDArray[np.float64]]" = {}

            for clues in combinations(range(10), budget + 1):
                obs = table.observations[table.index[clues], :, :] # (N, D), one mask
                values = neural_values(obs, fitted.neural_fqi[h - 1]) # (N, F)

                # Maximize over legal actions, never across training queries.
                legal = [j for j in range(10) if j not in clues]
                future[clues] = values[:, legal].max(axis=1) # (N,)

            expected = fit_network(
                table,
                budget,
                config,
                future,
            )
            self.assertTrue(
                torch.equal(
                    expected.output.weight,
                    fitted.neural_fqi[h].output.weight,
                )
            )

    def test_bellman_targets_and_immediate_labels(self):
        cases = training_cases(make_data(), 42, history=History())
        config = InvestigationConfig(initial_clues=7, steps=2)
        fitted = fit_policies(cases, config)

        # The final action uses the same label for both fits. With two actions
        # left, only FQI accounts for the best legal choice at the next step.
        self.assertTrue(np.array_equal(fitted.greedy[0, :, :], fitted.fqi[0, :, :]))
        self.assertFalse(np.array_equal(fitted.greedy[1, :, :], fitted.fqi[1, :, :]))

        # The unpenalized intercept makes mean prediction equal mean target for
        # each action. Derive targets by stepping Gymnasium, not via the fit table.
        residuals = np.zeros(2, dtype=np.float64) # (2,), Greedy and FQI
        for case in cases:
            env = DetectiveEnv([case], config)

            # Leave ratio 9 hidden so every starting set can take that action.
            for clues in combinations(range(9), 7):
                obs, _ = env.reset(options={"initial": clues})
                successor, reward, _, _, info = env.step(9)

                last = action_values(successor, fitted.fqi[0, :, :])
                best = max(
                    last.item(j)
                    for j in range(10)
                    if info["action_mask"].item(j)
                )

                # The immediate match is a training label, not a step reward.
                self.assertEqual(reward, 0.0)
                hit = float(env.prediction == case.target)
                residuals[0] += action_values(obs, fitted.greedy[1, :, :]).item(9) - hit
                residuals[1] += action_values(obs, fitted.fqi[1, :, :]).item(9) - best

        np.testing.assert_allclose(residuals, 0.0, atol=1e-9)

    def test_only_hidden_ratios_are_selectable(self):
        config = InvestigationConfig()
        env = DetectiveEnv([make_case()], config)

        # Shape (steps, actions, coefficients). Set only the intercepts so that
        # the visible action 0 would always win if the mask were ignored.
        weights = np.zeros((2, 10, 42), dtype=np.float64)
        weights[:, 0, -1] = 100
        weights[:, 6, -1] = 1

        start = (0, 1, 2)
        obs, info = env.reset(options={"initial": start})
        self.assertEqual(value_policy(weights)(obs, info["action_mask"]), 6)

    def test_one_step_has_no_planning_advantage(self):
        config = InvestigationConfig(initial_clues=8, steps=1)
        fitted = fit_policies(
            training_cases(make_data(), 42, history=History()),
            config,
        )
        self.assertTrue(np.array_equal(fitted.greedy, fitted.fqi))

        delta = np.zeros(12, dtype=np.float64)
        self.assertEqual(paired_interval(delta, config), (0.0, 0.0))

    def test_paired_company_means(self):
        config = InvestigationConfig(
            initial_clues=7,
            epochs=1,
        )

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            investigate(
                make_data(),
                config,
                gallery_seed=42,
                output_dir=directory,
                history=History(),
            )

            # One row per firm, budget and policy, regardless of how many
            # initial masks contributed to each firm's score.
            with (directory / "val_companies.csv").open(encoding="utf-8") as file:
                companies = list(csv.DictReader(file))
            self.assertEqual(len(companies), 2 * 3 * 6)

            def mean(name: str, metric: str):
                return sum(
                    float(r[metric])
                    for r in companies
                    if r["policy"] == name and r["budget"] == "9"
                ) / 2

            # Reconstruct each terminal contrast from the two firm-level means.
            for metric in ("recall_1", "mrr"):
                with (directory / f"val_paired_{metric}.csv").open(encoding="utf-8") as file:
                    contrasts = list(csv.DictReader(file))

                pairs = {(r["policy"], r["reference"]) for r in contrasts}
                self.assertIn(("fqi", "fixed"), pairs)
                self.assertIn(("neural_fqi", "fixed"), pairs)
                self.assertIn(("fixed", "random_exact"), pairs)

                for row in contrasts:
                    delta = mean(row["policy"], metric) - mean(row["reference"], metric)
                    self.assertAlmostEqual(float(row["difference"]), delta)


class InvestigationTest(TestCase):
    def test_oracle_is_restricted_to_reachable_masks(self):
        data = make_data()
        (batch,) = retrieval_sets(
            data,
            "val",
            EvalConfig(budgets=(9,)),
            snapshot=snapshot(data, History(), 42),
        )
        starts = list(combinations(range(len(FEATURES)), 8))

        # Ranks are indexed by (firm, final mask); oracle by (firm, initial mask).
        ranks, oracle = reference_ranks(batch, starts)

        # Each eight-clue start can reach exactly two of the ten nine-clue masks.
        masks = list(combinations(range(len(FEATURES)), 9))
        for j, start in enumerate(starts):
            indices = [
                k for k, mask in enumerate(masks)
                if set(start).issubset(mask)
            ]

            for i in range(len(batch.target)):
                best = min(ranks.item(i, k) for k in indices)
                self.assertEqual(oracle.item(i, j), best)

    def test_six_policies_and_terminal_rewards(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            investigate(
                make_data(),
                InvestigationConfig(initial_clues=9, steps=1),
                gallery_seed=42,
                output_dir=directory,
                history=History(),
            )

            with (directory / "val_metrics.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            # With only one action left, all policies and the oracle must agree.
            self.assertEqual(len(rows), 12)
            self.assertEqual(len({r["mrr"] for r in rows if r["budget"] == "10"}), 1)
            self.assertEqual(
                {r["policy"] for r in rows},
                {"fixed", "random_exact", "greedy", "fqi", "neural_fqi", "oracle"},
            )

            # A correct initial guess does not count until the last reveal.
            with (directory / "val_trajectories.csv").open(encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    hit = row["budget"] == "10" and row["top1"] == row["stock_code"]
                    self.assertEqual(float(row["reward"]), float(hit))

            self.assertFalse((directory / "test_metrics.csv").exists())

    def test_invalid_budgets_and_candidate_counts(self):
        for initial, steps in ((0, 2), (1, 2), (3, 0), (9, 2)):
            with self.assertRaises(ValueError):
                _ = InvestigationConfig(initial_clues=initial, steps=steps)

        with self.assertRaises(ValueError):
            _ = InvestigationConfig(top_k=1)

        for ridge in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _ = InvestigationConfig(ridge=ridge)

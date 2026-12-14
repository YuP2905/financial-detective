from __future__ import annotations
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TYPE_CHECKING,
)
if TYPE_CHECKING:
    from numpy.typing import NDArray
    from pathlib import Path
    from src.configs import InvestigationConfig
    from src.dataset import FingerprintData
    from src.evaluate import RetrievalSet

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from tqdm import tqdm
import csv
import numpy as np

from src.baseline import masked_cosine
from src.configs import EvalConfig
from src.detective_env import (
    SPREAD,
    ActionMask,
    Case,
    DetectiveEnv,
    Observation,
    training_cases,
)
from src.evaluate import retrieval_sets
from src.load import FEATURES
from src.logger import logger

type Policy = Callable[[Observation, ActionMask], int]


def fixed_order(cases: List[Case]):
    # Prefer ratios that change least across years in standardized units. Fit this
    # order once on training pairs, not on the outcomes of validation investigations.
    drift = np.zeros(len(FEATURES), dtype=np.float64)
    for case in cases:
        drift += np.abs(case.query - case.gallery[case.target, :])

    return tuple(int(j) for j in np.argsort(drift, kind="stable"))


def disagreement(observation: Observation, mask: ActionMask):
    # A ratio shared by all likely companies won't help separate them. This is a
    # heuristic, not expected information gain: it ignores drift in the query year.
    scores = np.where(
        mask,
        observation[SPREAD],
        -np.inf,
    )
    return int(np.argmax(scores))


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class Decision:
    # Evaluation log only. Do not feed these fields back to the policy.
    action: str
    prediction: int # Gallery column, not the stock code
    rank: int       # Position of the correct company, starting at 1
    reward: float


def rollout(
    env: DetectiveEnv,
    start: Tuple[int, ...],
    select: Policy,
):
    # Record the initial prediction before charging the first action.
    observation, info = env.reset(options={"initial": start})
    yield Decision(
        action="",
        prediction=env.prediction,
        rank=env.rank,
        reward=0.0,
    )

    while True:
        mask = info["action_mask"]
        index = select(observation, mask)
        if not env.action_space.contains(index) or not mask.item(index):
            raise ValueError(
                f"Policy selected unavailable clue {index}."
            )

        observation, reward, terminated, truncated, info = env.step(index)
        yield Decision(
            action=FEATURES[index],
            prediction=env.prediction,
            rank=env.rank,
            reward=reward,
        )

        if terminated or truncated:
            return


def reference_ranks(
    batch: "RetrievalSet",
    starts: List[Tuple[int, ...]],
):
    # Offline only. A policy must choose a clue before the simulator reveals its value.
    scores = masked_cosine(batch.query, batch.gallery.values)
    ranks = batch.rank_scores(scores).rank # (N, M), M = C(F, current budget)

    # Uniform starts + uniform sampling without replacement give every final mask
    # the same probability. Averaging all M masks is the exact random expectation.
    # The hindsight oracle can instead pick the best superset of each specific start.
    oracle = np.empty(
        (len(batch.target), len(starts)),
        dtype=np.intp,
    )
    masks = batch.query.visible[:len(batch.clues)] # (M, F), identical for all companies
    for j, start in enumerate(starts):
        reachable = masks[:, list(start)].all(axis=1) # (M,), keeps every initial clue
        oracle[:, j] = ranks[:, reachable].min(axis=1)

    return ranks, oracle


def investigate(
    data: "FingerprintData",
    config: "InvestigationConfig",
    gallery_seed: int,
    output_dir: Optional["Path"],
    policy: Optional[Policy] = None,
):
    split = config.split
    if split is None:
        raise ValueError(
            "Choose a validation or test split for the investigation."
        )

    pairs = training_cases(data, gallery_seed)
    order = fixed_order(pairs)
    logger.info(f"Training pairs: {len(pairs)} | Fixed order: {[FEATURES[j] for j in order]}")

    def fixed(_observation: Observation, mask: ActionMask):
        return next(j for j in order if mask.item(j))

    # A new policy plugs in here. No policy gets the simulator, true rank or rewards.
    policies: Dict[str, Policy] = {"fixed": fixed, "disagreement": disagreement}
    if policy is not None:
        policies["agent"] = policy

    starts = list(
        combinations(
            range(len(FEATURES)),
            config.initial_clues,
        )
    )
    budgets = range(config.initial_clues, config.initial_clues + config.steps + 1)

    # Reuse the original split, normalization and shuffled code-to-column mapping.
    # The full query is available to the simulator only, never to the action selector.
    (full,) = retrieval_sets(
        data,
        split,
        EvalConfig(budgets=(len(FEATURES),), gallery_seed=gallery_seed),
    )
    count = len(full.target) * len(starts)
    results: Dict[str, NDArray[np.intp]] = {
        name: np.empty((count, len(budgets)), dtype=np.intp) for name in policies
    } # (companies * initial masks, initial rank + one column per step)

    with ExitStack() as files:
        metrics = traces = evidence = None
        if output_dir is not None:
            def writer(name: str):
                path = output_dir / f"{split}_{name}.csv"
                return csv.writer(
                    files.enter_context(
                        path.open(
                            "w",
                            encoding="utf-8",
                            newline="",
                        )
                    )
                )

            metrics = writer("metrics")
            traces = writer("trajectories")
            evidence = writer("evidence")

            metrics.writerow((
                "policy", "budget", "companies", "starts", "recall_1", "recall_5", "mrr",
            ))
            traces.writerow((
                "policy", "stock_code", "initial_clues", "budget", "action", "top1", "rank", "reward",
            ))
            evidence.writerow((
                "policy", "stock_code", "initial_clues", "top1", "clue", "margin_change",
            ))

        progress = tqdm(
            full.query_codes,
            desc=f"Investigating {split}",
            disable=None,
        )
        for i, code in enumerate(progress):
            case = Case(
                query=full.query.values[i, :],
                gallery=full.gallery.values,
                target=full.target.item(i),
            )
            env = DetectiveEnv([case], config)

            for j, start in enumerate(starts):
                row = i * len(starts) + j
                clues = "|".join(FEATURES[k] for k in start)

                for name, select in policies.items():
                    history = rollout(
                        env,
                        start,
                        select,
                    )
                    for t, decision in enumerate(history):
                        results[name][row, t] = decision.rank
                        if traces is not None:
                            traces.writerow((
                                name, code, clues, budgets[t], decision.action,
                                full.gallery_codes[decision.prediction], decision.rank, decision.reward,
                            ))

                    # Explain the final prediction even when it was wrong.
                    if evidence is not None:
                        for clue, change in env.evidence().items():
                            evidence.writerow((
                                name, code, clues, full.gallery_codes[env.prediction], clue, change,
                            ))

        # Score the counterfactuals only after every deployed policy has finished.
        # Process one budget at a time instead of retaining every score matrix.
        for t, budget in enumerate(budgets):
            (batch,) = retrieval_sets(
                data,
                split,
                EvalConfig(budgets=(budget,), gallery_seed=gallery_seed),
            )
            random_ranks, oracle = reference_ranks(batch, starts)
            rankings: Dict[str, NDArray[np.intp]] = {"random_exact": random_ranks}
            for name, history in results.items():
                rankings[name] = history[:, t]
            rankings["oracle"] = oracle

            for name, ranks in rankings.items():
                r1 = float(np.less_equal(ranks, 1).mean())
                r5 = float(np.less_equal(ranks, 5).mean())
                mrr = float((1.0 / ranks).mean())
                if metrics is not None:
                    metrics.writerow((name, budget, len(full.target), count, r1, r5, mrr))

                logger.info(
                    f"{split} | {name:12} | {budget} clues | R@1 {r1:.2%} | R@5 {r5:.2%} | MRR {mrr:.4f}"
                )

    if output_dir is not None:
        logger.info(f"Saved investigation metrics, trajectories and evidence to {output_dir}")

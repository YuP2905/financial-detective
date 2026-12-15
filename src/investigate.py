from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import (
        Callable,
        Dict,
        List,
        Optional,
        Tuple,
    )
    from numpy.typing import NDArray
    from pathlib import Path

    from src.configs import InvestigationConfig
    from src.dataset import FingerprintData
    from src.detective_env import (
        ActionMask,
        Observation,
    )
    from src.evaluate import RetrievalSet
    from src.history import History

    type Policy = Callable[[Observation, ActionMask], int]

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from tqdm import tqdm
import csv
import numpy as np

from src.acquisition import (
    fit_policies,
    value_policy,
)
from src.baseline import masked_cosine
from src.configs import EvalConfig
from src.dataset import VALIDATION_YEAR
from src.detective_env import (
    Case,
    DetectiveEnv,
    training_cases,
)
from src.evaluate import retrieval_sets
from src.history import snapshot
from src.load import FEATURES
from src.logger import logger


def temporal_drift(cases: "List[Case]"):
    # Prefer ratios that change least across years in standardized units. Fit this
    # order once on training pairs, not on the outcomes of validation investigations.
    drift = np.zeros(len(FEATURES), dtype=np.float64) # (F,), one sum per ratio
    for case in cases:
        # Match each query to its own company's pooled history, not the nearest candidate.
        drift += np.abs(case.query - case.gallery[case.target, :])

    return drift / len(cases) # (F,), mean absolute change in training z-scores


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
    start: "Tuple[int, ...]",
    select: "Policy",
):
    # Record the initial prediction before revealing the first new ratio.
    observation, info = env.reset(options={"initial": start})
    yield Decision(
        action="",
        prediction=env.prediction,
        rank=env.rank,
        reward=0.0,
    )

    # The policy sees only the current (4F + 2,) observation and legal actions.
    # Validate the feature index before using it to look up its mask entry.
    while True:
        mask = info["action_mask"] # (F,), 1 for an available ratio
        index = select(observation, mask)

        if not env.action_space.contains(index) or not mask.item(index):
            raise ValueError(
                f"Policy selected unavailable clue {index}."
            )

        # Log the resulting rank, not the rank before the selected clue was revealed.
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
    starts: "List[Tuple[int, ...]]",
):
    # For N companies and M = C(F, current budget) masks, row i * M + j
    # holds company i under mask j. Columns are the G shuffled candidates.
    scores = masked_cosine(batch.query, batch.gallery.values) # (N * M, G)
    ranks = batch.rank_scores(scores).rank # (N, M), one-based rank of the true company

    # Uniform starts + uniform sampling without replacement give every final mask
    # the same probability. Averaging all M masks is the exact random expectation.
    # The hindsight oracle instead picks the best superset of each of the S starts.
    oracle = np.empty(
        (len(batch.target), len(starts)),
        dtype=np.intp,
    ) # (N, S), one best reachable rank per company and starting mask

    masks = batch.query.visible[:len(batch.clues)] # (M, F), identical for all companies
    for j, start in enumerate(starts):
        reachable = masks[:, list(start)].all(axis=1) # (M,), keeps every initial clue
        oracle[:, j] = ranks[:, reachable].min(axis=1) # (N,), minimize within each company

    return ranks, oracle


def investigate(
    data: "FingerprintData",
    config: "InvestigationConfig",
    gallery_seed: int,
    output_dir: "Optional[Path]",
    *,
    history: "History",
):
    # Freeze the validation gallery (G, F) before evaluating any policy.
    view = snapshot(data, history, gallery_seed)
    logger.info(
        f"{history} | {len(view.codes)} companies | "
        + f"{sum(map(len, view.years))} historical reports"
    )
    logger.info(f"Policy seed: {config.seed}")

    # Training uses earlier query years with their own historical cutoffs.
    pairs = training_cases(
        data,
        gallery_seed,
        history=history,
    )
    drift = temporal_drift(pairs) # (F,), mean absolute change per ratio
    order = sorted(
        range(len(FEATURES)),
        key=drift.item,
    )
    logger.info(
        f"Training pairs: {len(pairs)} | Fixed order: {[FEATURES[j] for j in order]}"
    )

    def fixed(_observation: "Observation", mask: "ActionMask"):
        # Skip known ratios without changing the order learned on training reports.
        return next(j for j in order if mask.item(j))

    # Only training queries determine the fixed order and fitted policies.
    # Random and oracle are evaluated exactly from all reachable clue sets below.
    fitted = fit_policies(pairs, config)
    policies: "Dict[str, Policy]" = {
        "fixed": fixed,
        "greedy": value_policy(fitted.greedy),
        "fqi": value_policy(fitted.fqi),
        "neural_fqi": value_policy(fitted.neural_fqi),
    }

    # Use every initial clue set in the same order for all companies and policies.
    # With three of ten ratios, S = 120 starts. Budget index t = 0 precedes all actions.
    starts = list(
        combinations(
            range(len(FEATURES)),
            config.initial_clues,
        )
    )
    budgets = range(
        config.initial_clues,
        config.initial_clues + config.steps + 1,
    )

    # Use the same validation snapshot for the trajectories and reference ranks.
    # The full query is available to the simulator only, never to the action selector.
    (full,) = retrieval_sets(
        data,
        "val",
        EvalConfig(
            budgets=(len(FEATURES),),
            gallery_seed=gallery_seed,
        ),
        snapshot=view,
    )

    # Each policy stores ranks in a (N * S, T) matrix. T includes the starting
    # budget and one column per reveal. Rows for each company stay contiguous.
    count = len(full.target) * len(starts)
    results: "Dict[str, NDArray[np.intp]]" = {
        name: np.empty(
            (count, len(budgets)),
            dtype=np.intp,
        )
        for name in policies
    }

    # Keep all CSV streams open for the evaluation and close them together on exit.
    with ExitStack() as files:
        metrics = traces = companies = intervals = None
        if output_dir is not None:

            def writer(name: str):
                path = output_dir / f"val_{name}.csv"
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
            companies = writer("companies")
            traces = writer("trajectories")

            # Record the years actually pooled for each candidate. A reporting gap
            # can make the newest available report older than the requested cutoff.
            audit = writer("history")
            audit.writerow((
                "stock_code", "query_year", "cutoff", "limit", "pool",
                "available", "used", "age", "years",
            ))
            for i, code in enumerate(view.codes):
                years = view.years[i]
                audit.writerow((
                    code,
                    VALIDATION_YEAR,
                    VALIDATION_YEAR - history.gap,
                    history.limit,
                    history.pool,
                    view.available[i],
                    len(years),
                    VALIDATION_YEAR - years[-1],
                    "|".join(map(str, years)),
                ))

            # Each paired comparison uses company-level differences at the final budget.
            intervals = {
                metric: writer(f"paired_{metric}")
                for metric in ("recall_1", "mrr")
            }
            for output in intervals.values():
                output.writerow((
                    "policy", "reference", "difference", "lower_95", "upper_95",
                ))

            # Keep aggregate metrics, company means and individual actions separate.
            metrics.writerow((
                "policy", "budget", "companies", "starts",
                "recall_1", "recall_5", "mrr", "retriever",
            ))
            companies.writerow((
                "policy", "budget", "stock_code", "recall_1", "recall_5", "mrr",
            ))
            traces.writerow((
                "policy", "stock_code", "initial_clues", "budget",
                "action", "top1", "rank", "reward",
            ))

        # At full budget there is one query row per company (N, F). The target
        # vector (N,) maps those rows to columns of the shared gallery (G, F).
        progress = tqdm(
            full.query_codes,
            desc="Investigating validation reports",
            disable=None,
        )
        for i, code in enumerate(progress):
            case = Case(
                query=full.query.values[i, :],
                gallery=full.gallery.values,
                target=full.target.item(i),
            )
            env = DetectiveEnv([case], config)

            # Reset to the same start for every policy. Translate gallery columns
            # to company codes only when writing the trajectory, never for selection.
            for j, start in enumerate(starts):
                row = i * len(starts) + j
                clues = "|".join(FEATURES[k] for k in start)

                for name, select in policies.items():
                    decisions = rollout(env, start, select)
                    for t, decision in enumerate(decisions):
                        results[name][row, t] = decision.rank
                        if traces is not None:
                            traces.writerow((
                                name,
                                code,
                                clues,
                                budgets[t],
                                decision.action,
                                full.gallery_codes[decision.prediction],
                                decision.rank,
                                decision.reward,
                            ))

        # Score the counterfactuals only after every deployed policy has finished.
        # Process one budget at a time instead of retaining every score matrix.
        for t, budget in enumerate(budgets):
            (batch,) = retrieval_sets(
                data,
                "val",
                EvalConfig(
                    budgets=(budget,),
                    gallery_seed=gallery_seed,
                ),
                snapshot=view,
            )

            # Random averages all M masks at this budget (N, M). Oracle keeps
            # the S starting masks (N, S), as do the policies' flat (N * S,) columns.
            random_ranks, oracle = reference_ranks(batch, starts)
            rankings: "Dict[str, NDArray[np.intp]]" = {"random_exact": random_ranks}
            for name, trajectory in results.items():
                rankings[name] = trajectory[:, t]
            rankings["oracle"] = oracle

            # Each company contributes the same number of masks within a method.
            # Averaging over all entries therefore gives every company equal weight.
            accuracy: "Dict[str, NDArray[np.float64]]" = {}
            reciprocal: "Dict[str, NDArray[np.float64]]" = {}
            for name, ranks in rankings.items():
                r1 = float(np.less_equal(ranks, 1).mean())
                r5 = float(np.less_equal(ranks, 5).mean())
                mrr = float((1.0 / ranks).mean())
                if metrics is not None:
                    metrics.writerow((
                        name, budget, len(full.target), count, r1, r5, mrr, "cosine",
                    ))

                # Collapse correlated masks within each company before pairing methods.
                rows = ranks.reshape(len(full.target), -1) # (N, M) or (N, S)
                accuracy[name] = np.equal(rows, 1).mean(axis=1) # (N,), Recall@1
                reciprocal[name] = (1.0 / rows).mean(axis=1) # (N,), mean reciprocal rank

                if companies is not None:
                    for i, code in enumerate(full.query_codes):
                        companies.writerow((
                            name,
                            budget,
                            code,
                            accuracy[name].item(i),
                            np.less_equal(rows[i, :], 5).mean(),
                            reciprocal[name].item(i),
                        ))

                logger.info(
                    f"val | {name:12} | {budget} clues | "
                    + f"R@1 {r1:.2%} | R@5 {r5:.2%} | MRR {mrr:.4f}"
                )

            # Align companies by query row. Positive differences favor the first method.
            if intervals and budget == budgets[-1]:
                for method, baseline in (
                    ("fixed", "random_exact"),
                    ("greedy", "random_exact"),
                    ("fqi", "random_exact"),
                    ("neural_fqi", "random_exact"),
                    ("fqi", "greedy"),
                    ("neural_fqi", "fqi"),
                    ("fqi", "fixed"),
                    ("neural_fqi", "fixed"),
                ):
                    for metric, values in (("recall_1", accuracy), ("mrr", reciprocal)):
                        delta = values[method] - values[baseline] # (N,)
                        low, high = paired_interval(delta, config)
                        intervals[metric].writerow((
                            method, baseline, delta.mean(), low, high,
                        ))

    if output_dir is not None:
        logger.info(f"Saved validation metrics, trajectories and report years to {output_dir}")


def paired_interval(
    delta: "NDArray[np.float64]",
    config: "InvestigationConfig",
):
    # Hold the gallery fixed and resample query companies, not individual masks.
    # Reuse the same bootstrap draws across contrasts, independent of training.
    rng = np.random.default_rng(config.bootstrap_seed)
    draws = rng.choice(
        delta,
        size=(config.bootstrap_samples, len(delta)),
        replace=True,
    ) # (bootstrap samples, N), one resampled set of company differences per row

    # Average each resample, then take the central 95% of those means.
    bounds = np.quantile(
        draws.mean(axis=1),
        (0.025, 0.975),
    ) # (2,), lower and upper percentile bounds
    return float(bounds.item(0)), float(bounds.item(1))

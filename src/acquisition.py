from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Optional,
        Tuple,
    )

    from numpy.typing import NDArray
    from torch import Tensor
    from torch.optim import Optimizer

    from src.configs import InvestigationConfig
    from src.detective_env import (
        ActionMask,
        Case,
        Observation,
    )

    # Use sorted ratio indices as keys. Each key maps to one value per training case.
    type Clues = Tuple[int, ...]
    type Continuation = Dict[Clues, NDArray[np.float64]]

from dataclasses import dataclass
from itertools import combinations
from math import comb
from tqdm import tqdm
import numpy as np
import torch

from src.detective_env import observe_case
from src.load import FEATURES
from src.logger import logger
from src.model import ActionValueNet


@dataclass(
    kw_only=True,
    slots=True,
    frozen=True,
)
class TrainingTable:
    # M masks, A nonterminal masks, N company-year queries, D observation features.
    # A mask has the same row across queries, even when their galleries differ.
    index: "Dict[Clues, int]"            # Visible ratio indices -> mask row
    observations: "NDArray[np.float32]"  # (A, N, D), rows 0 through A - 1
    correct: "NDArray[np.float64]"       # (M, N), 1 if the issuing firm ranks first


def training_table(
    cases: "List[Case]",
    config: "InvestigationConfig",
):
    # Revealing ratios 4 then 7 or 7 then 4 gives the same ranking. Enumerate
    # each visible set once, grouped by the number of ratios already revealed.
    end = config.initial_clues + config.steps
    masks = [
        clues
        for budget in range(config.initial_clues, end + 1)
        for clues in combinations(range(len(FEATURES)), budget)
    ]

    # F is the number of ratios. True means observed, not available to acquire.
    visible = np.zeros(
        (len(masks), len(FEATURES)),
        dtype=np.bool_,
    )  # (M, F)
    for i, clues in enumerate(masks):
        visible[i, list(clues)] = True

    # Terminal states supply identity labels but are never inputs to a policy.
    active = sum(len(clues) < end for clues in masks)
    observations = np.empty(
        (active, len(cases), config.observation_dim),
        dtype=np.float32,
    )  # (A, N, D)
    correct = np.empty(
        (len(masks), len(cases)),
        dtype=np.float64,
    )  # (M, N)

    # Score all masks against the same G candidates for this query. Each row
    # of order holds gallery indices in rank order, with ties in gallery order.
    progress = tqdm(
        cases,
        desc="Scoring training masks",
        disable=None,
    )
    for i, case in enumerate(progress):
        batch, order = observe_case(
            case,
            visible,
            config,
        )  # (M, D), (M, G)
        observations[:, i, :] = batch[:active, :]  # (A, D)
        correct[:, i] = np.equal(order[:, 0], case.target)  # (M,)

    return TrainingTable(
        index={clues: i for i, clues in enumerate(masks)},
        observations=observations,
        correct=correct,
    )


def action_targets(
    table: TrainingTable,
    budget: int,
    continuation: "Optional[Continuation]",
):
    # The j-th legal action and its successor key must stay aligned with row j
    # of targets. There are L = F - budget legal actions for every mask here.
    for clues in combinations(range(len(FEATURES)), budget):
        legal = [j for j in range(len(FEATURES)) if j not in clues]
        after = [tuple(sorted((*clues, j))) for j in legal]

        if continuation is None:
            # Greedy and the final FQI decision use the next top-1 match.
            successors = [table.index[key] for key in after]
            targets = table.correct[successors, :]  # (L, N)
        else:
            # Earlier FQI decisions have zero immediate reward and no discount.
            targets = np.stack([continuation[key] for key in after])  # (L, N)

        yield clues, legal, targets


def fit_actions(
    table: TrainingTable,
    budget: int,
    ridge: float,
    continuation: "Optional[Continuation]" = None,
):
    # Fit a separate regression for each of F ratios. D includes the intercept.
    count = len(FEATURES)
    width = len(table.observations[0, 0, :])
    gram = np.zeros((count, width, width), dtype=np.float64)  # (F, D, D)
    rhs = np.zeros((count, width), dtype=np.float64)  # (F, D)

    for clues, legal, targets in action_targets(table, budget, continuation):
        # Remaining budget is constant within this fit. Use its column for an
        # intercept and accumulate small matrices instead of storing transitions.
        x = table.observations[table.index[clues], :, :].astype(np.float64)  # (N, D)
        x[:, -1] = 1.0

        # Only hidden ratios receive examples. The L legal actions share the
        # same design matrix but each has its own row of targets.
        gram[legal] += x.T @ x  # (D, D) broadcast over L actions
        rhs[legal] += targets @ x  # (L, N) @ (N, D) -> (L, D)

    # Each intercept's diagonal counts that action's examples. Scale the penalty
    # by this count so ridge multiplies ||w||² in the mean, not the sum, of losses.
    diagonal = np.arange(width - 1)  # (D - 1,), exclude the intercept
    gram[:, diagonal, diagonal] += ridge * gram[:, -1, -1, None]

    # Solve one system per ratio with a column vector on the right.
    weights = np.linalg.solve(
        gram,
        rhs[:, :, None],  # (F, D, 1)
    ).squeeze(-1)  # (F, D)
    if not np.isfinite(weights).all():
        raise ValueError(
            "Non-finite acquisition weights."
        )

    return weights


def masked_loss(
    prediction: "Tensor",
    target: "Tensor",
    visible: "Tensor",
):
    # All inputs are (B, F): B states by F ratios. Visible ratios have no
    # target, so exclude them from both the gradient and the sample count.
    residual = (prediction - target).masked_fill(visible, 0)  # (B, F)
    return residual.square().sum() / (~visible).sum()


def train_epoch(
    model: ActionValueNet,
    optimizer: "Optimizer",
    states: "Tensor",
    targets: "Tensor",
    batch_size: int,
):
    # Shuffle S mask-query rows together so each state keeps its target vector.
    order = torch.randperm(len(states))  # (S,)
    width = len(FEATURES)
    for start in range(0, len(states), batch_size):
        rows = order[start:start + batch_size]  # (B,), last batch may be smaller
        batch = states[rows]  # (B, D)

        # The first F columns store observed values; the next F distinguish
        # hidden ratios from observed ratios whose standardized value is zero.
        loss = masked_loss(
            model.forward(batch),  # (B, F)
            targets[rows],  # (B, F)
            batch[:, width:2 * width].bool(),  # (B, F), True masks the loss
        )
        if not torch.isfinite(loss):
            raise ValueError(
                "Non-finite action value loss."
            )

        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()


def fit_network(
    table: TrainingTable,
    budget: int,
    config: "InvestigationConfig",
    continuation: "Optional[Continuation]" = None,
):
    # The K masks at this budget occupy consecutive rows, starting with the
    # lexicographically first combination. Keep the states as a view of the table.
    width = len(FEATURES)
    first = table.index[tuple(range(budget))]
    count = comb(width, budget)
    states = table.observations[first:first + count, :, :]  # (K, N, D)
    labels = np.zeros((*states.shape[:2], width), dtype=np.float32)  # (K, N, F)

    # Subtract first to get the local mask row. Indexing by legal places the
    # action axis first, matching targets. The loss ignores all other columns.
    for clues, legal, targets in action_targets(table, budget, continuation):
        labels[table.index[clues] - first, :, legal] = targets  # (L, N)

    # Flatten in the same order: row k * N + i is mask k applied to query i.
    x = torch.as_tensor(states).flatten(0, 1)  # (K * N, D)
    y = torch.as_tensor(labels).flatten(0, 1)  # (K * N, F)

    # Reproduce initialization and minibatch order independently at each stage.
    _ = torch.default_generator.manual_seed(config.seed + budget)
    model = ActionValueNet(
        config.observation_dim - 1,
        config.hidden_dim,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    epochs = tqdm(
        range(config.epochs),
        desc=f"Neural FQI | {budget} clues",
        leave=False,
        disable=None,
    )
    for _epoch in epochs:
        train_epoch(
            model,
            optimizer,
            x,
            y,
            config.batch_size,
        )

    return model.eval()


def neural_values(
    observation: "Observation",
    model: ActionValueNet,
):
    # A single decision maps (D,) to (F,); a backup maps (N, D) to (N, F).
    with torch.inference_mode():
        values = model.forward(torch.as_tensor(observation))
        return np.asarray(
            values.numpy(),
            dtype=np.float64,
        )


def action_values(
    observation: "Observation",
    weights: "NDArray[np.float64]",
):
    # Drop the remaining budget and add each ratio's fitted intercept instead.
    # (..., D - 1) @ (D - 1, F) + (F,) gives one score per ratio and query.
    return observation[..., :-1] @ weights[:, :-1].T + weights[:, -1]


def value_policy(weights: "NDArray[np.float64] | List[ActionValueNet]"):
    def select(
        observation: "Observation",
        mask: "ActionMask",
    ):
        # Fits are stored in reverse decision order. With one action left,
        # the final entry of the observation selects stage 0 for either model.
        remaining = int(observation.item(-1))
        if isinstance(weights, list):
            scores = neural_values(observation, weights[remaining - 1])
        else:
            scores = action_values(observation, weights[remaining - 1, :, :])

        # Unlike the visibility flags, the action mask is 1 for hidden ratios.
        scores[mask == 0] = -np.inf  # (F,), exclude already acquired ratios
        return int(np.argmax(scores))

    return select


@dataclass(
    kw_only=True,
    slots=True,
    frozen=True,
)
class FittedPolicies:
    # Row h - 1 is used with h actions left. The linear policies share row 0.
    greedy: "NDArray[np.float64]"  # (steps, F, D)
    fqi: "NDArray[np.float64]"  # (steps, F, D)
    neural_fqi: "List[ActionValueNet]"  # One network per stage


def fit_policies(
    cases: "List[Case]",
    config: "InvestigationConfig",
):
    table = training_table(cases, config)
    greedy: "List[NDArray[np.float64]]" = []
    fqi: "List[NDArray[np.float64]]" = []
    neural_fqi: "List[ActionValueNet]" = []
    continuation: "Continuation" = {}
    neural_continuation: "Continuation" = {}

    # Fit the last decision first. For a 3 -> 5 investigation, learn to pick
    # the fifth ratio from four clues, then use those values to pick the fourth.
    end = config.initial_clues + config.steps
    for budget in reversed(range(config.initial_clues, end)):
        immediate = fit_actions(
            table,
            budget,
            config.ridge,
        )
        greedy.append(immediate)  # (F, D) per stage

        # With one action left, Greedy and linear FQI have the same labels.
        # Earlier stages use each model's own predictions from the next stage.
        weights = immediate
        if continuation:
            weights = fit_actions(
                table,
                budget,
                config.ridge,
                continuation,
            )

        network = fit_network(
            table,
            budget,
            config,
            neural_continuation or None,
        )
        fqi.append(weights)
        neural_fqi.append(network)

        # Back up one value per successor mask and query. The initial stage has
        # no predecessor, so its fitted values need not be propagated further.
        continuation = {}
        neural_continuation = {}
        if budget > config.initial_clues:
            for clues in combinations(range(len(FEATURES)), budget):
                obs = table.observations[table.index[clues], :, :]  # (N, D)
                values = action_values(obs, weights)  # (N, F)
                predictions = neural_values(obs, network)  # (N, F)

                # A ratio cannot be acquired twice. Maximize over the remaining
                # columns, using predicted scores rather than the true labels.
                values[:, list(clues)] = -np.inf
                predictions[:, list(clues)] = -np.inf
                continuation[clues] = values.max(axis=1)  # (N,)
                neural_continuation[clues] = predictions.max(axis=1)  # (N,)

        states = comb(len(FEATURES), budget) * len(cases)
        transitions = states * (len(FEATURES) - budget)
        logger.info(
            f"{budget} clues | {states} training states | {transitions} legal transitions"
        )

    return FittedPolicies(
        greedy=np.stack(greedy),
        fqi=np.stack(fqi),
        neural_fqi=neural_fqi,
    )

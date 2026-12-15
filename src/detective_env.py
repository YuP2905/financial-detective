from __future__ import annotations
from typing import (
    TYPE_CHECKING,
    final,
    override,
)

if TYPE_CHECKING:
    from typing import (
        Dict,
        List,
        Optional,
        Tuple,
    )
    from numpy.typing import NDArray

    from src.configs import InvestigationConfig
    from src.dataset import FingerprintData
    from src.history import History

    type Observation = NDArray[np.float32] # (4F + 2,) for a single clue set
    type ActionMask = NDArray[np.int8]     # (F,), 1 if the ratio can be requested

from dataclasses import dataclass
from gymnasium import (
    Env,
    spaces,
)
import numpy as np

from src.baseline import masked_cosine
from src.dataset import (
    TRAIN_END_YEAR,
    QueryData,
)
from src.history import snapshot
from src.load import FEATURES


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class Case:
    # Simulator only. The policy never receives a query row, company code or label.
    # F counts financial ratios and G counts companies in this year's gallery.
    query: "NDArray[np.float32]"   # (F,), complete standardized report from the later year
    gallery: "NDArray[np.float32]" # (G, F), one historical fingerprint per company
    target: int                    # Row in gallery, column in the similarity matrix

    def __post_init__(self):
        if (
            self.query.shape != (len(FEATURES),)
            or self.gallery.ndim != 2
            or self.gallery.shape[1] != len(FEATURES)
            or len(self.gallery) < 2
            or not 0 <= self.target < len(self.gallery)
        ):
            raise ValueError(
                "Expected one complete query and at least two candidates including its match."
            )

        # Only the query is masked. Every historical ratio can enter the top-K
        # statistics, even if the corresponding query ratio has not been revealed.
        if (
            not np.isfinite(self.query).all()
            or not np.isfinite(self.gallery).all()
        ):
            raise ValueError(
                "All query and gallery ratios must be finite."
            )


def training_cases(
    data: "FingerprintData",
    gallery_seed: int,
    *,
    history: "History",
):
    # The earliest training year supplies history but cannot itself be a query.
    years = sorted({data.year.item(int(row)) for row in data.indices("train")})
    if years and years[-1] > TRAIN_END_YEAR:
        raise ValueError(
            f"Training report after {TRAIN_END_YEAR}: {years[-1]}"
        )

    # Each later report is a query once. All candidates, including negatives,
    # use only reports preceding that query's fiscal year.
    cases: "List[Case]" = []
    for year in years[1:]:
        view = snapshot(
            data,
            history,
            gallery_seed,
            training_year=year,
        )
        if len(view.codes) < 2:
            continue

        # view.queries (N,) indexes the original reports. A query's position j
        # need not match its company's column in the shuffled gallery (G, F).
        columns = {code: j for j, code in enumerate(view.codes)}
        for j in range(len(view.queries)):
            row = view.queries.item(j)
            code = data.stock_code.item(row)

            # Standardize all F ratios with the same training statistics as the gallery.
            cases.append(
                Case(
                    query=(data.ratios[row, :] - data.mean) / data.std,
                    gallery=view.values,
                    target=columns[code],
                )
            )

    if not cases:
        raise ValueError(
            "No training query has an earlier match and at least two candidates."
        )

    return cases


# The spread follows the visible ratios, visibility flags and candidate means.
SPREAD = slice(3 * len(FEATURES), 4 * len(FEATURES))


def observe_case(
    case: Case,
    visible: "NDArray[np.bool_]",
    config: "InvestigationConfig",
):
    # visible (B, F) contains B clue sets for the same query. Training scores
    # them in a batch; a Gymnasium step supplies B = 1. True means revealed.
    query = QueryData(
        values=np.where(visible, case.query, np.float32(0)), # (B, F)
        visible=visible,
    )

    # Compare only visible ratios. No step in observation building uses the label.
    scores = masked_cosine(query, case.gallery) # (B, G), one score per mask and company
    if not np.isfinite(scores).all():
        raise ValueError(
            "Non-finite candidate scores."
        )

    # Re-rank the entire gallery. Ties keep its seeded order, and candidates
    # outside the previous top K can become the new leader after a reveal.
    order = np.argsort(
        -scores,
        axis=1,
        kind="stable",
    ) # (B, G), gallery indices from highest to lowest score

    # K is capped at G. Gather the same companies in the same order for both
    # the complete historical ratios and their masked similarity to the query.
    top = order[:, :config.top_k] # (B, K)
    candidates = case.gallery[top, :] # (B, K, F)
    similarity = np.take_along_axis(scores, top, axis=1) # (B, K)
    remaining = config.steps + config.initial_clues - visible.sum(axis=1) # (B,)

    # For ten ratios, each observation has 42 entries including the top-two gap.
    width = len(FEATURES)
    observation = np.empty(
        (
            len(visible),
            config.observation_dim,
        ),
        dtype=np.float32,
    ) # (B, 4F + 2)

    # The second block distinguishes hidden ratios from visible z-scores of zero.
    observation[:, :width] = query.values
    observation[:, width:2 * width] = visible

    # Reduce over candidates, not masks: each statistic retains all F ratios.
    observation[:, 2 * width:3 * width] = candidates.mean(axis=1)
    observation[:, SPREAD] = candidates.std(axis=1)

    # The last two entries summarize the lead over the runner-up and the budget.
    observation[:, -2] = similarity[:, 0] - similarity[:, 1]
    observation[:, -1] = remaining
    return observation, order


@final
class DetectiveEnv(Env["NDArray[np.float32]", np.int64]):
    def __init__(
        self,
        cases: "List[Case]",
        config: "InvestigationConfig",
    ):
        super().__init__()

        if not cases:
            raise ValueError(
                "Provide at least one investigation case."
            )

        # An episode keeps the same query and gallery. Only the revealed feature
        # indices and the resulting candidate order change between actions.
        self._cases: "List[Case]" = cases
        self._case: Case = cases[0]
        self._config: "InvestigationConfig" = config
        self._clues: "Tuple[int, ...]" = () # Initial clues, then actions in acquisition order
        self._order: "NDArray[np.intp]" = np.empty(0, dtype=np.intp) # (G,) after reset

        # Standardized ratios and candidate means can be negative. The spread,
        # top-two similarity gap and remaining budget are non-negative.
        width = len(FEATURES)
        high = np.full(
            config.observation_dim,
            np.finfo(np.float32).max,
            dtype=np.float32,
        ) # (4F + 2,), upper bound for each observation entry
        low = -high # (4F + 2,), corresponding lower bounds

        # Visibility is binary. The gap between two cosine scores is at most two.
        low[width:2 * width] = 0
        high[width:2 * width] = 1
        low[3 * width:] = 0
        high[-2] = 2
        high[-1] = config.steps

        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )

        # Action j always refers to FEATURES[j]. Only the mask changes as clues are revealed.
        self.action_space = spaces.Discrete(width)

    @override
    def reset(
        self,
        *,
        seed: "Optional[int]" = None,
        options: "Optional[Dict[str, Tuple[int, ...]]]" = None,
    ):
        _ = super().reset(seed=seed)

        # During evaluation, options={"initial": (0, 1, 2)} gives every policy the
        # same cash, inventory and PPE ratios. These do not count against steps.
        initial = options.get("initial") if options is not None else None
        if initial is None:
            # Sampling without replacement keeps the number of visible ratios fixed.
            indices = self.np_random.permutation(len(FEATURES)) # (F,), shuffled ratio indices
            initial = tuple(indices.item(j) for j in range(self._config.initial_clues))

        if (
            len(initial) != self._config.initial_clues
            or len(set(initial)) != len(initial)
            or any(type(j) is not int or not 0 <= j < len(FEATURES) for j in initial)
        ):
            raise ValueError(
                "Expected distinct initial clue indices matching the configured budget."
            )

        # Evaluation supplies one case so replaying a start cannot switch companies.
        self._case = self._cases[int(self.np_random.integers(len(self._cases)))]
        return self._reveal(tuple(initial))

    def _reveal(self, clues: "Tuple[int, ...]"):
        # Rebuild the mask from feature indices, not from nonzero values. A ratio
        # exactly at the training mean is visible even though its z-score is zero.
        visible = np.zeros(len(FEATURES), dtype=np.bool_) # (F,)
        visible[list(clues)] = True

        # A single mask (1, F) gives one observation (1, 4F + 2) and one ranking (1, G).
        observations, order = observe_case(
            self._case,
            visible[None, :],
            self._config,
        )
        self._order = order.ravel() # (1, G) -> (G,)
        self._clues = clues
        remaining = self._config.steps + self._config.initial_clues - len(clues)

        # Discrete.sample(mask=...) expects int8, with 1 for an available action.
        mask = (~visible).astype(np.int8) # (F,), initially the complement of visibility
        if not remaining:
            # At a budget of five, five more ratios exist but none may be requested.
            mask.fill(0)

        info: "Dict[str, ActionMask]" = {"action_mask": mask}
        return observations.ravel(), info

    @property
    def rank(self):
        # Ground truth is used for reward and evaluation only, never for stopping.
        if not self._clues:
            raise RuntimeError(
                "Reset the investigation first."
            )

        # Locate the single True in the (G,) match mask, then convert to a one-based rank.
        # For order [2, 0, 1] and target 1, we predict gallery index 2 and the match ranks 3rd.
        return int(np.argmax(np.equal(self._order, self._case.target))) + 1

    @property
    def prediction(self):
        if not self._clues:
            raise RuntimeError(
                "Reset the investigation first."
            )

        return int(self._order.item(0))

    @override
    def step(self, action: int | np.int64):
        if (
            not self._clues
            or len(self._clues) == self._config.initial_clues + self._config.steps
        ):
            raise RuntimeError(
                "Reset before starting a new investigation."
            )

        if isinstance(action, bool) or not self.action_space.contains(action):
            raise ValueError(
                f"Invalid clue index: {action!r}."
            )

        # Unmasked Gymnasium samplers can repeat an action. It reveals nothing,
        # earns nothing and does not consume a clue. Evaluation forbids such choices.
        index = int(action)
        if index in self._clues:
            observation, info = self._reveal(self._clues)
            return observation, 0.0, False, False, info

        observation, info = self._reveal((*self._clues, index))

        # Do not disclose a correct guess through reward or termination before
        # the last reveal. Only the final predicted identity earns a point.
        terminated = len(self._clues) == self._config.initial_clues + self._config.steps
        reward = float(terminated and self.prediction == self._case.target)
        return observation, reward, terminated, False, info

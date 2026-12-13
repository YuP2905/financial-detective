from __future__ import annotations
from typing import (
    Dict,
    List,
    Optional,
    Tuple,
    TYPE_CHECKING,
    final,
    override,
)
if TYPE_CHECKING:
    from src.configs import InvestigationConfig
    from src.dataset import FingerprintData

from dataclasses import dataclass
from numpy.typing import NDArray
from gymnasium import (
    Env,
    spaces,
)
import numpy as np

from src.baseline import masked_cosine
from src.dataset import (
    GALLERY_YEAR,
    QueryData,
)
from src.load import FEATURES


@dataclass(
    kw_only=True,
    frozen=True,
    slots=True,
)
class Case:
    # Simulator only. The policy never receives a query row, company code or label.
    query: "NDArray[np.float32]"   # (F,), complete standardized report from the later year
    gallery: "NDArray[np.float32]" # (G, F), one earlier report per company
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
        if not np.isfinite(self.query).all() or not np.isfinite(self.gallery).all():
            raise ValueError(
                "All query and gallery ratios must be finite."
            )


def training_cases(data: "FingerprintData", gallery_seed: int):
    # Keep the historical year fixed within a gallery. Otherwise a negative example
    # could come from a later year than the anonymous report we are investigating.
    by_year: Dict[int, List[int]] = {}
    for row in data.indices("train"):
        year = data.year.item(int(row))
        if year > GALLERY_YEAR:
            raise ValueError(
                f"Training report after {GALLERY_YEAR}: {year}"
            )
        by_year.setdefault(year, []).append(int(row))

    # Shuffle once per historical year. The episode seed can change the initial
    # clues without also changing which company wins a tie in the gallery.
    rng = np.random.default_rng(gallery_seed)
    cases: List[Case] = []
    years = sorted(by_year)

    for i, year in enumerate(years[:-1]):
        rows = np.asarray(by_year[year], dtype=np.intp)
        if len(rows) < 2:
            continue

        rng.shuffle(rows)
        columns = {data.stock_code.item(int(row)): j for j, row in enumerate(rows)}
        if len(columns) != len(rows):
            raise ValueError(
                f"Duplicate company in the {year} training gallery."
            )

        # All queries against this year share one gallery and the same training statistics.
        gallery = (data.ratios[rows] - data.mean) / data.std # (G, F)

        # A company with 2019, 2020 and 2021 reports contributes three cases:
        # 2019 -> 2020, 2019 -> 2021 and 2020 -> 2021 (gallery -> query).
        for later in years[i + 1:]:
            for row in by_year[later]:
                # A company first listed after the gallery year has no correct match.
                column = columns.get(data.stock_code.item(row))
                if column is None:
                    continue

                cases.append(
                    Case(
                        query=(data.ratios[row, :] - data.mean) / data.std,
                        gallery=gallery,
                        target=column,
                    )
                )

    if not cases:
        raise ValueError(
            "No training pairs with a same-year negative candidate."
        )

    return cases


type Observation = NDArray[np.float32]
type ActionMask = NDArray[np.int8]

# For F = 10, the disagreement policy reads positions 30:40. These describe
# variation across historical candidates, not uncertainty in the hidden query.
SPREAD = slice(3 * len(FEATURES), 4 * len(FEATURES))


@final
class DetectiveEnv(Env[NDArray[np.float32], np.int64]):
    def __init__(self, cases: List[Case], config: "InvestigationConfig"):
        super().__init__()

        if not cases:
            raise ValueError(
                "Provide at least one investigation case."
            )

        # An episode keeps the same query and gallery. Only the revealed feature
        # indices and the resulting candidate order change between actions.
        self._cases: List[Case] = cases
        self._case: Case = cases[0]
        self._config: InvestigationConfig = config
        self._clues: Tuple[int, ...] = () # Initial clues followed by actions in acquisition order
        self._order: "NDArray[np.intp]" = np.empty(0, dtype=np.intp) # (G,) after reset

        # Never derive bounds from hidden query values. Only the query and candidate
        # means can be negative. A gap between two cosine scores is at most 2.
        width = len(FEATURES)
        high = np.full(
            4 * width + 2,
            np.finfo(np.float32).max,
            dtype=np.float32,
        )
        low = -high
        # [query | visible | top-K mean | top-K std | margin | remaining], (4F + 2,)
        low[width:2 * width] = 0
        high[width:2 * width] = 1
        low[3 * width:] = 0 # Standard deviations, margin and remaining budget
        high[-2:] = (2, config.steps)

        self.observation_space = spaces.Box(
            low=low,
            high=high,
            dtype=np.float32,
        )

        # Action j always refers to FEATURES[j]. Only the mask changes as clues are bought.
        self.action_space = spaces.Discrete(width)

    @override
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Tuple[int, ...]]] = None,
    ):
        _ = super().reset(seed=seed)

        # During evaluation, options={"initial": (0, 1, 2)} gives every policy the
        # same cash, inventory and PPE ratios. These do not count against steps.
        initial = options.get("initial") if options is not None else None
        if initial is None:
            # Sampling without replacement keeps the number of visible ratios fixed.
            indices = self.np_random.permutation(len(FEATURES))
            initial = tuple(indices.item(j) for j in range(self._config.initial_clues))

        if (
            len(initial) != self._config.initial_clues
            or len(set(initial)) != len(initial)
            or any(type(j) is not int or not 0 <= j < len(FEATURES) for j in initial)
        ):
            raise ValueError(
                "Expected distinct initial clue indices matching the configured budget."
            )

        # Training samples year pairs uniformly, not companies. Evaluation supplies
        # just one case so that replaying a start cannot switch the target company.
        self._case = self._cases[int(self.np_random.integers(len(self._cases)))]
        return self._reveal(tuple(initial))

    def _scores(self, visible: "NDArray[np.bool_]"):
        # Broadcast one complete query (F,) across B masks. A step uses B = 1;
        # evidence() scores the full visible set and all leave-one-out masks together.
        query = QueryData(
            values=np.where(visible, self._case.query, np.float32(0)), # (B, F)
            visible=visible,
        )

        # Each mask restricts both the dot product and the two vector norms.
        return masked_cosine(query, self._case.gallery) # (B, F) vs (G, F) -> (B, G)

    def _reveal(self, clues: Tuple[int, ...]):
        # Rebuild the mask from feature indices, not from nonzero values. A ratio
        # exactly at the training mean is visible even though its z-score is zero.
        visible = np.zeros(len(FEATURES), dtype=np.bool_)
        visible[list(clues)] = True

        scores = self._scores(visible[None, :]).ravel() # (1, G) -> (G,)
        if not np.isfinite(scores).all():
            raise ValueError(
                "Non-finite candidate scores."
            )

        # As in static retrieval, tied scores retain the seeded gallery order.
        self._order = np.argsort(-scores, kind="stable") # (G,), best gallery index first
        self._clues = clues

        # Re-rank all G reports at every step. Top K limits the summary only;
        # a company outside the previous top K can still become the new winner.
        candidates = self._case.gallery[self._order[:self._config.top_k]] # (min(K, G), F)
        first, second = self._order.item(0), self._order.item(1)

        # A large margin means the two leaders are far apart, not that the first is correct.
        margin = scores.item(first) - scores.item(second)
        remaining = self._config.steps + self._config.initial_clues - len(clues)

        # Reduce over companies, not features. The policy gets F means and F spreads
        # regardless of how many companies qualify for a given gallery year.
        observation = np.concatenate(
            (
                np.where(visible, self._case.query, np.float32(0)), # (F,), masked query
                visible.astype(np.float32),                         # (F,), distinguishes real zeros
                candidates.mean(axis=0),                            # (K, F) -> (F,)
                candidates.std(axis=0),                             # (K, F) -> (F,)
                np.asarray([margin, remaining], dtype=np.float32),   # (2,)
            )
        ) # (4F + 2,)

        # Discrete.sample(mask=...) expects int8, with 1 for an available action.
        mask = (~visible).astype(np.int8)
        if not remaining:
            # At a budget of five, five more ratios exist but none may be requested.
            mask.fill(0)

        info: Dict[str, ActionMask] = {"action_mask": mask}
        return observation, info

    @property
    def rank(self):
        # Ground truth is used for reward and evaluation only, never for stopping.
        if not self._clues:
            raise RuntimeError(
                "Reset the investigation first."
            )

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
        if not self._clues or len(self._clues) == self._config.initial_clues + self._config.steps:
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

        # Save RR before _reveal replaces the ranking. Moving from 6th to 2nd earns
        # 1/2 - 1/6. With gamma=1 the episode return is final RR minus initial RR.
        before = 1.0 / self.rank
        observation, info = self._reveal((*self._clues, index))
        reward = 1.0 / self.rank - before

        # Never stop on a correct guess: doing so would disclose the target. Running
        # out of clues ends the task itself (terminated), not a time limit (truncated).
        terminated = len(self._clues) == self._config.initial_clues + self._config.steps
        return observation, reward, terminated, False, info

    def evidence(self):
        if not self._clues:
            raise RuntimeError(
                "Reset before explaining a prediction."
            )

        # Row 0 keeps all observed clues. If the third entry in _clues is feature 9,
        # the corresponding omission is at row 3, column 9, not on the diagonal.
        masks = np.zeros(
            (len(self._clues) + 1, len(FEATURES)),
            dtype=np.bool_,
        )
        masks[:, list(self._clues)] = True
        for i, clue in enumerate(self._clues, start=1):
            masks[i, clue] = False

        # Hold the predicted identity fixed even when removing a clue changes the winner.
        scores = self._scores(masks) # (1 + observed, G)
        winner = scores[:, self.prediction].copy() # (1 + observed,), before exclusion
        scores[:, self.prediction] = -np.inf # Find the strongest rival under each mask
        margin = winner - scores.max(axis=1) # (1 + observed,)

        # Positive: removing the clue weakens the prediction. Negative: the original
        # winner leads by more without it. Neither calculation needs the true identity.
        return {
            FEATURES[clue]: float(margin.item(0) - margin.item(i))
            for i, clue in enumerate(self._clues, start=1)
        }

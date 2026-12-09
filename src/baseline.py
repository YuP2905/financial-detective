from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from src.dataset import QueryData

import numpy as np


def masked_cosine(
    query: "QueryData",
    gallery: "NDArray[np.float32]",
):
    # Q query rows, F financial ratios, G candidate firms. Each query can have
    # a different mask. Zeroing hidden values removes them from every dot product.
    values = np.where(
        query.visible,
        query.values,
        0.0,
    ).astype(np.float64)  # (Q, F)
    candidates = gallery.astype(np.float64)  # (G, F)
    dot = values @ candidates.T  # (Q, F) @ (F, G) -> (Q, G)

    # Both norms must use the same visible ratios. Multiply the mask by squared
    # fingerprints to obtain a norm per query and firm without a (Q, G, F) copy.
    query_sq = np.square(values).sum(axis=1, keepdims=True)  # (Q, 1)
    gallery_sq = query.visible @ np.square(candidates).T  # (Q, G)
    norm = np.sqrt(query_sq * gallery_sq)  # (Q, G)

    # A zero vector has no direction. Give it a score of 0, not NaN.
    scores = np.zeros_like(dot)  # (Q, G), column j scores gallery row j
    _ = np.divide(
        dot,
        norm,
        out=scores,
        where=norm > 0,
    )
    return scores

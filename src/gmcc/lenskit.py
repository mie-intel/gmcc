"""GMCC integration for LensKit (optional ``gmcc[lenskit]`` extra).

This module is the *only* place in the package that imports :mod:`lenskit`.
It is deliberately **not** re-exported from :mod:`gmcc`, so ``import gmcc``
never pulls in ``lenskit`` or ``torch``; import it explicitly::

    from gmcc.lenskit import GMCCItemKNNScorer

It provides an item-based k-NN scorer that follows LensKit's public component
API (:class:`lenskit.pipeline.Component`, :class:`lenskit.training.Trainable`,
a Pydantic config) while using Global Mean-Centered Correlation for item-item
similarity and a global-mean-centered weighted average for prediction.

See :func:`gmcc.pairwise_gmcc` for the similarity and the paper cited in the
package README for the definition.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from lenskit.data import Dataset, ItemList, Vocabulary
from lenskit.pipeline import Component
from lenskit.training import Trainable, TrainingOptions
from pydantic import AliasChoices, BaseModel, Field, PositiveInt

import gmcc

__all__ = ["GMCCItemKNNConfig", "GMCCItemKNNScorer"]


class GMCCItemKNNConfig(BaseModel, extra="forbid"):
    """Configuration for :class:`GMCCItemKNNScorer`."""

    max_nbrs: PositiveInt = Field(
        20, validation_alias=AliasChoices("max_nbrs", "nnbrs", "k")
    )
    """Maximum number of neighbours used to score each item."""

    min_nbrs: PositiveInt = 1
    """Minimum neighbours required to score an item; otherwise the score is NaN."""

    min_sim: float = 1.0e-6
    """A neighbour is kept only when its similarity is at least this value.

    GMCC similarities span ``[-1, 1]``; the positive default keeps only
    positively-correlated neighbours, as in LensKit's item-item scorer.
    """

    save_nbrs: PositiveInt | None = None
    """Neighbours stored per item in the trained model (``None`` keeps all)."""

    min_co_observations: PositiveInt = 1
    """Minimum co-observed attributes for a pair; passed to ``pairwise_gmcc``."""

    feedback: Literal["explicit", "implicit"] = "explicit"
    """Feedback mode. Only ``"explicit"`` is supported for now."""

    @property
    def explicit(self) -> bool:
        """Whether this configuration is in explicit-feedback mode."""
        return self.feedback == "explicit"


class GMCCItemKNNScorer(Component[ItemList], Trainable):
    """Item-based k-NN scorer using Global Mean-Centered Correlation.

    Similarity is the GMCC item-item matrix (:func:`gmcc.pairwise_gmcc`):
    centring on a single global mean ``mu`` and a co-observed (``I_uv``)
    denominator, rather than LensKit's per-item-mean, full-vector cosine.
    Prediction is the standard item-k-NN weighted average, centred on ``mu``::

        r_hat(u, i) = mu + sum_j s(i, j) (r_uj - mu) / sum_j |s(i, j)|

    over the user's rated items ``j`` that are neighbours of ``i``.

    Explicit feedback only. The trained similarity matrix is dense
    (``n_items x n_items``), so memory grows with the square of the catalogue;
    this is intended for research-scale catalogues (e.g. MovieLens).

    Stability:
        Experimental
    """

    config: GMCCItemKNNConfig

    items: Vocabulary
    "Vocabulary of item IDs, in the row/column order of :attr:`sim_`."
    global_mean_: float
    "Global mean mu over the observed training ratings."
    sim_: np.ndarray
    "Dense item-item GMCC similarity matrix (float64), thresholded and pruned."

    def is_trained(self) -> bool:
        return hasattr(self, "sim_")

    def train(self, data: Dataset, options: TrainingOptions = TrainingOptions()) -> None:
        if not self.config.explicit:
            raise NotImplementedError("implicit feedback is not supported")

        # item x user matrix: rows = items (entities), cols = users (observations).
        # The column order of the user x item matrix is data.items, so after the
        # transpose row i corresponds to data.items index i.
        rmat = data.interactions().matrix().scipy("rating", layout="csr")
        item_user = rmat.T.tocsr()

        mu = gmcc.global_mean(item_user)
        sim = gmcc.pairwise_gmcc(
            item_user,
            global_mean=mu,
            min_co_observations=self.config.min_co_observations,
            zero_diagonal=True,
        )
        sim = np.nan_to_num(np.asarray(sim, dtype=np.float64), nan=0.0)
        sim[sim < self.config.min_sim] = 0.0

        save_nbrs = self.config.save_nbrs
        if save_nbrs is not None and save_nbrs < sim.shape[1]:
            # keep the top `save_nbrs` entries per row, zero the rest.
            cut = sim.shape[1] - save_nbrs
            drop = np.argpartition(sim, cut - 1, axis=1)[:, :cut]
            np.put_along_axis(sim, drop, 0.0, axis=1)

        self.items = data.items
        self.global_mean_ = float(mu)
        self.sim_ = sim

    def __call__(self, query: object, items: ItemList) -> ItemList:  # noqa: D102
        raise NotImplementedError

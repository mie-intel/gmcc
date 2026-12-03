"""Benchmark-only diagnostic variants of the GMCC scorer.

Not part of the ``gmcc`` package and not a proposed API. The packaged
:class:`gmcc.lenskit.GMCCItemKNNScorer` differs from LensKit's stock
:class:`~lenskit.knn.ItemKNNScorer` only in the item-item similarity; both
predict with the item-mean-centred weighted average::

    r_hat(u, i) = m_i + sum_j s(i, j) (r_uj - m_j) / sum_j |s(i, j)|

The variants below each change one thing relative to it:

* :class:`GMCCSimGlobalMeanPred` keeps the GMCC similarity but centres the
  *prediction* on the global mean ``mu`` instead of item means. This was the
  packaged scorer's behaviour before gmcc 0.1.0 shipped; it is kept to show
  why it was changed.
* :class:`GlobalCosItemMeanPred` replaces GMCC with a global-mean-centred
  cosine over *full* vectors: what a minimal ``center="global"`` switch in
  LensKit's item-kNN would compute.
"""

from __future__ import annotations

import numpy as np
from lenskit.data import Dataset, ItemList, QueryInput
from lenskit.training import TrainingOptions

from gmcc.lenskit import GMCCItemKNNScorer


class GMCCSimGlobalMeanPred(GMCCItemKNNScorer):
    """GMCC similarity, prediction centred on ``mu``. Diagnostic only.

    ``r_hat(u, i) = mu + sum_j s(i, j) (r_uj - mu) / sum_j |s(i, j)|``
    """

    def __call__(self, query: QueryInput, items: ItemList) -> ItemList:
        saved = self.item_means_
        # Item-mean centring with every mean equal to mu is mu centring.
        self.item_means_ = np.full_like(saved, self.global_mean_)
        try:
            return super().__call__(query, items)
        finally:
            self.item_means_ = saved


class GlobalCosItemMeanPred(GMCCItemKNNScorer):
    """Global-mean-centred *full-vector* cosine, item-mean prediction.

    Subtract ``mu`` from the stored ratings, then take cosine over full item
    vectors (unrated entries contribute 0 to the norms), as stock does with
    item means. This is **not** GMCC: GMCC's denominator uses only
    co-observed users (``I_uv``). Diagnostic only.
    """

    def train(
        self,
        data: Dataset,
        options: TrainingOptions = TrainingOptions(),  # noqa: B008
    ) -> None:
        super().train(data, options)  # sets items, global_mean_, item_means_
        x = data.interactions().matrix().scipy("rating", layout="csr")
        x = x.tocsc().astype(np.float64)
        x.data -= self.global_mean_
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        sim = (x.T @ x).toarray() / np.outer(norms, norms)
        np.fill_diagonal(sim, 0.0)
        sim = np.clip(sim, -1.0, 1.0)
        sim[sim < self.config.min_sim] = 0.0
        self.sim_ = sim

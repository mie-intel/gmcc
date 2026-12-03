"""Benchmark-only diagnostic variant of the GMCC scorer.

Not part of the ``gmcc`` package and not a proposed API: it exists to separate
the two things :class:`gmcc.lenskit.GMCCItemKNNScorer` changes relative to
LensKit's stock :class:`~lenskit.knn.ItemKNNScorer`:

1. the item-item **similarity** (GMCC instead of item-mean-centred cosine), and
2. the **prediction baseline** (global mean ``mu`` instead of per-item means).

:class:`GMCCSimItemMeanPred` keeps (1) — the similarity matrix is exactly the
one ``GMCCItemKNNScorer.train`` builds — but scores with stock item-kNN's
item-mean-centred weighted average::

    r_hat(u, i) = m_i + sum_j s(i, j) (r_uj - m_j) / sum_j |s(i, j)|

so comparing it with ``itemknn`` isolates the similarity measure.
"""

from __future__ import annotations

import numpy as np
from lenskit.data import Dataset, ItemList, QueryInput, RecQuery
from lenskit.training import TrainingOptions

from gmcc.lenskit import GMCCItemKNNScorer


class GMCCSimItemMeanPred(GMCCItemKNNScorer):
    """GMCC similarity, stock (item-mean) prediction. Diagnostic only."""

    item_means_: np.ndarray

    def train(
        self,
        data: Dataset,
        options: TrainingOptions = TrainingOptions(),  # noqa: B008
    ) -> None:
        super().train(data, options)
        rmat = data.interactions().matrix().scipy("rating", layout="csr").tocsc()
        counts = np.diff(rmat.indptr)
        sums = np.asarray(rmat.sum(axis=0)).ravel()
        means = np.zeros(len(counts), dtype=np.float64)
        np.divide(sums, counts, out=means, where=counts > 0)
        self.item_means_ = means

    def __call__(self, query: QueryInput, items: ItemList) -> ItemList:
        query = RecQuery.create(query)
        n = len(items)
        scores = np.full(n, np.nan, dtype=np.float64)

        ratings = query.query_items
        if ratings is None or len(ratings) == 0:
            return ItemList(items, scores=scores)
        ri_nums = ratings.numbers(vocabulary=self.items, missing="negative")
        ri_vals = ratings.field("rating", "numpy")
        if ri_vals is None:
            return ItemList(items, scores=scores)
        valid = ri_nums >= 0
        ri_nums = ri_nums[valid]
        if ri_nums.size == 0:
            return ItemList(items, scores=scores)
        ri_centered = ri_vals[valid].astype(np.float64) - self.item_means_[ri_nums]

        ti_nums = items.numbers(vocabulary=self.items, missing="negative")
        max_nbrs = self.config.max_nbrs
        for idx in range(n):
            t = ti_nums[idx]
            if t < 0:
                continue
            sims = self.sim_[t, ri_nums]
            nz = sims != 0.0
            s_nz = sims[nz]
            if s_nz.size < self.config.min_nbrs:
                continue
            r_nz = ri_centered[nz]
            if s_nz.size > max_nbrs:
                top = np.argpartition(s_nz, s_nz.size - max_nbrs)[-max_nbrs:]
                s_nz, r_nz = s_nz[top], r_nz[top]
            scores[idx] = self.item_means_[t] + float(
                (s_nz * r_nz).sum() / np.abs(s_nz).sum()
            )
        return ItemList(items, scores=scores)

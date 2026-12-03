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

from pydantic import AliasChoices, BaseModel, Field, PositiveInt

__all__ = ["GMCCItemKNNConfig"]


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

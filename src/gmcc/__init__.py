"""Global Mean-Centered Correlation (GMCC).

A variance-reduced, parameter-free similarity measure for sparse, partially
observed data. GMCC replaces Pearson's per-entity *local* mean centering with a
single population-level *global* mean ``mu`` estimated once over all observed
values. For two profiles over their co-observed attributes :math:`I_{uv}`
(Eq. 6 of the paper):

.. math::

    \\mathrm{GMCC}(x, y) =
    \\frac{\\sum_{i \\in I_{uv}} (x_i - \\mu)(y_i - \\mu)}
         {\\sqrt{\\sum_{i \\in I_{uv}} (x_i - \\mu)^2}\\;
          \\sqrt{\\sum_{i \\in I_{uv}} (y_i - \\mu)^2}}

where :math:`\\mu = \\frac{1}{N}\\sum_k z_k` over all ``N`` observed values
(Eq. 7).

Reference
---------
Wiyono, S., Adji, T. B., Nugroho, H. A., & Wibirama, S. (2026). Global
mean-centered correlation: A variance-reduced and theoretically grounded
similarity measure for sparse data environments. *Information Sciences*, 749,
123502. https://doi.org/10.1016/j.ins.2026.123502

Observed vs unobserved
----------------------
By convention here, **rows are entities and columns are observations**
(as in :func:`numpy.corrcoef`). An entry is *unobserved* when it is masked out
or ``NaN``; every other entry -- including an explicit ``0`` -- is an observed
value. For a SciPy sparse matrix the stored entries are the observed ones, so a
stored zero is an observed zero. GMCC never guesses: pass a ``mask`` (dense) or
rely on ``NaN`` / sparse structure to say what is missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._core import global_mean_core as _global_mean_core
from ._core import pair_core as _pair_core
from ._core import pairwise_core as _pairwise_core
from ._validation import (
    as_matrix_and_mask as _as_matrix_and_mask,
)
from ._validation import (
    as_vector_and_mask as _as_vector_and_mask,
)
from ._validation import (
    is_sparse as _is_sparse,
)

__version__ = "0.1.0"

__all__ = ["global_mean", "pairwise_gmcc", "gmcc", "__version__"]


def global_mean(X: Any, *, mask: np.ndarray | None = None) -> float:
    """Compute the global mean ``mu`` over all observed values (Eq. 7).

    Compute it **once** over the dataset (in a predictive setting, over the
    training split only) and reuse it for every similarity call.

    Parameters
    ----------
    X : array-like or scipy.sparse matrix
        Observed values of any real-valued quantity. Any shape; it is
        flattened before averaging. ``NaN`` marks unobserved positions and is
        ignored. For sparse ``X`` the stored entries are the observed ones.
    mask : ndarray of bool, optional
        ``True`` marks observed entries (dense ``X`` only). Combined with the
        non-``NaN`` positions.

    Returns
    -------
    float
        The global mean ``mu``.

    Raises
    ------
    ValueError
        If no value is observed.

    Examples
    --------
    >>> import numpy as np
    >>> R = np.array([[1.0, 1.0, 1.0],
    ...               [5.0, 5.0, 5.0],
    ...               [1.0, 2.0, 3.0],
    ...               [3.0, 4.0, 5.0]])
    >>> float(global_mean(R))
    3.0
    >>> float(global_mean([5.0, np.nan, 1.0]))
    3.0
    """
    if _is_sparse(X):
        if mask is not None:
            raise ValueError(
                "pass a mask only with a dense array; the stored entries of a "
                "sparse matrix already define what is observed."
            )
        values, observed = _as_matrix_and_mask(X, None, name="X")
        obs = values[observed]
    else:
        arr = np.asarray(X, dtype=np.float64)
        observed = ~np.isnan(arr)
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            if mask_arr.shape != arr.shape:
                raise ValueError(
                    f"mask shape {mask_arr.shape} does not match X shape {arr.shape}."
                )
            observed &= mask_arr
        obs = arr[observed]
    if obs.size == 0:
        raise ValueError("No observed values: cannot compute the global mean.")
    return float(obs.mean())


def pairwise_gmcc(
    X: Any,
    Y: Any | None = None,
    *,
    mask: np.ndarray | None = None,
    y_mask: np.ndarray | None = None,
    global_mean: float | None = None,
    zero_diagonal: bool = False,
    min_co_observations: int = 1,
) -> np.ndarray:
    """Pairwise GMCC between the rows of ``X`` (and ``Y`` if given).

    Rows are entities, columns are observations. The global mean is computed
    once and reused across every pair (Section 3.4 of the paper).

    Parameters
    ----------
    X : array-like or scipy.sparse matrix, shape (n_x, n_attributes)
    Y : array-like or scipy.sparse matrix, shape (n_y, n_attributes), optional
        When omitted, the full ``(n_x, n_x)`` self-similarity matrix of ``X`` is
        returned.
    mask, y_mask : ndarray of bool, optional
        Observed-entry masks for ``X`` and ``Y`` (dense input only).
    global_mean : float, optional
        The global mean ``mu``. Computed from the observed entries of the input
        when omitted; pass a precomputed value (e.g. from the training split)
        to reuse it.
    zero_diagonal : bool, default False
        When ``True`` and ``Y`` is omitted, set the diagonal of the returned
        self-similarity matrix to ``0.0`` instead of the self-similarity value.
    min_co_observations : int, default 1
        A pair sharing fewer than this many observed attributes is set to
        ``NaN``. Raising it is a common safeguard under heavy sparsity.

    Returns
    -------
    ndarray of float64, shape (n_x, n_y)
        Symmetric when ``Y`` is omitted. Undefined pairs hold ``NaN``.

    Examples
    --------
    >>> import numpy as np
    >>> R = np.array([[1.0, 1.0, 1.0],
    ...               [5.0, 5.0, 5.0],
    ...               [1.0, 2.0, 3.0],
    ...               [3.0, 4.0, 5.0]])
    >>> S = pairwise_gmcc(R)
    >>> round(float(S[0, 1]), 3)
    -1.0
    >>> round(float(S[2, 3]), 3)
    -0.2
    """
    if min_co_observations < 1:
        raise ValueError("min_co_observations must be at least 1.")

    values_x, observed_x = _as_matrix_and_mask(X, mask, name="X")

    if Y is None:
        if y_mask is not None:
            raise ValueError("y_mask was given without Y.")
        values_y = None
        observed_y = None
    else:
        values_y, observed_y = _as_matrix_and_mask(Y, y_mask, name="Y")

    if global_mean is None:
        if values_y is None:
            mu = _global_mean_core(values_x, observed_x)
        else:
            assert observed_y is not None
            pooled = np.concatenate([values_x[observed_x], values_y[observed_y]])
            if pooled.size == 0:
                raise ValueError(
                    "No observed values in X or Y: cannot compute the global mean."
                )
            mu = float(pooled.mean())
    else:
        mu = float(global_mean)

    return _pairwise_core(
        values_x,
        observed_x,
        mu,
        values_y=values_y,
        observed_y=observed_y,
        min_co_observations=min_co_observations,
        zero_diagonal=zero_diagonal,
    )


def gmcc(
    a: Any,
    b: Any,
    *,
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
    global_mean: float | None = None,
    min_co_observations: int = 1,
) -> float:
    """GMCC between two profiles over their co-observed attributes (Eq. 6).

    Parameters
    ----------
    a, b : array-like or scipy.sparse row/column
        Value vectors of equal length. ``NaN`` marks unobserved positions.
    mask_a, mask_b : ndarray of bool, optional
        Observed-entry masks (dense input only).
    global_mean : float, optional
        The global mean ``mu``. It is a property of the dataset, not of this
        pair; pass the dataset-level value. Computed from the observed values
        of ``a`` and ``b`` when omitted.
    min_co_observations : int, default 1
        Return ``NaN`` when ``a`` and ``b`` share fewer than this many observed
        attributes.

    Returns
    -------
    float
        Similarity in ``[-1, 1]``, or ``NaN`` when undefined (a centred vector
        collapses to the origin, or too few co-observations).

    Examples
    --------
    >>> round(gmcc([1, 1, 1], [5, 5, 5], global_mean=3.0), 3)
    -1.0
    >>> round(gmcc([1, 2, 3], [3, 4, 5], global_mean=3.0), 3)
    -0.2
    >>> import numpy as np
    >>> gmcc([3, 3, 3], [1, 2, 3], global_mean=3.0)
    nan
    """
    if min_co_observations < 1:
        raise ValueError("min_co_observations must be at least 1.")

    values_a, observed_a = _as_vector_and_mask(a, mask_a, name="a")
    values_b, observed_b = _as_vector_and_mask(b, mask_b, name="b")

    if global_mean is None:
        pooled = np.concatenate([values_a[observed_a], values_b[observed_b]])
        if pooled.size == 0:
            raise ValueError(
                "No observed values in a or b: cannot compute the global mean."
            )
        mu = float(pooled.mean())
    else:
        mu = float(global_mean)

    return _pair_core(
        values_a,
        observed_a,
        values_b,
        observed_b,
        mu,
        min_co_observations=min_co_observations,
    )

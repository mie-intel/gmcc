"""Input validation and normalisation helpers for :mod:`gmcc`.

These helpers turn the public API's accepted inputs -- dense arrays with an
optional boolean mask, ``NaN``-marked arrays, or SciPy sparse matrices -- into a
single internal representation used by :mod:`gmcc._core`:

* a dense ``float64`` value array, and
* a boolean ``observed`` mask (``True`` where the entry is observed).

An entry is treated as *unobserved* when it is masked out, or when it is
``NaN``. For sparse input the stored entries are the observed ones (an
explicitly stored zero is an observed zero), matching the convention documented
in the README and CLAUDE.md section 4.1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from scipy import sparse as _sparse

__all__ = [
    "is_sparse",
    "as_matrix_and_mask",
    "as_vector_and_mask",
]


def is_sparse(x: Any) -> bool:
    """Return ``True`` when ``x`` is a SciPy sparse matrix/array, without
    importing SciPy unless it is already present."""
    mod = type(x).__module__
    return mod.startswith("scipy.sparse")


def _sparse_to_dense_and_mask(x: Any) -> tuple[np.ndarray, np.ndarray]:
    """Densify a 2-D SciPy sparse matrix and derive its observed mask from the
    stored structure (stored entries are observed, including stored zeros)."""
    from scipy import sparse  # local import: optional dependency path

    sp: _sparse.spmatrix = sparse.csr_matrix(x)
    sp.sort_indices()
    values = np.asarray(sp.todense(), dtype=np.float64)
    # Observed mask from the sparsity *structure*, not from value != 0, so that
    # an explicitly stored zero counts as observed.
    ones = sparse.csr_matrix(
        (np.ones_like(sp.data, dtype=np.float64), sp.indices, sp.indptr),
        shape=sp.shape,
    )
    observed = np.asarray(ones.todense(), dtype=np.float64) > 0.0
    # A stored NaN is still unobserved.
    observed &= ~np.isnan(values)
    values = np.where(observed, values, 0.0)
    return values, observed


def as_matrix_and_mask(
    x: Any,
    mask: np.ndarray | None,
    *,
    name: str = "X",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a 2-D input to ``(values, observed)``.

    Parameters
    ----------
    x : array-like or scipy.sparse matrix, shape (n_entities, n_attributes)
    mask : ndarray of bool, optional
        ``True`` marks observed entries. Only valid for dense ``x``; passing a
        mask together with sparse ``x`` is rejected.
    name : str
        Used in error messages.

    Returns
    -------
    values : ndarray of float64, shape (n_entities, n_attributes)
        Unobserved positions are set to ``0.0``.
    observed : ndarray of bool, same shape
    """
    if is_sparse(x):
        if mask is not None:
            raise ValueError(
                f"{name}: pass a mask only with a dense array; the stored "
                "entries of a sparse matrix already define what is observed."
            )
        values, observed = _sparse_to_dense_and_mask(x)
        if values.ndim != 2:  # pragma: no cover - SciPy sparse is always 2-D
            raise ValueError(f"{name} must be 2-dimensional.")
        return values, observed

    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(
            f"{name} must be 2-dimensional; got {values.ndim} dimension(s)."
        )

    observed = ~np.isnan(values)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != values.shape:
            raise ValueError(
                f"mask shape {mask_arr.shape} does not match {name} shape "
                f"{values.shape}."
            )
        observed &= mask_arr
    values = np.where(observed, values, 0.0)
    return values, observed


def as_vector_and_mask(
    x: Any,
    mask: np.ndarray | None,
    *,
    name: str = "a",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a 1-D input to ``(values, observed)``; see
    :func:`as_matrix_and_mask`."""
    if is_sparse(x):
        values2d, observed2d = _sparse_to_dense_and_mask(x)
        if 1 not in values2d.shape:
            raise ValueError(f"{name}: sparse input must be a single row or column.")
        return values2d.ravel(), observed2d.ravel()

    values = np.asarray(x, dtype=np.float64).ravel()
    observed = ~np.isnan(values)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool).ravel()
        if mask_arr.shape != values.shape:
            raise ValueError(
                f"mask_{name} length {mask_arr.size} does not match {name} "
                f"length {values.size}."
            )
        observed &= mask_arr
    values = np.where(observed, values, 0.0)
    return values, observed

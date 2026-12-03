"""SciPy sparse input: stored entries are observed (a stored zero is an
observed zero); implicit zeros are missing."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

import gmcc


def test_sparse_matches_dense_with_nan() -> None:
    # Dense with NaN marking the *implicit* (unstored) positions.
    dense_nan = np.array(
        [
            [1.0, np.nan, 2.0, np.nan],
            [5.0, 5.0, np.nan, 2.0],
            [np.nan, 1.0, 3.0, 4.0],
        ]
    )
    # The same data as a sparse matrix: store exactly the observed entries.
    rows, cols = np.where(~np.isnan(dense_nan))
    data = dense_nan[rows, cols]
    sp = sparse.csr_matrix((data, (rows, cols)), shape=dense_nan.shape)

    mu = gmcc.global_mean(dense_nan)
    expected = gmcc.pairwise_gmcc(dense_nan, global_mean=mu)
    got = gmcc.pairwise_gmcc(sp, global_mean=mu)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_stored_zero_is_observed() -> None:
    # Explicitly store a zero; it must count as an observed value, not missing.
    dense = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    # Simulate an *unstored* zero at (0,0): csr_matrix(dense) drops zeros.
    sp = sparse.csr_matrix(dense)
    sp.eliminate_zeros()
    sp_with_zero = sparse.csr_matrix(
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            (np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 2, 0, 1, 2])),
        ),
        shape=(2, 3),
    )

    mu = 3.0
    # With the zero stored (observed), equals the dense computation.
    full = gmcc.pairwise_gmcc(dense, global_mean=mu)
    got_stored = gmcc.pairwise_gmcc(sp_with_zero, global_mean=mu)
    np.testing.assert_allclose(got_stored, full, rtol=1e-9, atol=1e-12, equal_nan=True)

    # With the zero dropped (unstored == missing), the (0,0) column no longer
    # co-observes, so the result differs.
    got_dropped = gmcc.pairwise_gmcc(sp, global_mean=mu)
    assert not np.allclose(got_dropped, full, equal_nan=True)


def test_sparse_global_mean_counts_stored_zeros() -> None:
    sp = sparse.csr_matrix(
        (np.array([0.0, 2.0, 4.0]), (np.array([0, 0, 1]), np.array([0, 1, 0]))),
        shape=(2, 2),
    )
    # observed values are {0, 2, 4} -> mean 2.0
    assert gmcc.global_mean(sp) == pytest.approx(2.0)


def test_mask_with_sparse_is_rejected() -> None:
    sp = sparse.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(sp, mask=np.array([[True, False], [True, True]]))

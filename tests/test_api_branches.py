"""Cover the public-API and validation branches not reached elsewhere."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

import gmcc


def test_global_mean_with_valid_mask() -> None:
    X = np.array([[1.0, 99.0], [5.0, 99.0]])
    mask = np.array([[True, False], [True, False]])
    assert gmcc.global_mean(X, mask=mask) == pytest.approx(3.0)


def test_global_mean_mask_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        gmcc.global_mean(np.array([[1.0, 2.0]]), mask=np.array([True]))


def test_global_mean_sparse_with_mask_rejected() -> None:
    sp = sparse.csr_matrix(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        gmcc.global_mean(sp, mask=np.array([[True, True]]))


def test_global_mean_sparse_path() -> None:
    sp = sparse.csr_matrix(np.array([[1.0, 0.0], [5.0, 0.0]]))
    # stored entries: 1 and 5 (the zeros are not stored) -> mean 3.0
    assert gmcc.global_mean(sp) == pytest.approx(3.0)


def test_pairwise_min_co_observations_must_be_positive() -> None:
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(np.array([[1.0, 2.0]]), min_co_observations=0)


def test_pairwise_cross_derives_pooled_mu() -> None:
    # global_mean=None with Y given pools observed values of X and Y.
    X = np.array([[1.0, 5.0]])
    Y = np.array([[3.0, 3.0]])
    pooled_mu = np.concatenate([X.ravel(), Y.ravel()]).mean()  # 3.0
    got = gmcc.pairwise_gmcc(X, Y)
    expected = gmcc.pairwise_gmcc(X, Y, global_mean=float(pooled_mu))
    np.testing.assert_allclose(got, expected, equal_nan=True)


def test_pairwise_all_missing_raises() -> None:
    allnan = np.full((2, 3), np.nan)
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(allnan)


def test_pairwise_cross_all_missing_raises() -> None:
    allnan = np.full((2, 3), np.nan)
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(allnan, allnan)


def test_cross_mismatched_columns_raise() -> None:
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(
            np.array([[1.0, 2.0, 3.0]]), np.array([[1.0, 2.0]]), global_mean=1.0
        )


def test_gmcc_sparse_row_input() -> None:
    a = sparse.csr_matrix(np.array([[1.0, 1.0, 1.0]]))
    b = sparse.csr_matrix(np.array([[5.0, 5.0, 5.0]]))
    assert gmcc.gmcc(a, b, global_mean=3.0) == pytest.approx(-1.0)


def test_gmcc_derives_pooled_mu_when_none() -> None:
    # mu pooled over observed values of a and b: {1,1,1,5,5,5} -> 3.0
    got = gmcc.gmcc([1.0, 1.0, 1.0], [5.0, 5.0, 5.0])
    assert got == pytest.approx(-1.0)


def test_gmcc_all_missing_raises() -> None:
    with pytest.raises(ValueError):
        gmcc.gmcc([np.nan, np.nan], [np.nan, np.nan])


def test_pairwise_dense_mask_is_applied() -> None:
    X = np.array([[1.0, 1.0, 9.0], [5.0, 5.0, -9.0]])
    mask = np.array([[True, True, False], [True, True, False]])
    s = gmcc.pairwise_gmcc(X, mask=mask, global_mean=3.0)
    assert s[0, 1] == pytest.approx(-1.0)


def test_gmcc_sparse_non_vector_rejected() -> None:
    sp = sparse.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError):
        gmcc.gmcc(sp, sp, global_mean=1.0)


def test_gmcc_vector_mask_length_mismatch() -> None:
    with pytest.raises(ValueError):
        gmcc.gmcc([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], mask_a=np.array([True, False]))

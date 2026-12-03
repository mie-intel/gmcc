"""The vectorized core must equal the loop-based reference on random data,
dense and sparse, for the full pairwise matrix."""

from __future__ import annotations

import numpy as np
import pytest

import gmcc
from gmcc import _reference as ref


def _reference_matrix(matrix: np.ndarray, mu: float) -> np.ndarray:
    return ref.gmcc_similarity_matrix(matrix, mu=mu)


@pytest.mark.parametrize("seed", range(10))
def test_core_equals_reference_dense(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 10)), int(rng.integers(2, 12))
    matrix = rng.uniform(-3, 3, size=(n, m))
    mu = float(matrix.mean())
    got = gmcc.pairwise_gmcc(matrix, global_mean=mu)
    expected = _reference_matrix(matrix, mu)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("sparsity", [0.3, 0.6, 0.9, 0.97])
def test_core_equals_reference_with_missing(sparsity: float) -> None:
    rng = np.random.default_rng(int(sparsity * 100))
    matrix = rng.uniform(1, 5, size=(14, 18))
    matrix[rng.random(matrix.shape) < sparsity] = np.nan
    # pooled mu over observed
    observed = matrix[~np.isnan(matrix)]
    if observed.size == 0:
        pytest.skip("degenerate draw")
    mu = float(observed.mean())
    got = gmcc.pairwise_gmcc(matrix, global_mean=mu)
    expected = _reference_matrix(matrix, mu)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_cross_matrix_against_reference() -> None:
    rng = np.random.default_rng(3)
    X = rng.uniform(1, 5, size=(4, 9))
    Y = rng.uniform(1, 5, size=(6, 9))
    mu = 3.0
    got = gmcc.pairwise_gmcc(X, Y, global_mean=mu)
    assert got.shape == (4, 6)
    for i in range(4):
        for j in range(6):
            expected = ref.gmcc(X[i], Y[j], mu)
            if np.isnan(expected):
                assert np.isnan(got[i, j])
            else:
                assert got[i, j] == pytest.approx(expected)


def test_min_co_observations_in_matrix() -> None:
    matrix = np.array(
        [
            [1.0, np.nan, np.nan],
            [5.0, 5.0, 5.0],
        ]
    )
    s1 = gmcc.pairwise_gmcc(matrix, global_mean=3.0, min_co_observations=1)
    s2 = gmcc.pairwise_gmcc(matrix, global_mean=3.0, min_co_observations=2)
    assert not np.isnan(s1[0, 1])
    assert np.isnan(s2[0, 1])


def test_zero_diagonal_option() -> None:
    matrix = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    s = gmcc.pairwise_gmcc(matrix, global_mean=3.0, zero_diagonal=True)
    assert s[0, 0] == 0.0
    assert s[1, 1] == 0.0
    # off-diagonal unaffected
    assert s[0, 1] == pytest.approx(-0.2)

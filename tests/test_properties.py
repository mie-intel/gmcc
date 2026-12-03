"""Property-based tests (Hypothesis) for the paper's stated properties."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import gmcc
from _baselines import cosine

_FLOAT = st.floats(
    min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False, width=64
)


def _matrices(min_rows: int = 2, min_cols: int = 1):
    return hnp.arrays(
        dtype=np.float64,
        shape=st.tuples(st.integers(min_rows, 6), st.integers(min_cols, 8)),
        elements=_FLOAT,
    )


@given(_matrices())
@settings(max_examples=200, deadline=None)
def test_symmetric(matrix: np.ndarray) -> None:
    s = gmcc.pairwise_gmcc(matrix)
    np.testing.assert_allclose(s, s.T, equal_nan=True)


@given(_matrices())
@settings(max_examples=200, deadline=None)
def test_bounded(matrix: np.ndarray) -> None:
    s = gmcc.pairwise_gmcc(matrix)
    finite = s[~np.isnan(s)]
    assert np.all(finite >= -1.0 - 1e-9)
    assert np.all(finite <= 1.0 + 1e-9)


@given(_matrices())
@settings(max_examples=200, deadline=None)
def test_diagonal_is_one_or_nan(matrix: np.ndarray) -> None:
    s = gmcc.pairwise_gmcc(matrix)
    diag = np.diag(s)
    for value in diag:
        assert math.isnan(value) or value == 1.0


@given(_matrices(), st.integers(0, 10_000))
@settings(max_examples=150, deadline=None)
def test_column_permutation_invariance(matrix: np.ndarray, seed: int) -> None:
    mu = float(matrix.mean())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(matrix.shape[1])
    base = gmcc.pairwise_gmcc(matrix, global_mean=mu)
    permuted = gmcc.pairwise_gmcc(matrix[:, perm], global_mean=mu)
    np.testing.assert_allclose(base, permuted, rtol=1e-9, atol=1e-12, equal_nan=True)


@given(
    hnp.arrays(dtype=np.float64, shape=st.integers(2, 10), elements=_FLOAT),
    hnp.arrays(dtype=np.float64, shape=st.integers(2, 10), elements=_FLOAT),
)
@settings(max_examples=250, deadline=None)
def test_zero_global_mean_equals_cosine(a: np.ndarray, b: np.ndarray) -> None:
    # With mu = 0 and no centering, GMCC reduces to cosine on the same vectors.
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    got = gmcc.gmcc(a, b, global_mean=0.0)
    expected = cosine(a, b)
    if math.isnan(expected):
        assert math.isnan(got)
    else:
        assert got == expected or abs(got - expected) < 1e-9

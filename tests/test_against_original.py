"""Golden tests: the public (vectorized) API must reproduce the author's
reference implementation. This is the most important test in the suite.

``tests/data/golden.npz`` holds inputs and the reference outputs; it is
produced by ``tests/generate_golden.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gmcc
from gmcc import _reference as ref

GOLDEN = Path(__file__).parent / "data" / "golden.npz"


def _case_names(data: np.lib.npyio.NpzFile) -> list[str]:
    return sorted(k[: -len("__mu")] for k in data.files if k.endswith("__mu"))


@pytest.fixture(scope="module")
def golden() -> np.lib.npyio.NpzFile:
    return np.load(GOLDEN)


def test_golden_file_exists() -> None:
    assert GOLDEN.exists(), "run `python tests/generate_golden.py`"


def test_global_mean_matches_reference(golden: np.lib.npyio.NpzFile) -> None:
    for name in _case_names(golden):
        matrix = golden[f"{name}__input"]
        expected = float(golden[f"{name}__mu"][0])
        assert gmcc.global_mean(matrix) == pytest.approx(expected), name


def test_pairwise_matches_reference_golden(golden: np.lib.npyio.NpzFile) -> None:
    for name in _case_names(golden):
        matrix = golden[f"{name}__input"]
        mu = float(golden[f"{name}__mu"][0])
        expected = golden[f"{name}__sim"]
        got = gmcc.pairwise_gmcc(matrix, global_mean=mu)
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_pairwise_derives_same_mu(golden: np.lib.npyio.NpzFile) -> None:
    # Letting pairwise_gmcc derive mu must match passing the reference mu.
    for name in _case_names(golden):
        matrix = golden[f"{name}__input"]
        expected = golden[f"{name}__sim"]
        got = gmcc.pairwise_gmcc(matrix)
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_known_scalar_values() -> None:
    assert gmcc.gmcc([1, 1, 1], [5, 5, 5], global_mean=3.0) == pytest.approx(-1.0)
    assert gmcc.gmcc([1, 2, 3], [3, 4, 5], global_mean=3.0) == pytest.approx(-0.2)
    assert gmcc.gmcc([3, 4, 5], [0, 0, 0], global_mean=3.0) == pytest.approx(
        -0.7745966692414834
    )
    assert np.isnan(gmcc.gmcc([3, 3, 3], [1, 2, 3], global_mean=3.0))


def test_pair_matches_reference_on_random() -> None:
    rng = np.random.default_rng(99)
    for _ in range(300):
        n = int(rng.integers(2, 12))
        a = rng.uniform(1, 5, size=n)
        b = rng.uniform(1, 5, size=n)
        mu = 3.0
        got = gmcc.gmcc(a, b, global_mean=mu)
        expected = ref.gmcc(a, b, mu)
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected)


def test_pair_with_nan_matches_reference_from_matrix() -> None:
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(3, 14))
        matrix = rng.uniform(1, 5, size=(2, n))
        matrix[rng.random((2, n)) < 0.4] = np.nan
        mu = 3.0
        got = gmcc.gmcc(matrix[0], matrix[1], global_mean=mu)
        expected = ref.gmcc_from_matrix(matrix, 0, 1, mu=mu)
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected)

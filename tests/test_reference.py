"""Guard the vendored oracle (gmcc._reference): if it ever drifts from the
author's implementation, these fail. Mirrors the author's own test suite."""

from __future__ import annotations

import math

import numpy as np
import pytest

from _baselines import cosine, pearson
from gmcc._reference import (
    global_mean,
    gmcc,
    gmcc_from_matrix,
    gmcc_similarity_matrix,
)

TOY = np.array(
    [
        [1.0, 1.0, 1.0],
        [5.0, 5.0, 5.0],
        [1.0, 2.0, 3.0],
        [3.0, 4.0, 5.0],
    ]
)
MU = 3.0


def test_global_mean_eq7() -> None:
    assert global_mean(TOY) == pytest.approx(MU)
    assert global_mean(np.array([[1.0, np.nan], [5.0, 3.0]])) == pytest.approx(3.0)


def test_global_mean_rejects_fully_missing() -> None:
    with pytest.raises(ValueError):
        global_mean([np.nan, np.nan])


def test_worked_values() -> None:
    assert gmcc([1, 1, 1], [5, 5, 5], MU) == pytest.approx(-1.0)
    assert gmcc([1, 2, 3], [3, 4, 5], MU) == pytest.approx(-0.2)
    assert pearson([1, 2, 3], [3, 4, 5]) == pytest.approx(1.0)
    assert math.isnan(cosine([3, 4, 5], [0, 0, 0]))
    assert gmcc([3, 4, 5], [0, 0, 0], mu=3.0) == pytest.approx(-0.7745966692414834)


def test_symmetry_and_self() -> None:
    rng = np.random.default_rng(7)
    for _ in range(100):
        x = rng.uniform(1, 5, size=6)
        y = rng.uniform(1, 5, size=6)
        assert gmcc(x, y, MU) == pytest.approx(gmcc(y, x, MU))
    assert gmcc([1, 2, 3], [1, 2, 3], MU) == pytest.approx(1.0)


def test_equals_pearson_when_aligned() -> None:
    rng = np.random.default_rng(123)
    for _ in range(100):
        x = rng.uniform(1, 5, size=8)
        y = rng.uniform(1, 5, size=8)
        y = y - y.mean() + x.mean()
        assert gmcc(x, y, float(x.mean())) == pytest.approx(pearson(x, y))


@pytest.mark.parametrize(
    "c_x, c_y, expected",
    [(1.0, 5.0, -1.0), (5.0, 1.0, -1.0), (1.0, 2.0, 1.0), (4.0, 5.0, 1.0)],
)
def test_proposition_3(c_x: float, c_y: float, expected: float) -> None:
    assert gmcc([c_x] * 4, [c_y] * 4, MU) == pytest.approx(expected)
    assert math.isnan(pearson([c_x] * 4, [c_y] * 4))


def test_co_observation_and_min() -> None:
    matrix = np.array([[1.0, 1.0, 1.0, np.nan], [5.0, 5.0, 5.0, 2.0]])
    assert gmcc_from_matrix(matrix, 0, 1, mu=MU) == pytest.approx(-1.0)
    thin = np.array([[1.0, np.nan, np.nan], [5.0, 5.0, 5.0]])
    assert not math.isnan(gmcc_from_matrix(thin, 0, 1, mu=MU, min_co_observations=1))
    assert math.isnan(gmcc_from_matrix(thin, 0, 1, mu=MU, min_co_observations=2))


def test_similarity_matrix_symmetric_unit_diagonal() -> None:
    sim = gmcc_similarity_matrix(TOY)
    assert sim.shape == (4, 4)
    np.testing.assert_allclose(sim, sim.T, equal_nan=True)
    for i in range(4):
        assert sim[i, i] == pytest.approx(1.0)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        gmcc([1, 2, 3], [1, 2], MU)
    with pytest.raises(ValueError):
        gmcc([], [], MU)
    with pytest.raises(ValueError):
        gmcc([1.0, np.nan], [1.0, 2.0], MU)

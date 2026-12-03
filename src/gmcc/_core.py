"""Vectorised NumPy implementation of GMCC (Eq. 6 and 7 of the paper).

This module reproduces, without any per-pair Python loop, the behaviour of the
author's loop-based reference in :mod:`gmcc._reference`. The public API in
:mod:`gmcc` delegates here; the reference is kept only as the test oracle.

All inputs arrive here already normalised by :mod:`gmcc._validation` into a
dense ``float64`` value array plus a boolean ``observed`` mask (unobserved
positions hold ``0.0`` in the value array). Accumulation is in ``float64`` and
results are clipped to ``[-1, 1]`` to absorb floating-point drift.
"""

from __future__ import annotations

import numpy as np

# Matches gmcc._reference._EPS: a centred vector whose L2 norm falls below this
# has collapsed to the origin (every observed value equals mu) and GMCC is
# undefined there.
_EPS = 1e-12

__all__ = [
    "global_mean_core",
    "pairwise_core",
    "pair_core",
]


def global_mean_core(values: np.ndarray, observed: np.ndarray) -> float:
    """Mean over all observed entries (Eq. 7). Raises if nothing is observed."""
    obs_values = values[observed]
    if obs_values.size == 0:
        raise ValueError("No observed values: cannot compute the global mean.")
    return float(obs_values.mean())


def pairwise_core(
    values_x: np.ndarray,
    observed_x: np.ndarray,
    mu: float,
    *,
    values_y: np.ndarray | None = None,
    observed_y: np.ndarray | None = None,
    min_co_observations: int = 1,
    zero_diagonal: bool = False,
) -> np.ndarray:
    """Full pairwise GMCC matrix between the rows of ``X`` (and ``Y``).

    Returns an ``(n_x, n_y)`` array. Undefined pairs -- a collapsed centred
    vector, or fewer than ``min_co_observations`` shared observed attributes --
    hold ``NaN``.
    """
    self_pair = values_y is None
    if self_pair:
        values_y = values_x
        observed_y = observed_x
    assert values_y is not None and observed_y is not None  # for type checkers

    if values_x.shape[1] != values_y.shape[1]:
        raise ValueError(
            "X and Y must have the same number of attributes (columns); got "
            f"{values_x.shape[1]} and {values_y.shape[1]}."
        )

    mx = observed_x.astype(np.float64)
    my = observed_y.astype(np.float64)

    # Centred values, zero at unobserved positions (mx/my carry the masking).
    cx = np.where(observed_x, values_x - mu, 0.0)
    cy = np.where(observed_y, values_y - mu, 0.0)

    # Numerator: sum over co-observed attributes of (x-mu)(y-mu).
    numerator = cx @ cy.T

    # Per-pair squared norms restricted to the SAME co-observed set.
    sxx = (cx * cx) @ my.T  # sum_{i in I} (x_i - mu)^2
    syy = mx @ (cy * cy).T  # sum_{i in I} (y_i - mu)^2
    count = mx @ my.T  # |I_uv|

    norm_x = np.sqrt(sxx)
    norm_y = np.sqrt(syy)
    denom = norm_x * norm_y

    with np.errstate(invalid="ignore", divide="ignore"):
        sim = numerator / denom

    undefined = (norm_x < _EPS) | (norm_y < _EPS) | (count < min_co_observations)
    sim = np.where(undefined, np.nan, sim)
    sim = np.clip(sim, -1.0, 1.0)

    if self_pair:
        # Self-similarity is exactly 1.0 where defined (the vectorized
        # numerator and denominator otherwise differ by rounding), and NaN for
        # a row that collapses to the origin -- matching the reference.
        n = sim.shape[0]
        diag = np.arange(n)
        defined = np.diagonal(norm_x) >= _EPS
        sim[diag, diag] = np.where(defined, 1.0, np.nan)
        if zero_diagonal:
            np.fill_diagonal(sim, 0.0)

    return sim


def pair_core(
    values_a: np.ndarray,
    observed_a: np.ndarray,
    values_b: np.ndarray,
    observed_b: np.ndarray,
    mu: float,
    *,
    min_co_observations: int = 1,
) -> float:
    """GMCC between two profiles over their co-observed attributes (Eq. 6)."""
    if values_a.shape != values_b.shape:
        raise ValueError(
            f"a and b must have the same length; got {values_a.size} and "
            f"{values_b.size}."
        )
    if values_a.size == 0:
        raise ValueError("a and b must contain at least one attribute.")

    co = observed_a & observed_b
    if int(co.sum()) < min_co_observations:
        return float("nan")

    xc = values_a[co] - mu
    yc = values_b[co] - mu

    norm_x = float(np.sqrt(np.dot(xc, xc)))
    norm_y = float(np.sqrt(np.dot(yc, yc)))
    if norm_x < _EPS or norm_y < _EPS:
        return float("nan")

    value = float(np.dot(xc, yc) / (norm_x * norm_y))
    return float(np.clip(value, -1.0, 1.0))

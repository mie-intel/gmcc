"""Edge cases and input validation for the public API."""

from __future__ import annotations

import numpy as np
import pytest

import gmcc


def test_no_overlap_is_nan() -> None:
    a = np.array([1.0, 2.0, np.nan])
    b = np.array([np.nan, np.nan, 3.0])
    assert np.isnan(gmcc.gmcc(a, b, global_mean=3.0))


def test_single_overlap_defined_or_nan() -> None:
    # A single co-observed attribute: centred vectors are length 1, so the
    # value is +/-1 unless it collapses to mu (then NaN).
    a = np.array([1.0, np.nan])
    b = np.array([5.0, np.nan])
    assert gmcc.gmcc(a, b, global_mean=3.0) == pytest.approx(-1.0)
    assert np.isnan(gmcc.gmcc(np.array([3.0]), np.array([4.0]), global_mean=3.0))


def test_constant_profile_defined_when_off_mu() -> None:
    # Proposition 3: GMCC(const, const) = sign((c_x - mu)(c_y - mu)) when
    # defined, where Pearson is undefined.
    # Both below mu -> +1.
    assert gmcc.gmcc([1, 1, 1], [2, 2, 2], global_mean=3.0) == pytest.approx(1.0)
    # Opposite sides of mu -> -1.
    assert gmcc.gmcc([2, 2, 2], [4, 4, 4], global_mean=3.0) == pytest.approx(-1.0)
    assert gmcc.gmcc([1, 1, 1], [5, 5, 5], global_mean=3.0) == pytest.approx(-1.0)


def test_profile_equal_to_mu_is_nan() -> None:
    assert np.isnan(gmcc.gmcc([3, 3, 3], [1, 2, 3], global_mean=3.0))
    assert not np.isnan(gmcc.gmcc([3, 3, 4], [1, 2, 3], global_mean=3.0))


def test_observed_zero_profile_is_defined() -> None:
    # A genuinely observed all-zero profile is defined for GMCC (unlike cosine).
    assert gmcc.gmcc([3, 4, 5], [0, 0, 0], global_mean=3.0) == pytest.approx(
        -0.7745966692414834
    )


def test_single_row_matrix() -> None:
    s = gmcc.pairwise_gmcc(np.array([[1.0, 2.0, 3.0]]), global_mean=3.0)
    assert s.shape == (1, 1)
    assert s[0, 0] == pytest.approx(1.0)


def test_global_mean_rejects_all_missing() -> None:
    with pytest.raises(ValueError):
        gmcc.global_mean([np.nan, np.nan])


def test_mismatched_lengths_rejected() -> None:
    with pytest.raises(ValueError):
        gmcc.gmcc([1, 2, 3], [1, 2])


def test_empty_vectors_rejected() -> None:
    with pytest.raises(ValueError):
        gmcc.gmcc([], [], global_mean=1.0)


def test_mask_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(np.array([[1.0, 2.0, 3.0]]), mask=np.array([[True, False]]))


def test_non_2d_matrix_rejected() -> None:
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(np.array([1.0, 2.0, 3.0]))


def test_y_mask_without_y_rejected() -> None:
    with pytest.raises(ValueError):
        gmcc.pairwise_gmcc(np.array([[1.0, 2.0]]), y_mask=np.array([[True, True]]))


def test_min_co_observations_must_be_positive() -> None:
    with pytest.raises(ValueError):
        gmcc.gmcc([1, 2], [3, 4], global_mean=1.0, min_co_observations=0)


def test_mask_marks_missing() -> None:
    # Masking out the discordant column makes two profiles agree.
    a = np.array([1.0, 1.0, 9.0])
    b = np.array([5.0, 5.0, -9.0])
    mask = np.array([True, True, False])
    assert gmcc.gmcc(a, b, mask_a=mask, mask_b=mask, global_mean=3.0) == pytest.approx(
        -1.0
    )

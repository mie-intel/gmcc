# Tests for the optional LensKit integration (gmcc.lenskit).
#
# Skipped entirely when lenskit is not installed, so the core test suite runs
# without the heavy optional dependency.
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lenskit")

import gmcc
from lenskit.data import from_interactions_df

from gmcc.lenskit import GMCCItemKNNConfig, GMCCItemKNNScorer


def _toy_dataset():
    # users 1..4 rate items 1..3; some entries missing.
    rows = [
        (1, 1, 5.0), (1, 2, 3.0), (1, 3, 2.0),
        (2, 1, 4.0), (2, 2, 3.0),
        (3, 2, 2.0), (3, 3, 5.0),
        (4, 1, 1.0), (4, 3, 4.0),
    ]
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    return from_interactions_df(df)


def test_config_defaults_and_alias():
    c = GMCCItemKNNConfig(k=30)
    assert c.max_nbrs == 30
    assert c.min_nbrs == 1
    assert c.min_sim == pytest.approx(1e-6)
    assert c.save_nbrs is None
    assert c.min_co_observations == 1
    assert c.explicit is True


def test_config_forbids_unknown_field():
    with pytest.raises(Exception):
        GMCCItemKNNConfig(bogus=1)


def test_train_similarity_matches_pairwise_gmcc():
    ds = _toy_dataset()
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_sim=-1.0))  # keep all, incl. negatives
    assert not s.is_trained()
    s.train(ds)
    assert s.is_trained()
    M = ds.interactions().matrix().scipy("rating", layout="csr").T
    mu = gmcc.global_mean(M)
    S = gmcc.pairwise_gmcc(M, global_mean=mu, min_co_observations=1, zero_diagonal=True)
    expected = np.nan_to_num(S, nan=0.0)
    assert s.global_mean_ == pytest.approx(mu)
    np.testing.assert_allclose(s.sim_, expected, atol=1e-12)


def test_train_default_min_sim_drops_negatives():
    ds = _toy_dataset()
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())  # default min_sim=1e-6
    s.train(ds)
    assert (s.sim_ >= 0).all()  # negatives and NaN zeroed


def test_implicit_feedback_rejected():
    ds = _toy_dataset()
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(feedback="implicit"))
    with pytest.raises(NotImplementedError):
        s.train(ds)

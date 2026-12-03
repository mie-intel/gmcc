# Tests for the optional LensKit integration (gmcc.lenskit).
#
# Skipped entirely when lenskit is not installed, so the core test suite runs
# without the heavy optional dependency.
import numpy as np
import pytest

pytest.importorskip("lenskit")

import pandas as pd  # installed with lenskit; not a core dependency
from lenskit.data import ItemList, RecQuery, from_interactions_df
from pydantic import ValidationError

import gmcc
from gmcc.lenskit import GMCCItemKNNConfig, GMCCItemKNNScorer


def _toy_dataset():
    # users 1..4 rate items 1..3; some entries missing.
    rows = [
        (1, 1, 5.0),
        (1, 2, 3.0),
        (1, 3, 2.0),
        (2, 1, 4.0),
        (2, 2, 3.0),
        (3, 2, 2.0),
        (3, 3, 5.0),
        (4, 1, 1.0),
        (4, 3, 4.0),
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
    with pytest.raises(ValidationError):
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


def test_single_positive_neighbor_returns_that_rating():
    # hand-set 2-item similarity: item 2 ~ item 1, sim = +0.8.
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_nbrs=1))
    s.train(_toy_dataset())
    s.sim_ = np.zeros_like(s.sim_)
    i1 = s.items.number(1)
    i2 = s.items.number(2)
    s.sim_[i2, i1] = 0.8
    s.item_means_ = np.full_like(s.item_means_, 3.0)
    hist = ItemList(item_ids=[1], rating=[5.0])
    q = RecQuery(user_id=99, history_items=hist)
    out = s(q, ItemList(item_ids=[2]))
    # m_2 + 0.8*(5 - m_1)/0.8 = 3 + 2 = 5
    assert out.scores()[0] == pytest.approx(5.0)


def test_train_stores_item_means():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())
    s.train(_toy_dataset())
    # item 1: (5+4+1)/3, item 2: (3+3+2)/3, item 3: (2+5+4)/3
    expected = {1: 10 / 3, 2: 8 / 3, 3: 11 / 3}
    for item, mean in expected.items():
        assert s.item_means_[s.items.number(item)] == pytest.approx(mean)


def test_prediction_is_item_mean_centred():
    # r_hat(u, i) = m_i + sum_j s(i,j) (r_uj - m_j) / sum_j |s(i,j)|
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_nbrs=1))
    s.train(_toy_dataset())
    s.sim_ = np.zeros_like(s.sim_)
    i1, i2, i3 = (s.items.number(i) for i in (1, 2, 3))
    s.sim_[i3, i1] = 0.6
    s.sim_[i3, i2] = 0.2
    s.item_means_[[i1, i2, i3]] = [4.0, 2.0, 3.5]
    s.global_mean_ = 100.0  # must not enter the prediction
    hist = ItemList(item_ids=[1, 2], rating=[5.0, 1.0])
    q = RecQuery(user_id=99, history_items=hist)
    out = s(q, ItemList(item_ids=[3]))
    # 3.5 + (0.6*(5-4) + 0.2*(1-2)) / (0.6+0.2) = 3.5 + 0.4/0.8 = 4.0
    assert out.scores()[0] == pytest.approx(4.0)


def test_no_usable_neighbors_scores_nan():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())
    s.train(_toy_dataset())
    s.sim_ = np.zeros_like(s.sim_)  # no neighbours anywhere
    hist = ItemList(item_ids=[1], rating=[5.0])
    q = RecQuery(user_id=99, history_items=hist)
    out = s(q, ItemList(item_ids=[2]))
    assert np.isnan(out.scores()[0])


def test_empty_history_scores_nan():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())
    s.train(_toy_dataset())
    q = RecQuery(user_id=99, history_items=ItemList(item_ids=[]))
    out = s(q, ItemList(item_ids=[1, 2]))
    assert np.isnan(out.scores()).all()


def test_unknown_target_and_unknown_history_score_nan():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())
    s.train(_toy_dataset())
    # history item 999 unknown -> no usable neighbours -> NaN for any target
    q = RecQuery(user_id=99, history_items=ItemList(item_ids=[999], rating=[5.0]))
    out = s(q, ItemList(item_ids=[1, 12345]))
    assert np.isnan(out.scores()).all()


def test_rated_target_excludes_self_via_zero_diagonal():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_nbrs=1))
    s.train(_toy_dataset())
    assert np.allclose(np.diag(s.sim_), 0.0)  # self never a neighbour


def test_max_nbrs_caps_neighbors_used():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(max_nbrs=1, min_nbrs=1))
    s.train(_toy_dataset())
    s.sim_ = np.zeros_like(s.sim_)
    i1 = s.items.number(1)
    i2 = s.items.number(2)
    i3 = s.items.number(3)
    s.sim_[i3, i1] = 0.9  # strongest
    s.sim_[i3, i2] = 0.1
    s.item_means_ = np.full_like(s.item_means_, 3.0)
    hist = ItemList(item_ids=[1, 2], rating=[5.0, 1.0])
    q = RecQuery(user_id=99, history_items=hist)
    out = s(q, ItemList(item_ids=[3]))
    # only top-1 neighbour (item 1) used: 3 + 0.9*(5-3)/0.9 = 5
    assert out.scores()[0] == pytest.approx(5.0)


def test_save_nbrs_keeps_top_k_per_row():
    ds = _toy_dataset()
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_sim=-1.0, save_nbrs=1))
    s.train(ds)
    M = ds.interactions().matrix().scipy("rating", layout="csr").T
    mu = gmcc.global_mean(M)
    full = np.nan_to_num(
        gmcc.pairwise_gmcc(M, global_mean=mu, zero_diagonal=True), nan=0.0
    )
    # at most one neighbour kept per row
    assert (s.sim_ != 0).sum(axis=1).max() <= 1
    # the kept neighbour is the row's maximum similarity
    for i in range(full.shape[0]):
        j = int(np.argmax(full[i]))
        assert s.sim_[i, j] == pytest.approx(full[i, j])
        others = [k for k in range(full.shape[1]) if k != j]
        assert np.allclose(s.sim_[i, others], 0.0)


def test_known_history_scores_known_target_and_nans_unknown():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig(min_nbrs=1))
    s.train(_toy_dataset())
    s.sim_ = np.zeros_like(s.sim_)
    i1 = s.items.number(1)
    i2 = s.items.number(2)
    s.sim_[i2, i1] = 0.8
    s.item_means_ = np.full_like(s.item_means_, 3.0)
    hist = ItemList(item_ids=[1], rating=[5.0])
    q = RecQuery(user_id=99, history_items=hist)
    out = s(q, ItemList(item_ids=[2, 99999]))  # item 2 known, 99999 unknown
    sc = out.scores()
    assert sc[0] == pytest.approx(5.0)  # known target scored
    assert np.isnan(sc[1])  # unknown target -> t < 0 -> NaN


def test_history_without_ratings_scores_nan():
    s = GMCCItemKNNScorer(GMCCItemKNNConfig())
    s.train(_toy_dataset())
    q = RecQuery(user_id=99, history_items=ItemList(item_ids=[1, 2]))
    out = s(q, ItemList(item_ids=[3]))
    assert np.isnan(out.scores()).all()

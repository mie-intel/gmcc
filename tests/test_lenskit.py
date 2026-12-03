# Tests for the optional LensKit integration (gmcc.lenskit).
#
# Skipped entirely when lenskit is not installed, so the core test suite runs
# without the heavy optional dependency.
import pytest

pytest.importorskip("lenskit")

from gmcc.lenskit import GMCCItemKNNConfig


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

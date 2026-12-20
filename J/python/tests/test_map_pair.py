import numpy as np
import pytest
import juxtaposed as jx


def test_map_pair():
    v = np.arange(8.)
    g = jx.visium_graph(v * 0, 2 * v)
    pair = jx.map_pair(v, -v, g)
    assert np.isclose(pair["boundary_j"], 1)
    assert pair["regional_j"] < 0
    assert np.all(pair["signed_evidence"] > 0)
    with pytest.raises(ValueError):
        jx.map_pair(v, v * 0, g)
    with pytest.raises(ValueError):
        jx.map_pair(v, v, g, -1)

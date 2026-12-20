"""juxtaposed: the juxtaposition index J for spatial omics.

J asks whether two features change across the *same* tissue edges, and in which direction:

* J > 0 — opposing changes: complementary domains that touch (juxtaposition);
* J < 0 — concordant changes: the features rise and fall together across boundaries;
* J ≈ 0 — weak net alignment, possibly from opposing local contributions.

Quick start::

    import juxtaposed as jx
    graph = jx.spatial_graph(coords, neighbors=6)          # or jx.visium_graph(row, col)
    res = jx.juxtaposition(expr, graph, features=genes)    # J + spectral-null p/q for all pairs
    res.top(20)                                            # most juxtaposed pairs
"""

from ._api import JResult, compare, from_anndata, juxtaposition, score_pairs
from ._core import (
    codispersion_matrix, gradient_coenergy_matrix, juxtaposition_matrix, juxtaposition_score,
    lee_l_matrix, moran_bv_matrix, pearson_matrix, power_mean, standardize,
)
from ._graph import (
    laplacian, lazy_walk, normalized_laplacian, smoother, spatial_graph, visium_graph,
)
from ._regional import regional_juxtaposition_matrix
from ._inference import SpectralNull, bh_qvalues, permutation_test
from ._local import EdgeResult, juxtaposed_value, score_edges
from ._fast import available_backends

__version__ = "0.6.0"

__all__ = [
    "map_pair", "JResult", "SpectralNull", "EdgeResult", "available_backends", "bh_qvalues", "codispersion_matrix", "compare",
    "from_anndata", "gradient_coenergy_matrix", "juxtaposed_value", "juxtaposition",
    "juxtaposition_matrix", "juxtaposition_score", "laplacian", "lazy_walk", "lee_l_matrix",
    "moran_bv_matrix", "normalized_laplacian", "pearson_matrix", "permutation_test",
    "power_mean", "score_edges", "score_pairs", "smoother", "spatial_graph", "standardize",
    "visium_graph", "regional_juxtaposition_matrix",
]


def map_pair(x, y, graph, scale=1):
    """Compare two nonconstant, aligned maps. Scale controls boundary smoothing only.

    Return boundary_j, regional_j (steps 1,2,4,8,16), edges and signed_evidence
    per spot. Evidence averages incident pooled cross-increments, has no fixed
    range and is NaN at isolated spots. These are descriptive summaries.
    """
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or len(x) < 2 or
            not all(np.isfinite(t).all() and np.ptp(t) > 0 for t in (x, y))):
        raise ValueError("expected finite nonconstant vectors of equal length")
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or scale < 0:
        raise ValueError("scale must be a nonnegative integer")
    values = np.column_stack((x, y))
    edges = score_edges(values, graph, scale=scale)
    return dict(boundary_j=juxtaposition_score(x, y, graph, scale=scale),
                regional_j=float(regional_juxtaposition_matrix(values, graph)[0, 1]),
                signed_evidence=edges.to_nodes(len(x), "signed_evidence"), edges=edges)

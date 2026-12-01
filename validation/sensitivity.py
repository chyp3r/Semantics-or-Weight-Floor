# -*- coding: utf-8 -*-
"""Paper sensitivity spectrum calculated from the saved alpha/gamma parquet graphs."""

from typing import Dict, List

import igraph as ig
import numpy as np

from metrics.cohesion import calc_weighted_reciprocity, calc_weighted_transitivity
from metrics.hierarchy import calc_s_core_max

CONTROLLED_GAMMAS = (0.0, 0.25, 0.50, 0.75, 1.0)


def verify_frequency_endpoint(network) -> None:
    """Check that every weighting rule returns the common frequency vector at gamma zero."""
    baseline = network.weights("A")
    for model in ("B", "O", "P"):
        np.testing.assert_array_equal(network.weights(model, gamma=0), baseline)


PAPER_SENSITIVITY_ORDER = [
    ("Early", 1.00, 0.00, "early_freq", "freq_weight"),
    ("Early", 0.75, 0.25, "alpha75gama25_early", "hybrid_weight"),
    ("Early", 0.50, 0.50, "early_hybrid", "hybrid_weight"),
    ("Early", 0.25, 0.75, "alpha25gama75_early", "hybrid_weight"),
    ("Early", 0.00, 1.00, "alpha0gama100_early", "hybrid_weight"),
    ("Development", 1.00, 0.00, "dev_freq", "freq_weight"),
    ("Development", 0.75, 0.25, "alpha75gama25_dev", "hybrid_weight"),
    ("Development", 0.50, 0.50, "dev_hybrid", "hybrid_weight"),
    ("Development", 0.25, 0.75, "alpha25gama75_dev", "hybrid_weight"),
    ("Development", 0.00, 1.00, "alpha0gama100_dev", "hybrid_weight"),
]


def calculate_paper_sensitivity(graphs: Dict[str, ig.Graph]) -> List[Dict[str, float]]:
    """Reproduce the `moltbook_alpha_gamma_spectrum.csv` calculation."""
    rows = []
    for phase, alpha, gamma, key, weight_attr in PAPER_SENSITIVITY_ORDER:
        graph = graphs.get(key)
        if graph is None or graph.vcount() == 0:
            continue
        rows.append({
            "Phase": phase,
            "Alpha": alpha,
            "Gamma": gamma,
            "Weighted Reciprocity": round(calc_weighted_reciprocity(graph, weight_attr), 5),
            "Transitivity": round(calc_weighted_transitivity(graph, weight_attr), 5),
            "S-Core": round(calc_s_core_max(graph, weight_attr), 4),
        })
    return rows

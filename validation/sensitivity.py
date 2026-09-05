# -*- coding: utf-8 -*-
"""
Alpha-Gamma Sensitivity Analysis (Section 4.6.4 - Figure 13).
Sweeps parameter space alpha in [0, 1], gamma = 1 - alpha across metrics:
Weighted Reciprocity (R_W), Weighted Clustering (C_W), S-Core Max.
"""

import numpy as np
import igraph as ig
from typing import Dict, List, Any
from temiz.metrics.cohesion import calc_weighted_reciprocity, calc_weighted_transitivity
from temiz.metrics.hierarchy import calc_s_core_max


def run_alpha_gamma_sensitivity_sweep(
    g_freq: ig.Graph,
    g_hybrid_base: ig.Graph,
    alpha_grid: List[float] = [1.0, 0.75, 0.50, 0.25, 0.0]
) -> Dict[str, List[float]]:
    """
    Evaluates micro, local, and core-level metrics across alpha-gamma variation combinations.
    
    Returns:
        Dict mapping metric name to list of normalized values across alpha grid.
    """
    results = {
        "alpha_grid": alpha_grid,
        "gamma_grid": [1.0 - a for a in alpha_grid],
        "reciprocity": [],
        "clustering": [],
        "s_core": []
    }

    if g_freq is None or g_freq.vcount() == 0:
        results["reciprocity"] = [0.0] * len(alpha_grid)
        results["clustering"] = [0.0] * len(alpha_grid)
        results["s_core"] = [0.0] * len(alpha_grid)
        return results

    for alpha in alpha_grid:
        gamma = 1.0 - alpha
        g_temp = g_freq.copy()

        # Combine edge weights
        freq_w = np.array(g_freq.es["freq_weight"]) if "freq_weight" in g_freq.es.attributes() else np.ones(g_freq.ecount())
        hybrid_w = np.array(g_hybrid_base.es["hybrid_weight"]) if "hybrid_weight" in g_hybrid_base.es.attributes() else np.ones(g_freq.ecount())

        combo_w = alpha * freq_w + gamma * hybrid_w
        g_temp.es["combo_weight"] = combo_w

        rec = calc_weighted_reciprocity(g_temp, "combo_weight")
        clu = calc_weighted_transitivity(g_temp, "combo_weight")
        score = calc_s_core_max(g_temp, "combo_weight")

        results["reciprocity"].append(rec)
        results["clustering"].append(clu)
        results["s_core"].append(score)

    return results

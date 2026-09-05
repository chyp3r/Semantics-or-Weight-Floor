# -*- coding: utf-8 -*-
"""
Hierarchy, Coreness, and Authority Distribution metrics for testing Hypothesis 2 (H2 - Section 4.4):
  - Weighted S-Core Max
  - Weighted Rich-Club Coefficient (Phi_W)
  - Weighted Flow Hierarchy (h_W = 1 - R_W)
  - Weighted PageRank (PR_W) & Eigenvector Centrality (C_E^W)
  - Kendall's Tau (tau) Rank Correlation
"""

import numpy as np
import igraph as ig
from scipy.stats import kendalltau
from typing import Dict, Any, Tuple
from temiz.utils.graph_utils import get_clean_weights
from temiz.metrics.cohesion import calc_weighted_reciprocity


def calc_s_core_max(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes S-Core Max (Elite Resilience) by iteratively pruning nodes
    whose weighted connection strength falls below a dynamic strength threshold s.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    max_s_core = 0.0
    while g_tmp.vcount() > 0:
        strengths = np.array(g_tmp.strength(weights=g_tmp.es['weight']))
        min_val = np.min(strengths)
        if min_val > max_s_core:
            max_s_core = min_val
        thresh = max(min_val, np.quantile(strengths, 0.05))
        to_delete = np.where(strengths <= thresh)[0]
        if len(to_delete) == 0 or len(to_delete) == g_tmp.vcount():
            break
        g_tmp.delete_vertices(to_delete)

    return float(max_s_core)


def calc_rich_club_coefficient(g: ig.Graph, weight_attr: str, quantile_cutoff: float = 0.90) -> float:
    """
    Computes Weighted Rich-Club Coefficient (Phi_W):
    Phi^W(s) = W_{>s} / sum_{r=1}^{E_{>s}} w_r^{rank}
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    cw = np.array(get_clean_weights(g, weight_attr))
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    strengths = np.array(g_tmp.strength(weights='weight'))
    s_thresh = np.quantile(strengths, quantile_cutoff)

    elite_indices = np.where(strengths >= s_thresh)[0]
    if len(elite_indices) <= 1:
        return 0.0

    elite_set = set(elite_indices)
    actual_elite_weight = 0.0
    elite_edge_count = 0

    for e in g_tmp.es:
        if e.source in elite_set and e.target in elite_set:
            actual_elite_weight += e['weight']
            elite_edge_count += 1

    if elite_edge_count == 0:
        return 0.0

    sorted_weights = np.sort(cw)[::-1]
    max_possible_weight = np.sum(sorted_weights[:elite_edge_count])

    if max_possible_weight == 0:
        return 0.0

    return float(actual_elite_weight / max_possible_weight)


def calc_flow_hierarchy(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes Flow Hierarchy indicator (h_W = 1 - R_W).
    High h_W indicates one-directional, broadcasting hierarchy.
    Low h_W indicates horizontal, cyclical peer-to-peer exchange.
    """
    r_w = calc_weighted_reciprocity(g, weight_attr)
    return float(1.0 - r_w)


def calc_centrality_rankings(g: ig.Graph, weight_attr: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates Weighted PageRank (PR_W) and Weighted Eigenvector Centrality (C_E^W).
    Returns arrays of centrality scores per node.
    """
    if g is None or g.vcount() == 0:
        return np.array([]), np.array([])

    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    # PageRank
    pr = np.array(g_tmp.pagerank(weights='weight'))

    # Eigenvector centrality
    try:
        ev = np.array(g_tmp.eigenvector_centrality(weights='weight', directed=True))
    except Exception:
        ev = np.zeros(g.vcount())

    return pr, ev


def calculate_kendall_tau_correlation(rank1: np.ndarray, rank2: np.ndarray) -> float:
    """
    Computes Kendall's Tau rank correlation coefficient between two centrality rankings.
    """
    if len(rank1) == 0 or len(rank2) == 0 or len(rank1) != len(rank2):
        return 0.0

    tau, _ = kendalltau(rank1, rank2)
    return float(tau) if not np.isnan(tau) else 0.0


def calculate_hierarchy_metrics(g: ig.Graph, weight_attr: str) -> Dict[str, float]:
    """
    Evaluates Section 4.4 hierarchy metrics (S-Core, Rich-Club, Flow Hierarchy) for a graph.
    """
    return {
        "s_core_max": calc_s_core_max(g, weight_attr),
        "rich_club_Phi_W": calc_rich_club_coefficient(g, weight_attr),
        "flow_hierarchy_h_W": calc_flow_hierarchy(g, weight_attr)
    }

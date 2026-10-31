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
from utils.graph_utils import get_clean_weights
from metrics.cohesion import calc_weighted_reciprocity


def calc_s_core_max(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes S-Core Max (Elite Resilience) by iteratively pruning nodes
    whose weighted connection strength falls below a dynamic strength threshold s.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    # Paper/deneyler.py implementation: prune the weakest 5% slice per round.
    graph = g.copy()
    graph.es["weight"] = get_clean_weights(graph, weight_attr)
    max_s_core = 0.0
    while graph.vcount() > 0:
        strengths = np.asarray(graph.strength(weights=graph.es["weight"]))
        minimum = float(np.min(strengths))
        max_s_core = max(max_s_core, minimum)
        threshold = max(minimum, float(np.quantile(strengths, 0.05)))
        graph.delete_vertices(np.where(strengths <= threshold)[0])
    return float(max_s_core)


def calc_rich_club_coefficient(g: ig.Graph, weight_attr: str, quantile_cutoff: float = 0.90) -> float:
    """
    Paper experiment implementation: mean edge weight inside the top-strength
    decile induced subgraph.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    weights = get_clean_weights(g, weight_attr)
    strengths = np.asarray(g.strength(weights=weights))
    s_thresh = np.quantile(strengths, quantile_cutoff)
    elite_indices = np.where(strengths >= s_thresh)[0].tolist()
    if len(elite_indices) < 2:
        return 0.0
    subgraph = g.subgraph(elite_indices)
    return float(np.mean(get_clean_weights(subgraph, weight_attr))) if subgraph.ecount() else 0.0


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

    # Paper experiment converts to undirected and averages reciprocal edges.
    try:
        g_un = g_tmp.as_undirected(combine_edges="mean")
        ev = np.array(g_un.eigenvector_centrality(weights=g_un.es['weight']))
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

# -*- coding: utf-8 -*-
"""
Cohesion and Community metrics for testing Hypothesis 1 (H1 - Section 4.3):
  - Squartini-Garlaschelli Weighted Reciprocity Index (R_W)
  - Barrat's Weighted Clustering Coefficient (C_W)
  - Newman's Weighted Modularity (Q)
  - Isolation Gap Ratio (W_intra / W_inter)
"""

import numpy as np
import igraph as ig
from typing import Dict, Any
from temiz.utils.graph_utils import get_clean_weights


def calc_weighted_reciprocity(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes the Squartini-Garlaschelli Weighted Reciprocity Index (R_W):
    R_W = sum_{i,j} min(W_ij, W_ji) / sum_{i,j} W_ij
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    weights = np.array(get_clean_weights(g, weight_attr))
    total_weight = np.sum(weights)
    if total_weight == 0:
        return 0.0

    mutual_mask = g.is_mutual()
    mutual_indices = [i for i, m in enumerate(mutual_mask) if m]
    if not mutual_indices:
        return 0.0

    edge_dict = {(g.es[idx].source, g.es[idx].target): weights[idx] for idx in mutual_indices}

    mutual_weight_sum = sum(
        min(weights[idx], edge_dict.get((g.es[idx].target, g.es[idx].source), 0.0))
        for idx in mutual_indices
    )
    return float(mutual_weight_sum / total_weight)


def calc_weighted_transitivity(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes Barrat's Weighted Clustering Coefficient (C_W):
    Average local clustering coefficient weighted by edge intensities on undirected graph.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    g_un = g_tmp.as_undirected(combine_edges="mean")
    local_clustering = g_un.transitivity_local_undirected(weights=g_un.es['weight'])
    avg_val = float(np.nanmean(local_clustering))
    return avg_val if not np.isnan(avg_val) else 0.0


def calc_weighted_modularity(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes Newman's Weighted Modularity (Q) using Leiden community detection.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    try:
        partition = g_tmp.community_leiden(weights='weight', objective_function="modularity")
        return float(partition.modularity)
    except Exception:
        return 0.0


def calc_isolation_gap(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes the Within-Community to Between-Community Weight Ratio (Isolation Gap):
    Isolation Gap = W_intra / W_inter
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 1.0

    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw

    try:
        partition = g_tmp.community_leiden(weights='weight', objective_function="modularity")
        memberships = partition.membership
    except Exception:
        return 1.0

    intra_weights = []
    inter_weights = []

    for e in g_tmp.es:
        w = e['weight']
        if memberships[e.source] == memberships[e.target]:
            intra_weights.append(w)
        else:
            inter_weights.append(w)

    w_intra_avg = float(np.mean(intra_weights)) if intra_weights else 0.0
    w_inter_avg = float(np.mean(inter_weights)) if inter_weights else 1.0

    if w_inter_avg == 0:
        return float(w_intra_avg)

    return float(w_intra_avg / w_inter_avg)


def calculate_cohesion_metrics(g: ig.Graph, weight_attr: str) -> Dict[str, float]:
    """
    Evaluates all Section 4.3 cohesion metrics (R_W, C_W, Q, Isolation Gap) for a given graph.
    """
    return {
        "reciprocity_R_W": calc_weighted_reciprocity(g, weight_attr),
        "clustering_C_W": calc_weighted_transitivity(g, weight_attr),
        "modularity_Q": calc_weighted_modularity(g, weight_attr),
        "isolation_gap": calc_isolation_gap(g, weight_attr)
    }

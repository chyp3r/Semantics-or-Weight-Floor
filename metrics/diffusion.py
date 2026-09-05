# -*- coding: utf-8 -*-
"""
Information diffusion dynamics for testing Hypothesis 3 (H3 - Section 4.5):
  - Weighted Average Path Length (L_W)
  - Independent Cascade (IC) Simulation: Diffusion Depth (D_IC) and Reach Ratio (R_IC)
"""

import numpy as np
import igraph as ig
from typing import Dict, Any, List, Tuple
from temiz.utils.graph_utils import get_clean_distances, get_clean_weights


def calc_weighted_average_path_length(g: ig.Graph, weight_attr: str) -> float:
    """
    Computes Weighted Average Path Length (L_W) using effective distances d_ij = 1 / max(W_ij, 1e-6).
    Lower L_W indicates faster, shorter routing paths across the network.
    """
    if g is None or g.vcount() == 0 or g.ecount() == 0:
        return 0.0

    dists = get_clean_distances(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['distance'] = dists

    try:
        val = g_tmp.average_path_length(directed=True, unconn=True, weights='distance')
        return float(val) if not np.isnan(val) else 0.0
    except Exception:
        return 0.0


def calibrate_transmission_probabilities(weights: np.ndarray, min_p: float = 0.01, max_p: float = 0.15) -> np.ndarray:
    """
    Rescales edge weights into edge transmission probabilities p in [min_p, max_p] for Model B IC simulation.
    """
    if len(weights) == 0:
        return np.array([])
    w_min = np.min(weights)
    w_max = np.max(weights)
    if w_max == w_min:
        return np.full_like(weights, (min_p + max_p) / 2.0)
    return min_p + (max_p - min_p) * (weights - w_min) / (w_max - w_min)


def run_single_ic_simulation(
    g: ig.Graph,
    seed_nodes: List[int],
    edge_probabilities: np.ndarray
) -> Tuple[int, float]:
    """
    Runs a single iteration of Independent Cascade (IC) information propagation.
    
    Returns:
        Tuple[int, float]: (Diffusion Depth D_IC, Reach Ratio R_IC)
    """
    n_nodes = g.vcount()
    if n_nodes == 0 or not seed_nodes:
        return 0, 0.0

    activated = set(seed_nodes)
    newly_activated = set(seed_nodes)
    depth = 0

    while newly_activated:
        next_activated = set()
        depth += 1

        for node in newly_activated:
            out_edges = g.incident(node, mode="out")
            for e_idx in out_edges:
                target = g.es[e_idx].target
                if target not in activated and target not in next_activated:
                    p = edge_probabilities[e_idx] if e_idx < len(edge_probabilities) else 0.05
                    if np.random.random() < p:
                        next_activated.add(target)

        activated.update(next_activated)
        newly_activated = next_activated

    reach_ratio = float(len(activated) / n_nodes * 100.0)
    return depth, reach_ratio


def evaluate_diffusion(
    g: ig.Graph,
    weight_attr: str = "hybrid_weight",
    num_simulations: int = 100,
    top_n_seeds: int = 10
) -> Dict[str, float]:
    """
    Runs Monte Carlo Independent Cascade (IC) simulations to measure Diffusion Depth (D_IC)
    and IC Reach Ratio (R_IC %).
    """
    if g is None or g.vcount() == 0:
        return {"L_W": 0.0, "D_IC": 0.0, "R_IC_percent": 0.0}

    # 1. Compute L_W
    l_w = calc_weighted_average_path_length(g, weight_attr)

    # 2. Select top seed nodes by strength
    cw = get_clean_weights(g, weight_attr)
    g_tmp = g.copy()
    g_tmp.es['weight'] = cw
    strengths = g_tmp.strength(weights='weight')
    top_seeds = list(np.argsort(strengths)[::-1][:top_n_seeds])

    # 3. Calibrate edge transmission probabilities
    if "freq" in weight_attr:
        edge_probs = np.full(g.ecount(), 0.05)
    else:
        edge_probs = calibrate_transmission_probabilities(np.array(cw))

    depths = []
    reaches = []

    for _ in range(num_simulations):
        d, r = run_single_ic_simulation(g, top_seeds, edge_probs)
        depths.append(d)
        reaches.append(r)

    return {
        "L_W": l_w,
        "D_IC": float(np.mean(depths)),
        "R_IC_percent": float(np.mean(reaches))
    }

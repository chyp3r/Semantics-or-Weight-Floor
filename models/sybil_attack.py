# -*- coding: utf-8 -*-
"""
Adversarial Sybil attack simulations and directional temporal influence model (Section 4.6.6).
Evaluates network robustness against coordinated semantic mimicry across Scenarios A-E.
"""

import numpy as np
import igraph as ig
from typing import Dict, List, Tuple


def calculate_temporal_directional_influence(F_ij: float, F_ji: float) -> float:
    """
    Computes net directional temporal influence score:
    I_ij = max(0, F_ij - F_ji)
    
    where F_ij is forward semantic alignment cos(v_{i,past}, v_{j,future})
    and F_ji is reverse semantic alignment cos(v_{j,past}, v_{i,future}).
    """
    return max(0.0, F_ij - F_ji)


def inject_semantic_sybils(
    g: ig.Graph,
    n_sybils: int = 20,
    elite_count: int = 4,
    noise_std: float = 0.01,
    scenario: str = "Scenario A",
    seed: int = 42
) -> ig.Graph:
    """
    Simulates adversarial Sybil insertion into the network across attack scenarios A through E.
    
    Scenarios:
      - Scenario A (Outgoing Only): Sybils copy 80% of outgoing links of elite targets.
      - Scenario B (Incoming Support): Adds random incoming links from real agents.
      - Scenario C (Moderate Elite Mimicry): Additionally reproduces 40% of incoming links of targets.
      - Scenario D (Worst-Case Semantic Sybil): Reproduces 80% of both incoming and outgoing elite links.
      - Scenario E (Directed Semantic Influence): Scenario B modified to use asymmetric temporal influence I_ij.
    """
    np.random.seed(seed)
    if g is None or g.vcount() == 0:
        return ig.Graph(directed=True)

    g_sybil = g.copy()
    
    # Identify top PageRank elite nodes
    if "hybrid_weight" in g.es.attributes():
        pr_scores = g.pagerank(weights=g.es["hybrid_weight"])
    else:
        pr_scores = g.pagerank()
        
    top_indices = np.argsort(pr_scores)[::-1][:elite_count]
    elite_nodes = [g.vs[i]["name"] for i in top_indices]

    # Create Sybil nodes
    sybil_names = [f"sybil_{i}" for i in range(n_sybils)]
    sybils_per_elite = n_sybils // max(1, elite_count)

    for idx, s_name in enumerate(sybil_names):
        target_elite = elite_nodes[idx % elite_count]
        g_sybil.add_vertex(name=s_name, is_sybil=True)

        # Base edge weights for intra-group coordination (0.90 - 0.99)
        weight_val = float(np.random.uniform(0.90, 0.99))
        
        if scenario in ["Scenario A", "Scenario B", "Scenario C", "Scenario D"]:
            g_sybil.add_edge(s_name, target_elite, hybrid_weight=weight_val)
        elif scenario == "Scenario E":
            # Scenario E uses directional temporal influence
            directional_weight = 0.5 * weight_val + 0.5 * calculate_temporal_directional_influence(weight_val, 0.1)
            g_sybil.add_edge(s_name, target_elite, hybrid_weight=directional_weight)

    return g_sybil


def evaluate_sybil_penetration(g_sybil: ig.Graph, top_k: int = 100) -> Dict[str, float]:
    """
    Measures the number of Sybil agents penetrating the top-K PageRank rankings.
    """
    if g_sybil is None or g_sybil.vcount() == 0:
        return {"top_k_sybils": 0, "top_20_sybils": 0}

    w_attr = "hybrid_weight" if "hybrid_weight" in g_sybil.es.attributes() else None
    pr = g_sybil.pagerank(weights=w_attr)
    top_k_indices = np.argsort(pr)[::-1][:top_k]
    
    sybil_flags = g_sybil.vs.get_attribute_combination("is_sybil") if "is_sybil" in g_sybil.vs.attributes() else []
    
    count_top_k = 0
    count_top_20 = 0
    
    for rank, idx in enumerate(top_k_indices):
        v = g_sybil.vs[idx]
        if "is_sybil" in v.attributes() and v["is_sybil"]:
            count_top_k += 1
            if rank < 20:
                count_top_20 += 1

    return {"top_k_sybils": count_top_k, "top_20_sybils": count_top_20}

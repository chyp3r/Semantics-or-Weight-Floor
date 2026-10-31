# -*- coding: utf-8 -*-
"""
Definitions for Model A (Frequency-Only), Model B (Hybrid Semantic), and Model C (Degree-Preserving Null Model Pool).
"""

import numpy as np
import igraph as ig
from typing import List


def compute_hybrid_weights(f_ij: np.ndarray, S_ij: np.ndarray, alpha: float = 0.5, gamma: float = 0.5) -> np.ndarray:
    """
    Computes hybrid edge weights combining frequency and semantic similarity:
    W_ij = alpha * f_ij + gamma * S_ij  (where alpha + gamma = 1.0)
    """
    return alpha * f_ij + gamma * S_ij


def generate_degree_preserving_null_graph(
    g: ig.Graph, n_rewires: int = 2, seed: int | None = None
) -> ig.Graph:
    """
    Constructs a stochastic degree-preserving null model (Model C) by randomly rewiring
    communication edges while preserving node in-degree and out-degree distributions.
    
    Args:
        g: Source igraph Graph instance.
        n_rewires: Number of edge rewiring swaps per edge count.
        
    Returns:
        ig.Graph: Randomized null model graph.
    """
    if g is None or g.ecount() == 0:
        return ig.Graph(directed=True)

    g_null = g.copy()
    if seed is not None:
        import random

        ig.set_random_number_generator(random.Random(seed))
    # Exact paper experiment: two rewiring attempts per edge, simple graph.
    g_null.rewire(n=g.ecount() * n_rewires, allowed_edge_types="simple")
    return g_null


def generate_null_model_pool(
    g_base: ig.Graph, pool_size: int = 100, seed: int | None = None
) -> List[ig.Graph]:
    """
    Generates an ensemble pool of degree-preserving randomized null models (Model C).
    """
    seeds = np.random.SeedSequence(seed).spawn(pool_size)
    return [
        generate_degree_preserving_null_graph(g_base, seed=int(s.generate_state(1)[0]))
        for s in seeds
    ]

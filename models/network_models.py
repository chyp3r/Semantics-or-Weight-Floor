# -*- coding: utf-8 -*-
"""
Definitions for Model A (Frequency-Only), Model B (Hybrid Semantic), and Model C (Degree-Preserving Null Model Pool).
"""

import numpy as np
import igraph as ig
from typing import List, Tuple
from temiz.utils.graph_utils import get_clean_weights


def compute_hybrid_weights(f_ij: np.ndarray, S_ij: np.ndarray, alpha: float = 0.5, gamma: float = 0.5) -> np.ndarray:
    """
    Computes hybrid edge weights combining frequency and semantic similarity:
    W_ij = alpha * f_ij + gamma * S_ij  (where alpha + gamma = 1.0)
    """
    return alpha * f_ij + gamma * S_ij


def generate_degree_preserving_null_graph(g: ig.Graph, n_rewires: int = 100) -> ig.Graph:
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
    # Perform degree-preserving edge rewiring
    g_null.rewire(n=g.ecount() * n_rewires, mode="degree")
    return g_null


def generate_null_model_pool(g_base: ig.Graph, pool_size: int = 100) -> List[ig.Graph]:
    """
    Generates an ensemble pool of degree-preserving randomized null models (Model C).
    """
    return [generate_degree_preserving_null_graph(g_base) for _ in range(pool_size)]

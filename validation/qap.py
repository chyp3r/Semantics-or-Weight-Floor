# -*- coding: utf-8 -*-
"""
Quadratic Assignment Procedure (QAP) structural correlation and placebo ablation model (Section 4.6.3).
Generates empirical null correlation distributions for Figures 11 & 12.
"""

import numpy as np
import igraph as ig
from typing import Dict, Any, Tuple
from scipy.stats import pearsonr


def get_adjacency_matrix_sparse(g: ig.Graph, weight_attr: str) -> np.ndarray:
    """
    Extracts dense weight adjacency matrix for QAP correlation computation.
    """
    if g is None or g.vcount() == 0:
        return np.array([[]])

    n = g.vcount()
    adj = np.zeros((n, n), dtype=float)
    cw = g.es[weight_attr] if weight_attr in g.es.attributes() else [1.0] * g.ecount()

    for idx, e in enumerate(g.es):
        adj[e.source, e.target] = float(cw[idx])

    return adj


def run_qap_correlation(
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
    n_permutations: int = 1000
) -> Dict[str, Any]:
    """
    Performs Quadratic Assignment Procedure (QAP) correlation test between two relational matrices.
    
    Returns:
        Dict: Observed correlation r_obs, null distribution, z-score, empirical p-value.
    """
    if matrix_a.shape != matrix_b.shape or matrix_a.size == 0:
        return {"r_obs": 0.0, "p_val": 1.0, "z_score": 0.0, "null_distribution": np.array([])}

    vec_a = matrix_a.flatten()
    vec_b = matrix_b.flatten()

    r_obs, _ = pearsonr(vec_a, vec_b)
    if np.isnan(r_obs):
        r_obs = 0.0

    null_corrs = []
    n = matrix_a.shape[0]

    for _ in range(n_permutations):
        perm = np.random.permutation(n)
        matrix_b_perm = matrix_b[np.ix_(perm, perm)]
        vec_b_perm = matrix_b_perm.flatten()

        r_null, _ = pearsonr(vec_a, vec_b_perm)
        null_corrs.append(r_null if not np.isnan(r_null) else 0.0)

    null_corrs = np.array(null_corrs)
    mean_null = np.mean(null_corrs)
    std_null = np.std(null_corrs)

    z_score = (r_obs - mean_null) / std_null if std_null > 0 else 0.0
    p_val = (np.sum(np.abs(null_corrs) >= np.abs(r_obs)) + 1) / (n_permutations + 1)

    return {
        "r_obs": float(r_obs),
        "p_val": float(p_val),
        "z_score": float(z_score),
        "null_distribution": null_corrs
    }


def generate_placebo_ablation_matrix(matrix_freq: np.ndarray, matrix_hybrid: np.ndarray) -> np.ndarray:
    """
    Constructs a Placebo Ablation Control model by preserving frequency backbone
    and randomly shuffling semantic weights across node pairs.
    """
    placebo = matrix_freq.copy()
    non_zero_indices = np.where(placebo > 0)
    shuffled_weights = np.random.permutation(matrix_hybrid[non_zero_indices])
    placebo[non_zero_indices] = shuffled_weights
    return placebo

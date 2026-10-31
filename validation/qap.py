# -*- coding: utf-8 -*-
"""QAP implementation and figure snapshot used in deneyler.py."""

from typing import Any, Dict

import igraph as ig
import numpy as np
import scipy.sparse as sp


PAPER_QAP_RESULTS = {
    "Early_AvsB": {"obs": 0.47727, "null_mean": 0.00163, "z": 1124.74},
    "Early_AvsPlacebo": {"obs": 0.71041, "null_mean": 0.00746, "z": 609.63},
    "Dev_AvsB": {"obs": 0.56205, "null_mean": 0.00858, "z": 1628.79},
    "Dev_AvsPlacebo": {"obs": 0.64387, "null_mean": 0.04000, "z": 480.71},
}


def run_fast_sparse_qap(
    g_a: ig.Graph,
    g_b: ig.Graph,
    attr_a: str = "freq_weight",
    attr_b: str = "hybrid_weight",
    permutations: int = 10000,
    seed: int | None = None,
) -> Dict[str, Any]:
    """Mirror the sparse QAP cell used for the paper figures.

    As in the Colab experiment, the edge coordinates come from Model A and the
    Model B weight vector is assumed to have the same row order.
    """
    if seed is not None:
        np.random.seed(seed)
    n = g_a.vcount()
    n_sq = float(n * n)

    def weights(graph, attr):
        return np.asarray([
            edge[attr] if edge[attr] is not None and not np.isnan(edge[attr]) else 0.0
            for edge in graph.es
        ])

    edges = np.asarray(g_a.get_edgelist())
    w_a = weights(g_a, attr_a)
    w_b = weights(g_b, attr_b)
    a = sp.csr_matrix((w_a, (edges[:, 0], edges[:, 1])), shape=(n, n))
    b = sp.csr_matrix((w_b, (edges[:, 0], edges[:, 1])), shape=(n, n))

    mean_a, mean_b = a.sum() / n_sq, b.sum() / n_sq
    var_a = (a.power(2).sum() / n_sq) - mean_a ** 2
    var_b = (b.power(2).sum() / n_sq) - mean_b ** 2
    if var_a <= 0 or var_b <= 0:
        return {"Obs_Corr": 0.0, "Null_Mean": 0.0, "Z_Score": 0.0,
                "p_Val": 1.0, "Null_Dist": []}

    std_a, std_b = np.sqrt(var_a), np.sqrt(var_b)
    observed = ((a.multiply(b).sum() / n_sq) - mean_a * mean_b) / (std_a * std_b)
    null = np.empty(permutations, dtype=float)
    for index in range(permutations):
        permutation = np.random.permutation(n)
        b_permuted = b[permutation, :][:, permutation]
        null[index] = (
            (a.multiply(b_permuted).sum() / n_sq) - mean_a * mean_b
        ) / (std_a * std_b)

    null_mean = float(np.mean(null))
    null_std = float(np.std(null))
    return {
        "Obs_Corr": float(observed),
        "Null_Mean": null_mean,
        "Z_Score": float((observed - null_mean) / null_std) if null_std else 0.0,
        "p_Val": float((np.sum(null >= observed) + 1) / (permutations + 1)),
        "Null_Dist": null.tolist(),
    }


def paper_qap_snapshot() -> Dict[str, Dict[str, float]]:
    """Return the exact QAP numbers embedded in the paper figure cell."""
    return {key: value.copy() for key, value in PAPER_QAP_RESULTS.items()}

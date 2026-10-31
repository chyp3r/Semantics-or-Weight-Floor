# -*- coding: utf-8 -*-
r"""
Embedding-Encoder Robustness calculations (Section 4.6.5 - Tables 4 & 5).
Measures Spearman rank correlation rho, Kendall tau_b, top-K Jaccard overlap (J1, J5, J10),
and matrix QAP correlation across Qwen3-0.6B, Multilingual-E5-Large, and BGE-M3 encoders.
"""

import numpy as np
from scipy.stats import spearmanr, kendalltau
from typing import Dict, Any, List


def calc_jaccard_overlap(list_a: List[str], list_b: List[str]) -> float:
    r"""
    Computes Jaccard overlap ratio between top-K edge subsets:
    J_k(a, b) = |T_k^{(a)} \cap T_k^{(b)}| / |T_k^{(a)} \cup T_k^{(b)}|
    """
    set_a = set(list_a)
    set_b = set(list_b)
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return float(intersection / union) if union > 0 else 0.0


def calculate_cross_encoder_agreement(
    scores_encoder_a: np.ndarray,
    scores_encoder_b: np.ndarray,
    edge_names: List[str] = None
) -> Dict[str, float]:
    """
    Computes pairwise rank and strong-tie agreement metrics corresponding to Table 4:
      - Spearman rho
      - Kendall tau_b
      - Jaccard overlap at 1% (J1), 5% (J5), 10% (J10)
    """
    if len(scores_encoder_a) == 0 or len(scores_encoder_b) == 0:
        return {"rho": 0.0, "tau_b": 0.0, "J1": 0.0, "J5": 0.0, "J10": 0.0}

    rho, _ = spearmanr(scores_encoder_a, scores_encoder_b)
    tau_b, _ = kendalltau(scores_encoder_a, scores_encoder_b)

    if edge_names is None:
        edge_names = [f"edge_{i}" for i in range(len(scores_encoder_a))]

    n_edges = len(scores_encoder_a)
    top_1_k = max(1, int(n_edges * 0.01))
    top_5_k = max(1, int(n_edges * 0.05))
    top_10_k = max(1, int(n_edges * 0.10))

    idx_a_sorted = np.argsort(scores_encoder_a)[::-1]
    idx_b_sorted = np.argsort(scores_encoder_b)[::-1]

    top_1_a = [edge_names[i] for i in idx_a_sorted[:top_1_k]]
    top_1_b = [edge_names[i] for i in idx_b_sorted[:top_1_k]]
    j1 = calc_jaccard_overlap(top_1_a, top_1_b)

    top_5_a = [edge_names[i] for i in idx_a_sorted[:top_5_k]]
    top_5_b = [edge_names[i] for i in idx_b_sorted[:top_5_k]]
    j5 = calc_jaccard_overlap(top_5_a, top_5_b)

    top_10_a = [edge_names[i] for i in idx_a_sorted[:top_10_k]]
    top_10_b = [edge_names[i] for i in idx_b_sorted[:top_10_k]]
    j10 = calc_jaccard_overlap(top_10_a, top_10_b)

    return {
        "rho": float(rho) if not np.isnan(rho) else 0.0,
        "tau_b": float(tau_b) if not np.isnan(tau_b) else 0.0,
        "J1": float(j1),
        "J5": float(j5),
        "J10": float(j10)
    }

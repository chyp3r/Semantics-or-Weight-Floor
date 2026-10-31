# -*- coding: utf-8 -*-
"""
Statistical significance testing, z-score, 95% confidence interval estimation,
and null model convergence diagnostics (Section 4.6.1 & 4.6.2 - Table 3 & Figure 10).
"""

import numpy as np
import igraph as ig
from typing import Dict, List, Tuple, Callable, Any
from models.network_models import generate_degree_preserving_null_graph


def run_statistical_significance_test(
    g_observed: ig.Graph,
    metric_func: Callable[[ig.Graph, str], float],
    weight_attr: str = "hybrid_weight",
    n_permutations: int = 100,
    seed: int | None = 42,
) -> Dict[str, Any]:
    """
    Computes statistical significance metrics (z-score, empirical p-value, 95% CI)
    by comparing observed metric value against degree-preserving null models (Table 3).
    """
    if g_observed is None or g_observed.vcount() == 0:
        return {"observed": 0.0, "null_mean": 0.0, "z_score": 0.0, "p_value": 1.0, "ci_95": [0.0, 0.0]}

    obs_val = metric_func(g_observed, weight_attr)
    null_vals = []
    seeds = np.random.SeedSequence(seed).spawn(n_permutations)

    for child_seed in seeds:
        g_null = generate_degree_preserving_null_graph(
            g_observed,
            n_rewires=2,
            seed=int(child_seed.generate_state(1)[0]),
        )
        null_vals.append(metric_func(g_null, weight_attr))

    null_vals = np.array(null_vals)
    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals))

    z_score = float((obs_val - null_mean) / null_std) if null_std > 0 else 0.0
    extreme = np.count_nonzero(null_vals >= obs_val)
    p_value = float((extreme + 1) / (n_permutations + 1))
    ci_95 = [float(np.percentile(null_vals, 2.5)), float(np.percentile(null_vals, 97.5))]

    return {
        "observed": float(obs_val),
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
        "ci_95": ci_95
    }


def run_convergence_diagnostic(
    g_observed: ig.Graph,
    metric_funcs: Dict[str, Callable[[ig.Graph, str], float]],
    weight_attr: str = "hybrid_weight",
    max_permutations: int = 100,
    seed: int | None = 42,
) -> Dict[str, List[float]]:
    """
    Evaluates cumulative running stats across N permutations to confirm stability
    for Figure 10 (Convergence analysis of macro-structural metrics Q, Phi_W, h_W).
    """
    history = {name: [] for name in metric_funcs.keys()}
    running_sums = {name: 0.0 for name in metric_funcs.keys()}

    seeds = np.random.SeedSequence(seed).spawn(max_permutations)
    for i, child_seed in enumerate(seeds, start=1):
        g_null = generate_degree_preserving_null_graph(
            g_observed,
            n_rewires=2,
            seed=int(child_seed.generate_state(1)[0]),
        )
        for name, func in metric_funcs.items():
            val = func(g_null, weight_attr)
            running_sums[name] += val
            history[name].append(running_sums[name] / i)

    return history

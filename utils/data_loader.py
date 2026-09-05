# -*- coding: utf-8 -*-
"""
Data loader module for reading parquet files and generating synthetic benchmark data
when local dataset paths are set to placeholders.
"""

import os
import pandas as pd
import numpy as np
import igraph as ig
from typing import Dict, Tuple

from temiz.config import DATASET_PATHS, RANDOM_SEED
from temiz.utils.graph_utils import build_graph_safe


def load_dataset_by_key(key: str) -> pd.DataFrame:
    """
    Loads a parquet dataset by key from config DATASET_PATHS.
    Returns an empty DataFrame if path is placeholder or file does not exist.
    """
    path = DATASET_PATHS.get(key, "")
    if path and not path.startswith("PATH_TO_") and os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def load_all_graphs() -> Dict[str, ig.Graph]:
    """
    Loads all graphs specified in DATASET_PATHS.
    If actual files are missing, returns synthetic benchmark graphs for testing code logic.
    """
    graphs = {}
    has_any_file = False

    for key, path in DATASET_PATHS.items():
        if path and not path.startswith("PATH_TO_") and os.path.exists(path):
            df = pd.read_parquet(path)
            has_any_file = True
            w_col = 'freq_weight' if 'freq' in key else 'hybrid_weight'
            graphs[key] = build_graph_safe(df, w_col)

    if not has_any_file:
        print("⚠️ Data files not found (using path placeholders). Generating synthetic benchmark graphs for demonstration.")
        return generate_synthetic_graphs()

    return graphs


def generate_synthetic_graphs() -> Dict[str, ig.Graph]:
    """
    Generates synthetic directed scale-free benchmark graphs for Early and Development phases.
    Allows pipeline execution without requiring external datasets.
    """
    np.random.seed(RANDOM_SEED)

    def create_demo_graph(n_nodes=200, m_edges=3, seed=42):
        g = ig.Graph.Barabasi(n=n_nodes, m=m_edges, directed=True)
        g.vs["name"] = [f"agent_{i}" for i in range(n_nodes)]
        
        # Add synthetic weights
        freq_weights = np.random.exponential(scale=0.2, size=g.ecount())
        freq_weights = np.clip(freq_weights, 0.01, 1.0)
        
        sim_weights = np.random.beta(a=2, b=5, size=g.ecount())
        hybrid_weights = 0.5 * freq_weights + 0.5 * sim_weights
        
        g.es["freq_weight"] = freq_weights
        g.es["hybrid_weight"] = hybrid_weights
        return g

    graphs = {
        "early_freq": create_demo_graph(n_nodes=150, m_edges=3, seed=42),
        "early_hybrid": create_demo_graph(n_nodes=150, m_edges=3, seed=42),
        "dev_freq": create_demo_graph(n_nodes=300, m_edges=5, seed=43),
        "dev_hybrid": create_demo_graph(n_nodes=300, m_edges=5, seed=43),
        
        "alpha75gama25_early": create_demo_graph(n_nodes=150, m_edges=3, seed=44),
        "alpha25gama75_early": create_demo_graph(n_nodes=150, m_edges=3, seed=45),
        "alpha0gama100_early": create_demo_graph(n_nodes=150, m_edges=3, seed=46),
        
        "alpha75gama25_dev": create_demo_graph(n_nodes=300, m_edges=5, seed=47),
        "alpha25gama75_dev": create_demo_graph(n_nodes=300, m_edges=5, seed=48),
        "alpha0gama100_dev": create_demo_graph(n_nodes=300, m_edges=5, seed=49),
    }
    return graphs

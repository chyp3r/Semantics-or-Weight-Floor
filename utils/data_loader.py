# -*- coding: utf-8 -*-
"""Load the exact edge parquet files used by deneyler.py."""

import os
from typing import Dict

import igraph as ig
import pandas as pd

from config import DATASET_PATHS
from utils.graph_utils import build_graph_safe


def load_dataset_by_key(key: str) -> pd.DataFrame:
    path = DATASET_PATHS.get(key, "")
    if path and os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def load_all_graphs() -> Dict[str, ig.Graph]:
    """Build Model A/B and saved sensitivity graphs exactly as in the notebook."""
    graphs: Dict[str, ig.Graph] = {}
    for key in DATASET_PATHS:
        frame = load_dataset_by_key(key)
        weight_col = "freq_weight" if key in {"early_freq", "dev_freq"} else "hybrid_weight"
        graphs[key] = build_graph_safe(frame, weight_col)
    return graphs

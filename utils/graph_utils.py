# -*- coding: utf-8 -*-
"""
Graph utility functions for constructing igraph Graph objects and normalizing edge weights.
"""

import numpy as np
import igraph as ig
import pandas as pd


def build_graph_safe(df: pd.DataFrame, weight_col: str) -> ig.Graph:
    """
    Constructs a directed igraph Graph object from a Pandas DataFrame without C-engine index errors.
    
    Args:
        df: Input DataFrame containing source_author_id, target_author_id, and weight_col.
        weight_col: Column name to use for edge weights.
        
    Returns:
        ig.Graph: Directed igraph Graph instance with string vertex names.
    """
    if df is None or df.empty or weight_col not in df.columns:
        return ig.Graph(directed=True)

    # This intentionally mirrors deneyler.py: each paper graph carries only
    # the weight column used in that experiment.
    df_clean = df[["source_author_id", "target_author_id", weight_col]].copy()
    df_clean[weight_col] = df_clean[weight_col].fillna(0.0).astype(float)

    # use_vids=False ensures string IDs are converted into node vertex names
    return ig.Graph.DataFrame(df_clean, directed=True, use_vids=False)


def get_clean_weights(g: ig.Graph, weight_attr: str) -> list:
    """
    Mirrors the helper used in deneyler.py. Missing/NaN weights become 1.0.
    """
    if g is None or g.ecount() == 0:
        return []
    if weight_attr and weight_attr in g.es.attributes():
        return [
            float(weight) if weight is not None and not np.isnan(weight) else 1.0
            for weight in g.es[weight_attr]
        ]
    return [1.0] * g.ecount()


def get_clean_distances(g: ig.Graph, weight_attr: str, regularizer: float = 1e-9) -> list:
    """
    Converts edge weights into effective distance representations for path length calculations:
    d_ij = 1 / max(W_ij, regularizer)
    """
    weights = get_clean_weights(g, weight_attr)
    return [1.0 / (w + regularizer) for w in weights]


def log_minmax_normalize(series: pd.Series) -> pd.Series:
    """
    Applies logarithmic scaling and min-max normalization to raw interaction counts:
    f_ij = [log(1 + c_ij) - min log(1 + c_uv)] / [max log(1 + c_uv) - min log(1 + c_uv)]
    """
    counts = pd.to_numeric(series, errors="coerce")
    if counts.isna().any() or (~np.isfinite(counts)).any() or (counts < 0).any():
        raise ValueError("Interaction counts must be finite and non-negative")
    log_vals = np.log1p(counts.astype(float))
    min_v = log_vals.min()
    max_v = log_vals.max()
    if max_v - min_v == 0:
        return pd.Series(0.0, index=series.index)
    return (log_vals - min_v) / (max_v - min_v)

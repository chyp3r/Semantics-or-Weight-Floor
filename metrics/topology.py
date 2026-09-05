# -*- coding: utf-8 -*-
"""
Topological metric calculations for Table 1 and degree distribution power-law analysis.
"""

import numpy as np
import igraph as ig
from typing import Dict, Any


def calculate_topological_metrics(g: ig.Graph) -> Dict[str, Any]:
    """
    Computes standard unweighted macro-topological metrics corresponding to Table 1:
      - Nodes (N), Edges (E)
      - Giant Connected Component (GCC %)
      - Network Density
      - Average Degree (<k>)
      - Network Diameter
      - Average Path Length
      - Maximum K-Core
      - Self-loops & Isolates
    """
    if g is None or g.vcount() == 0:
        return {
            "nodes": 0, "edges": 0, "gcc_percent": 0.0, "density": 0.0,
            "avg_degree": 0.0, "diameter": 0, "avg_path_length": 0.0,
            "max_k_core": 0, "self_loops": 0, "isolates": 0
        }

    n_nodes = g.vcount()
    n_edges = g.ecount()

    # Giant Connected Component (GCC)
    components = g.connected_components(mode="weak")
    gcc_size = max([len(c) for c in components]) if len(components) > 0 else 0
    gcc_percent = (gcc_size / n_nodes * 100.0) if n_nodes > 0 else 0.0

    # Density & Average degree
    density = g.density(loops=False)
    avg_degree = (2.0 * n_edges / n_nodes) if n_nodes > 0 else 0.0

    # Diameter and Average Path Length
    diameter = g.diameter(directed=True, unconn=True)
    avg_path_length = g.average_path_length(directed=True, unconn=True)

    # Cohesion & Noise
    coreness = g.coreness(mode="all")
    max_k_core = max(coreness) if len(coreness) > 0 else 0

    self_loops = sum([1 for e in g.es if e.source == e.target])
    degrees = g.degree(mode="all")
    isolates = sum([1 for d in degrees if d == 0])

    return {
        "nodes": n_nodes,
        "edges": n_edges,
        "gcc_percent": round(gcc_percent, 2),
        "density": round(density, 6),
        "avg_degree": round(avg_degree, 2),
        "diameter": diameter,
        "avg_path_length": round(avg_path_length, 2),
        "max_k_core": max_k_core,
        "self_loops": self_loops,
        "isolates": isolates
    }


def calculate_degree_distributions(g: ig.Graph) -> Dict[str, np.ndarray]:
    """
    Extracts in-degree and out-degree sequences for power-law analysis (Figure 3).
    """
    if g is None or g.vcount() == 0:
        return {"in_degrees": np.array([]), "out_degrees": np.array([])}

    in_deg = np.array(g.indegree())
    out_deg = np.array(g.outdegree())
    return {"in_degrees": in_deg, "out_degrees": out_deg}

# -*- coding: utf-8 -*-
"""Run the same metric definitions and saved sensitivity inputs as deneyler.py."""

from pathlib import Path

import pandas as pd

from config import OUTPUT_DIR
from metrics.cohesion import calculate_cohesion_metrics
from metrics.hierarchy import calculate_hierarchy_metrics
from metrics.topology import calculate_topological_metrics
from utils.data_loader import load_all_graphs
from validation.qap import paper_qap_snapshot
from validation.sensitivity import calculate_paper_sensitivity


def _require_graphs(graphs, keys):
    missing = [key for key in keys if graphs.get(key) is None or graphs[key].vcount() == 0]
    if missing:
        raise FileNotFoundError(
            f"Paper parquet files could not be loaded for: {missing}. "
            "Set MOLTBOOK_DATA_DIR to the original moltbook_project directory."
        )


def run_all_experiments():
    print("=" * 72)
    print("MECHANISTIC THEORY OF ARTIFICIAL SOCIALITY — PAPER REPRODUCTION")
    print("Metric implementations mirror deneyler.py.")
    print("=" * 72)

    graphs = load_all_graphs()
    base_keys = ["early_freq", "early_hybrid", "dev_freq", "dev_hybrid"]
    _require_graphs(graphs, base_keys)

    print("\nTABLE 1 — TOPOLOGICAL EVOLUTION")
    topology = pd.DataFrame({
        "Early": calculate_topological_metrics(graphs["early_freq"]),
        "Development": calculate_topological_metrics(graphs["dev_freq"]),
    })
    print(topology.to_string())

    print("\nH1 — COHESION")
    cohesion_rows = []
    for phase, model, key, weight in [
        ("Early", "A", "early_freq", "freq_weight"),
        ("Early", "B", "early_hybrid", "hybrid_weight"),
        ("Development", "A", "dev_freq", "freq_weight"),
        ("Development", "B", "dev_hybrid", "hybrid_weight"),
    ]:
        cohesion_rows.append({
            "Phase": phase, "Model": model,
            **calculate_cohesion_metrics(graphs[key], weight),
        })
    print(pd.DataFrame(cohesion_rows).to_string(index=False))

    print("\nH2 — HIERARCHY")
    hierarchy_rows = []
    for phase, model, key, weight in [
        ("Early", "A", "early_freq", "freq_weight"),
        ("Early", "B", "early_hybrid", "hybrid_weight"),
        ("Development", "A", "dev_freq", "freq_weight"),
        ("Development", "B", "dev_hybrid", "hybrid_weight"),
    ]:
        hierarchy_rows.append({
            "Phase": phase, "Model": model,
            **calculate_hierarchy_metrics(graphs[key], weight),
        })
    print(pd.DataFrame(hierarchy_rows).to_string(index=False))

    print("\nALPHA–GAMMA SENSITIVITY")
    sensitivity = pd.DataFrame(calculate_paper_sensitivity(graphs))
    print(sensitivity.to_string(index=False))
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    sensitivity_path = output_dir / "moltbook_alpha_gamma_spectrum.csv"
    sensitivity.to_csv(sensitivity_path, index=False)
    print(f"Saved: {sensitivity_path}")

    # The original Colab figure cell used these exact embedded values.
    print("\nQAP — PAPER FIGURE SNAPSHOT")
    qap = pd.DataFrame(paper_qap_snapshot()).T
    print(qap.to_string())

    print("\nPaper reproduction calculations completed.")
    return {
        "topology": topology,
        "cohesion": pd.DataFrame(cohesion_rows),
        "hierarchy": pd.DataFrame(hierarchy_rows),
        "sensitivity": sensitivity,
        "qap": qap,
    }


if __name__ == "__main__":
    run_all_experiments()

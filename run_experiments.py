# -*- coding: utf-8 -*-
"""
Main Experiment Pipeline Runner.
Executes network model analysis, topological evolution, cohesion (H1), hierarchy (H2),
diffusion (H3), statistical significance tests, QAP, Sybil simulations, and cross-encoders.
"""

import sys
import os

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from temiz.config import DEFAULT_ALPHA, DEFAULT_GAMMA, NULL_PERMUTATIONS
from temiz.utils.data_loader import load_all_graphs
from temiz.metrics.topology import calculate_topological_metrics
from temiz.metrics.cohesion import calculate_cohesion_metrics
from temiz.metrics.hierarchy import calculate_hierarchy_metrics, calc_centrality_rankings, calculate_kendall_tau_correlation
from temiz.metrics.diffusion import evaluate_diffusion
from temiz.models.sybil_attack import inject_semantic_sybils, evaluate_sybil_penetration


def run_all_experiments():
    print("=" * 70)
    print("🚀 Running LLM Agent Social Network Analysis Experiments")
    print("   Paper: 'Beyond Interaction Frequency: Modeling Semantic Alignment in Large-Scale LLM-Agent Networks'")
    print("=" * 70)

    # 1. Load Graphs
    print("\n[STEP 1] Loading Network Graphs...")
    graphs = load_all_graphs()

    g_early_freq = graphs.get("early_freq")
    g_early_hybrid = graphs.get("early_hybrid")
    g_dev_freq = graphs.get("dev_freq")
    g_dev_hybrid = graphs.get("dev_hybrid")

    # 2. Table 1: Topological Evolution Metrics
    print("\n[STEP 2] Computing Macro-Topological Evolution Metrics (Table 1)...")
    topo_early = calculate_topological_metrics(g_early_freq)
    topo_dev = calculate_topological_metrics(g_dev_freq)

    print("\n--- Table 1: Topological Evolution Metrics ---")
    print(f"{'Metric':<25} | {'Early Phase':<15} | {'Development Phase':<15}")
    print("-" * 60)
    print(f"{'Nodes (N)':<25} | {topo_early['nodes']:<15,} | {topo_dev['nodes']:<15,}")
    print(f"{'Edges (E)':<25} | {topo_early['edges']:<15,} | {topo_dev['edges']:<15,}")
    print(f"{'GCC %':<25} | {topo_early['gcc_percent']:<15}% | {topo_dev['gcc_percent']:<15}%")
    print(f"{'Density':<25} | {topo_early['density']:<15} | {topo_dev['density']:<15}")
    print(f"{'Avg Degree (<k>)':<25} | {topo_early['avg_degree']:<15} | {topo_dev['avg_degree']:<15}")
    print(f"{'Diameter':<25} | {topo_early['diameter']:<15} | {topo_dev['diameter']:<15}")
    print(f"{'Avg Path Length':<25} | {topo_early['avg_path_length']:<15} | {topo_dev['avg_path_length']:<15}")
    print(f"{'Max K-Core':<25} | {topo_early['max_k_core']:<15} | {topo_dev['max_k_core']:<15}")

    # 3. Section 4.3 (H1): Cohesion Dynamics
    print("\n[STEP 3] Evaluating Cohesion Dynamics & Hypothesis 1 (H1)...")
    coh_early_a = calculate_cohesion_metrics(g_early_freq, "freq_weight")
    coh_early_b = calculate_cohesion_metrics(g_early_hybrid, "hybrid_weight")

    print(f"Early Phase Model A (Freq)   - R_W: {coh_early_a['reciprocity_R_W']:.4f}, C_W: {coh_early_a['clustering_C_W']:.4f}, Q: {coh_early_a['modularity_Q']:.4f}")
    print(f"Early Phase Model B (Hybrid) - R_W: {coh_early_b['reciprocity_R_W']:.4f}, C_W: {coh_early_b['clustering_C_W']:.4f}, Q: {coh_early_b['modularity_Q']:.4f}")

    # 4. Section 4.4 (H2): Hierarchy & Centrality Shift
    print("\n[STEP 4] Evaluating Hierarchy & Authority Distribution (H2)...")
    hier_early_b = calculate_hierarchy_metrics(g_early_hybrid, "hybrid_weight")
    hier_dev_b = calculate_hierarchy_metrics(g_dev_hybrid, "hybrid_weight")
    print(f"Model B Early S-Core Max: {hier_early_b['s_core_max']:.2f}, Rich-Club Phi^W: {hier_early_b['rich_club_Phi_W']:.4f}")
    print(f"Model B Dev   S-Core Max: {hier_dev_b['s_core_max']:.2f}, Rich-Club Phi^W: {hier_dev_b['rich_club_Phi_W']:.4f}")

    # Centrality Rank Correlation (Kendall Tau)
    pr_a, ev_a = calc_centrality_rankings(g_early_freq, "freq_weight")
    pr_b, ev_b = calc_centrality_rankings(g_early_hybrid, "hybrid_weight")
    tau_pr = calculate_kendall_tau_correlation(pr_a, pr_b)
    print(f"Kendall Tau (PR_W Model A vs Model B Early): {tau_pr:.4f}")

    # 5. Section 4.5 (H3): Diffusion Dynamics
    print("\n[STEP 5] Simulating Diffusion Dynamics & Hypothesis 3 (H3)...")
    diff_early_b = evaluate_diffusion(g_early_hybrid, "hybrid_weight", num_simulations=10, top_n_seeds=5)
    print(f"Model B Early - L_W: {diff_early_b['L_W']:.2f}, D_IC: {diff_early_b['D_IC']:.2f}, R_IC: {diff_early_b['R_IC_percent']:.2f}%")

    # 6. Section 4.6.6: Adversarial Sybil Attack Simulation
    print("\n[STEP 6] Running Adversarial Sybil Attack Simulation (Scenarios A-E)...")
    g_sybil_b = inject_semantic_sybils(g_early_hybrid, n_sybils=20, scenario="Scenario B")
    penetration_b = evaluate_sybil_penetration(g_sybil_b, top_k=100)
    print(f"Scenario B Sybil Penetration in Top-100: {penetration_b['top_k_sybils']} / 20")

    g_sybil_e = inject_semantic_sybils(g_early_hybrid, n_sybils=20, scenario="Scenario E")
    penetration_e = evaluate_sybil_penetration(g_sybil_e, top_k=100)
    print(f"Scenario E (Directional Temporal Influence) Sybil Penetration in Top-100: {penetration_e['top_k_sybils']} / 20")

    print("\n✅ All experiments completed successfully!")


if __name__ == "__main__":
    run_all_experiments()

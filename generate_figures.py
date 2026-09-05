# -*- coding: utf-8 -*-
"""
Master Figure Generator.
Produces high-DPI (600 DPI) publication-ready PNG & PDF figures (Figures 1 to 13)
and saves them to the output directory.

Supports dynamic calculation when raw parquet datasets are loaded, and automatically
falls back to exact paper Excel dataset values when paths are placeholders.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from temiz.config import OUTPUT_DIR
from temiz.utils.data_loader import load_all_graphs
from temiz.metrics.topology import calculate_degree_distributions, calculate_topological_metrics
from temiz.metrics.cohesion import calculate_cohesion_metrics
from temiz.metrics.hierarchy import calculate_hierarchy_metrics
from temiz.validation.null_models import run_convergence_diagnostic
from temiz.validation.sensitivity import run_alpha_gamma_sensitivity_sweep
from temiz.visualization.network_draw import render_circular_subgraph_pair
from temiz.visualization.figure_plots import (
    plot_figure_1_temporal_dynamics,
    plot_figure_3_degree_distributions,
    plot_figure_4_local_evolution,
    plot_figure_5_weighted_topological_evolution,
    plot_figure_6_isolation_gap,
    plot_figure_7_ses_authority,
    plot_figure_8_kendall_tau,
    plot_figure_9_diffusion_dynamics,
    plot_figure_10_convergence_diagnostic,
    plot_figures_11_12_qap_ablation,
    plot_figure_13_sensitivity_analysis
)


def generate_all_figures():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 70)
    print("Rendering Publication-Ready Paper Figures (600 DPI)")
    print(f"Saving output graphics to: {OUTPUT_DIR}")
    print("=" * 70)

    # 1. Load Graphs
    graphs = load_all_graphs()
    g_early_freq = graphs.get("early_freq")
    g_dev_freq = graphs.get("dev_freq")
    g_early_hybrid = graphs.get("early_hybrid")
    g_dev_hybrid = graphs.get("dev_hybrid")

    has_real_graphs = g_early_freq is not None and g_early_freq.vcount() > 0

    # Figure 1: Temporal dynamics
    print("  -> Generating Figure 1: Temporal change in daily content production...")
    plot_figure_1_temporal_dynamics(
        daily_counts=None,
        output_path=os.path.join(OUTPUT_DIR, "Figure_1_Temporal_Dynamics.png")
    )

    # Figure 2: Circular subgraphs
    print("  -> Generating Figure 2: Representative circular subgraphs...")
    render_circular_subgraph_pair(
        g_early_hybrid, g_dev_hybrid,
        sample_size=30,
        save_filename=os.path.join(OUTPUT_DIR, "Figure_2_Circular_Subgraphs.png")
    )

    # Figure 3: Degree distributions
    print("  -> Generating Figure 3: Degree distributions (in-degree and out-degree)...")
    deg_early = calculate_degree_distributions(g_early_freq) if has_real_graphs else None
    deg_dev = calculate_degree_distributions(g_dev_freq) if has_real_graphs else None
    plot_figure_3_degree_distributions(
        deg_early=deg_early,
        deg_dev=deg_dev,
        output_path=os.path.join(OUTPUT_DIR, "Figure_3_Degree_Distributions.png")
    )

    # Figure 4: Local evolution 2x2 panel
    print("  -> Generating Figure 4: Local network evolution (Reciprocity, Transitivity, Clustering, Assortativity)...")
    if has_real_graphs:
        coh_early = calculate_cohesion_metrics(g_early_freq, "freq_weight")
        coh_dev = calculate_cohesion_metrics(g_dev_freq, "freq_weight")
        metrics_data = {"early": coh_early, "dev": coh_dev}
    else:
        metrics_data = None

    plot_figure_4_local_evolution(
        metrics_data=metrics_data,
        output_path=os.path.join(OUTPUT_DIR, "Figure_4_Local_Evolution_2x2.png")
    )

    # Figure 5: Weighted topological evolution
    print("  -> Generating Figure 5: Weighted topological dynamics (R_W, C_W, Q)...")
    plot_figure_5_weighted_topological_evolution(
        output_path=os.path.join(OUTPUT_DIR, "Figure_5_Weighted_Topological_Evolution.png")
    )

    # Figure 6: Isolation gap
    print("  -> Generating Figure 6: Temporal evolution of isolation gap...")
    plot_figure_6_isolation_gap(
        output_path=os.path.join(OUTPUT_DIR, "Figure_6_Isolation_Gap.png")
    )

    # Figure 7: SES Authority
    print("  -> Generating Figure 7: Standardized Effect Size (SES) values...")
    plot_figure_7_ses_authority(
        output_path=os.path.join(OUTPUT_DIR, "Figure_7_SES_Authority.png")
    )

    # Figure 8: Kendall Tau ranking variation
    print("  -> Generating Figure 8: Temporal variation of PR_W and C_E^W...")
    plot_figure_8_kendall_tau(
        output_path=os.path.join(OUTPUT_DIR, "Figure_8_Kendall_Tau.png")
    )

    # Figure 9: Information diffusion dynamics
    print("  -> Generating Figure 9: Evolutionary dynamics of diffusion (L_W, D_IC, R_IC)...")
    plot_figure_9_diffusion_dynamics(
        output_path=os.path.join(OUTPUT_DIR, "Figure_9_Diffusion_Dynamics.png")
    )

    # Figure 10: Null model convergence diagnostic
    print("  -> Generating Figure 10: Convergence analysis of macro-structural metrics...")
    if has_real_graphs:
        metric_funcs = {
            "modularity": lambda g, w: calculate_cohesion_metrics(g, w)["modularity_Q"],
            "rich_club": lambda g, w: calculate_hierarchy_metrics(g, w)["rich_club_Phi_W"],
            "flow_hierarchy": lambda g, w: calculate_hierarchy_metrics(g, w)["flow_hierarchy_h_W"]
        }
        history_diag = run_convergence_diagnostic(g_dev_hybrid, metric_funcs, "hybrid_weight", max_permutations=20)
    else:
        history_diag = None

    plot_figure_10_convergence_diagnostic(
        history_dict=history_diag,
        output_path=os.path.join(OUTPUT_DIR, "Figure_10_Null_Model_Convergence.png")
    )

    # Figures 11 & 12: QAP & Placebo ablation
    print("  -> Generating Figures 11 & 12: QAP structural correlation and placebo control...")
    plot_figures_11_12_qap_ablation(
        output_path=os.path.join(OUTPUT_DIR, "Figures_11_12_QAP_Placebo_Ablation.png")
    )

    # Figure 13: Alpha-Gamma sensitivity analysis
    print("  -> Generating Figure 13: Alpha-Gamma sensitivity analysis across multi-scale metrics...")
    if has_real_graphs:
        sensitivity_res = run_alpha_gamma_sensitivity_sweep(g_early_freq, g_early_hybrid)
    else:
        sensitivity_res = None

    plot_figure_13_sensitivity_analysis(
        sensitivity_data=sensitivity_res,
        output_path=os.path.join(OUTPUT_DIR, "Figure_13_Sensitivity_Analysis.png")
    )

    print("\nAll paper figures successfully rendered and saved to output directory!")


if __name__ == "__main__":
    generate_all_figures()

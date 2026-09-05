# -*- coding: utf-8 -*-
"""
Circular subgraph sampling and network visualization engine for Figure 2.
"""

import numpy as np
import matplotlib.pyplot as plt
import igraph as ig
from typing import Tuple
from temiz.visualization.style import apply_publication_style, COLOR_EARLY, COLOR_DEV


def render_circular_subgraph_pair(
    g_early: ig.Graph,
    g_dev: ig.Graph,
    sample_size: int = 30,
    save_filename: str = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Generates representative circular subgraph visualizations for the early and development phases (Figure 2).
    
    Args:
        g_early: Early phase igraph instance.
        g_dev: Development phase igraph instance.
        sample_size: Number of agents sampled from k-core region (default 30).
        save_filename: Optional filepath to save rendering.
    """
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    def draw_single_circular(ax, g, color, title):
        if g is None or g.vcount() == 0:
            ax.text(0.5, 0.5, "Synthetic / No Data", ha='center', va='center')
            ax.set_title(title)
            ax.axis('off')
            return

        # Sample top nodes by degree
        degrees = g.degree()
        sample_indices = np.argsort(degrees)[::-1][:sample_size]
        subg = g.subgraph(sample_indices)

        n = subg.vcount()
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pos = {i: (np.cos(angles[i]), np.sin(angles[i])) for i in range(n)}

        # Draw edges
        for e in subg.es:
            x = [pos[e.source][0], pos[e.target][0]]
            y = [pos[e.source][1], pos[e.target][1]]
            ax.plot(x, y, color='#A0AEC0', alpha=0.4, linewidth=0.8, zorder=1)

        # Draw nodes
        for i in range(n):
            ax.scatter(pos[i][0], pos[i][1], color=color, s=120, edgecolors='white', linewidth=1.5, zorder=2)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')
        ax.set_aspect('equal')

    draw_single_circular(ax1, g_early, COLOR_EARLY, "(a) Early phase.")
    draw_single_circular(ax2, g_dev, COLOR_DEV, "(b) Development phase.")

    plt.tight_layout()

    if save_filename:
        plt.savefig(save_filename, bbox_inches='tight', dpi=600)

    return fig, (ax1, ax2)

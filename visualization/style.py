# -*- coding: utf-8 -*-
"""
Matplotlib and Seaborn visualization style configurations for ACM/IEEE/Nature SOTA standards.
Sets font families, figure DPI (600 DPI), tick sizes, and consistent paper color palettes.
"""

import matplotlib.pyplot as plt
import seaborn as sns


def apply_publication_style():
    """
    Applies high-DPI paper formatting rules across all matplotlib figures.
    """
    sns.set_theme(style="whitegrid", context="paper")

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.labelweight': 'bold',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


# Consistent Paper Color Palette Constants
COLOR_EARLY = '#4A7BB7'    # Blue tone for Early Phase
COLOR_DEV = '#B74A4A'      # Red tone for Development Phase
COLOR_MODEL_A = '#B74A4A'   # Model A (Frequency)
COLOR_MODEL_B = '#4A7BB7'   # Model B (Hybrid Semantic)
COLOR_NULL = '#718096'      # Null Model Baseline

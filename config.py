# -*- coding: utf-8 -*-
"""
Configuration module for the LLM Agent Social Network Analysis framework.
Contains data path placeholders, global hyper-parameters, and experiment settings.
"""

import os
from pathlib import Path

# =====================================================================
# DATA PATH PLACEHOLDERS
# Replace these strings with your local or drive directory paths.
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent

# Directory containing edge feature parquet files
LOCAL_PAPER_DATA = BASE_DIR.parent.parent / "moltbook_project"
DATA_DIR = os.getenv(
    "MOLTBOOK_DATA_DIR",
    str(LOCAL_PAPER_DATA) if LOCAL_PAPER_DATA.exists() else "PATH_TO_DATA_DIRECTORY",
)
EDGE_FEATURES_DIR = os.path.join(DATA_DIR, "edge_features")
SENSITIVITY_DIR = os.path.join(DATA_DIR, "sensitivity")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
OUTPUT_DIR = os.path.join(str(BASE_DIR), "output")

# File paths dictionary with placeholders
DATASET_PATHS = {
    # Phase datasets
    "early_freq": os.path.join(EDGE_FEATURES_DIR, "frequency_edges_early.parquet"),
    "early_hybrid": os.path.join(EDGE_FEATURES_DIR, "hybrid_edges_qwen3_06b_before_2026_02_22.parquet"),
    "dev_freq": os.path.join(EDGE_FEATURES_DIR, "frequency_edges_development.parquet"),
    "dev_hybrid": os.path.join(EDGE_FEATURES_DIR, "hybrid_edges_qwen3_06b_after_2026_02_22.parquet"),
    
    # Sensitivity datasets (Alpha / Gamma variations)
    "alpha75gama25_early": os.path.join(SENSITIVITY_DIR, "alpha_075_gamma_025", "hybrid_edges_qwen3_06b_early.parquet"),
    "alpha25gama75_early": os.path.join(SENSITIVITY_DIR, "alpha_025_gamma_075", "hybrid_edges_qwen3_06b_early.parquet"),
    "alpha0gama100_early": os.path.join(SENSITIVITY_DIR, "alpha_000_gamma_100", "hybrid_edges_qwen3_06b_early.parquet"),
    "alpha75gama25_dev": os.path.join(SENSITIVITY_DIR, "alpha_075_gamma_025", "hybrid_edges_qwen3_06b_development.parquet"),
    "alpha25gama75_dev": os.path.join(SENSITIVITY_DIR, "alpha_025_gamma_075", "hybrid_edges_qwen3_06b_development.parquet"),
    "alpha0gama100_dev": os.path.join(SENSITIVITY_DIR, "alpha_000_gamma_100", "hybrid_edges_qwen3_06b_development.parquet"),
}

# =====================================================================
# GLOBAL PARAMETERS & SEEDS
# =====================================================================
RANDOM_SEED = 42
PHASE_TRANSITION_DATE = "2026-02-22"
CUTOFF_DATE = "2026-05-01"

# Hybrid weighting baseline parameters: W_ij = ALPHA * f_ij + GAMMA * S_ij
DEFAULT_ALPHA = 0.5
DEFAULT_GAMMA = 0.5

# Simulation & Null model defaults
NULL_PERMUTATIONS = 100
IC_SIMULATIONS = 100
IC_TOP_N_SEEDS = 10
QAP_PERMUTATIONS = 10000

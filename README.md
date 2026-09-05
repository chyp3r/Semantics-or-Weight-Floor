# Mechanistic Theory of Artificial Sociality: A Bridge Between Network-Level Metrics with Foundational Agent Behavior in Moltbook

Official implementation for the paper titled Mechanistic theory of artificial sociality: A bridge between network-level metrics with foundational agent behavior in Moltbook authored by Gökdeniz Kuruca, Sude Yıldırım, and Engin Demir.

---

## Overview

This repository provides a modular and reproducible research framework for studying topological evolution, cohesion, authority hierarchies, and information diffusion dynamics in large-scale autonomous language model agent social networks on the Moltbook platform.

It contrasts a standard Frequency-Only Interaction Model, known as Model A, with a Hybrid Semantic Alignment Model, known as Model B, which combines structural interaction frequency and Qwen3-Embedding-0.6B content similarity where weights equal alpha times frequency plus gamma times similarity, validated against stochastic degree-preserving null models, known as Model C.

---

## Repository Structure

```
.
├── config.py                  # Global settings, paths, seeds, and hyper-parameters
├── utils/
│   ├── data_loader.py         # Dataset reading with path placeholders and synthetic demo generator
│   └── graph_utils.py         # igraph graph builders, weight normalization, distance transforms
├── models/
│   ├── network_models.py      # Model A Frequency, Model B Hybrid Semantic, Model C Null Model
│   └── sybil_attack.py        # Sybil attack simulations for Scenarios A through E and directional temporal influence
├── metrics/
│   ├── topology.py            # Table 1 Topological evolution metrics and degree distributions
│   ├── cohesion.py            # Section 4.3 Hypothesis 1 Reciprocity, Clustering, Modularity, Isolation Gap
│   ├── hierarchy.py           # Section 4.4 Hypothesis 2 S-Core max, Rich-Club, Flow Hierarchy, PageRank, Kendall Tau
│   └── diffusion.py           # Section 4.5 Hypothesis 3 Weighted Average Path Length, Independent Cascade
├── validation/
│   ├── null_models.py         # Statistical significance testing for z-scores, p-values, and confidence intervals, Convergence diagnostic
│   ├── qap.py                 # QAP structural correlation and placebo ablation model
│   ├── sensitivity.py         # Alpha-Gamma parameter space sweep
│   └── cross_encoder.py       # Cross-encoder agreement for Qwen3, E5-Large, and BGE-M3
└── run_experiments.py         # Master CLI runner executing all analytical steps
```

---

## Installation and Setup

### Prerequisites
Required libraries include Python 3.9 or higher, along with igraph, pandas, numpy, scipy, and tqdm.

Install dependencies via pip:
```bash
pip install python-igraph pandas numpy scipy tqdm
```

### Data Path Configuration
Specify dataset directories in config.py by setting the appropriate constants:
```python
DATA_DIR = "PATH_TO_DATA_DIRECTORY"
EDGE_FEATURES_DIR = "PATH_TO_EDGE_FEATURES_DIRECTORY"
SENSITIVITY_DIR = "PATH_TO_SENSITIVITY_DIRECTORY"
EMBEDDINGS_DIR = "PATH_TO_EMBEDDINGS_DIRECTORY"
```
If dataset files are not found at the specified paths, the code automatically falls back to generating synthetic benchmark graphs for testing and demonstration purposes.

---

## Usage

### Run All Analytical Experiments
Execute the master experiment pipeline:
```bash
python run_experiments.py
```

---

## Hypotheses and Key Experiments

- Hypothesis 1 Cohesion and Separation: Evaluates weighted reciprocity R_W, clustering C_W, modularity Q, and isolation gap W_intra divided by W_inter.
- Hypothesis 2 Hierarchy and Authority: Evaluates core resilience S-Core max, rich-club coefficient Phi_W, flow hierarchy h_W, and Kendall Tau ranking correlation.
- Hypothesis 3 Information Diffusion: Evaluates weighted average path length L_W and Monte Carlo Independent Cascade simulations for depth D_IC and reach ratio R_IC.
- Validation: Includes degree-preserving null permutation tests, convergence diagnostics, sparse QAP placebo ablation, alpha-gamma sensitivity sweeps, cross-encoder robustness for E5 and BGE, and adversarial Sybil attack simulations.

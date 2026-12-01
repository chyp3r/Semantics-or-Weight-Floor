# Mechanistic Theory of Artificial Sociality

Paper-reproduction code for *Mechanistic theory of artificial sociality: A
bridge between network-level metrics with foundational agent behavior in
Moltbook* by Gökdeniz Kuruca, Sude Yıldırım, and Engin Demir.

This repository mirrors the metric definitions and saved experiment inputs in
`moltbook_project/deneyler.py`. It compares the frequency-only Model A, hybrid
semantic Model B, and degree-preserving Model C.

The corrected revision adds a constant-offset control and a dyad-symmetric
semantic placebo on a common directed edge set. Its code is in
`semantic_decomposition/`. For the data layout and run order, see
[Semantic decomposition](docs/semantic-decomposition.md).

## Setup

Python 3.10+ and the following packages are required:

```bash
pip install python-igraph pandas numpy scipy pyarrow tqdm
```

When this repository remains in its current `new/` directory, the loader finds
the sibling `moltbook_project` directory automatically. A different location
can be supplied in PowerShell:

```powershell
$env:MOLTBOOK_DATA_DIR = 'D:\462\Moltbook-Network-Analysis\moltbook_project'
```

## Run

```bash
python run_experiments.py
```

The runner calculates:

- Table 1 topology from the frequency graphs;
- weighted reciprocity, Barrat clustering, Leiden modularity, and Isolation Gap;
- the notebook's fast 5%-slice S-Core, rich-club, and flow hierarchy metrics;
- the alpha/gamma spectrum from the saved sensitivity parquet files;
- the exact QAP values embedded in the paper figure cell.

The sensitivity table is saved to `output/moltbook_alpha_gamma_spectrum.csv`.

## Paper-specific implementation notes

- Weighted distances use `1/(w+1e-9)` as in `deneyler.py`.
- Each model detects its own Leiden partition for modularity and Isolation Gap.
- S-Core uses the accelerated bottom-5% pruning loop used for the reported
  values.
- Model A diffusion seeds are selected by degree; semantic models use weighted
  strength. Semantic transmission probability is `0.01 + 0.14*(w/w_max)`.
- Null tests use the notebook's upper-tail empirical p-value.
- `validation/qap.py` contains both the notebook's sparse QAP function and the
  exact QAP snapshot hard-coded in the original figure-generation cell.

Run the reproduction checks with:

```bash
python -m unittest discover -s tests -v
```

# Corrected semantic decomposition

The corrected pipeline compares frequency-only weighting (A), the observed
hybrid model (B), a phase-specific constant offset (O), and a dyad-symmetric
semantic placebo (P). It also runs the historical checks, structural nulls,
and sensitivity analyses used in the revision.

## Repository layout

| Location | Responsibility |
| --- | --- |
| `semantic_decomposition/data.py` | Canonical edges and data audit |
| `semantic_decomposition/metrics.py` | Weighting models, graph metrics, and permutation statistics |
| `semantic_decomposition/run.py` | Main and sensitivity runs with checkpoint reuse |
| `semantic_decomposition/supplementary.py` | Diffusion, paths, QAP, encoder, homophily, temporal-window, and rank analyses |
| `semantic_decomposition/historical.py` | Historical topology, exact paths, and aligned historical QAP |
| `semantic_decomposition/structural_null.py` | Degree-preserving null runs and summary |
| `semantic_decomposition/diagnostics.py` | Reciprocity, QAP, temporal direction, and file provenance checks |
| `semantic_decomposition/figures.py` and `reporting.py` | Figures, tables, and reports |
| `tests/test_revised_semantics.py` | Regression tests for the corrected pipeline |

## Setup

Run commands from this repository root. The corrected pipeline reads
`../../data/moltbook_project/` for archived events and embeddings and
`../../moltbook_project/` for historical edge files and scripts. It writes to
`output/revised_semantic_decomposition/`, where it maintains separate audit,
result, figure, report, and reproducibility directories.

Use Python 3.11 or later and install the dependencies into your Python environment.

```powershell
python -m pip install igraph==1.0.0 pandas numpy scipy pyarrow matplotlib psutil tqdm
python -m unittest discover -s tests -v
```

## Run the main analysis

```powershell
python -m semantic_decomposition.data
python -m semantic_decomposition.run --permutations 1000 --detailed 1000
python -m semantic_decomposition.run --scope sensitivity --permutations 100 --detailed 100
```

`python run_revised.py` accepts the same options as the module runner.
Repeat a run with the same settings to reuse finished permutation batches.

## Run the supplementary analyses

```powershell
foreach ($phase in @('early', 'development')) {
    python -m semantic_decomposition.supplementary diffusion --phase $phase --draws 25 --trials 400
    python -m semantic_decomposition.supplementary paths --phase $phase --draws 100 --sources 64
    foreach ($offset in @(100, 400, 700)) {
        python -m semantic_decomposition.supplementary paths --phase $phase --draws 300 --sources 64 --start $offset
    }
    python -m semantic_decomposition.supplementary qap --phase $phase --draws 10000
    foreach ($analysis in @('encoders', 'homophily', 'windows', 'ranks')) {
        python -m semantic_decomposition.supplementary $analysis --phase $phase
    }
    foreach ($analysis in @('topology', 'paths', 'qap')) {
        python -m semantic_decomposition.historical $analysis --phase $phase
    }
    foreach ($offset in @(0, 125, 250, 375)) {
        python -m semantic_decomposition.structural_null --phase $phase --draws 125 --start $offset
    }
}
python -m semantic_decomposition.structural_null
python -m semantic_decomposition.diagnostics --hash
python -m semantic_decomposition.figures
python -m semantic_decomposition.reporting
```

Use `--help` on the main, supplementary, historical, structural-null, and
diagnostics modules to see their options. The original reproduction starts
with `python run_experiments.py`.

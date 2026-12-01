"""Recompute analytical diagnostics and research provenance from saved results."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revised_data import ARCHIVE, HISTORICAL, OUT, PHASES, PROJECT, REPO, OLD_KEYS, read_vectors, write_table
from revised_metrics import empirical_test
from run_revised import SEED, load_network, placebo_seed


def reciprocity_diagnostic():
    rows, directed_rows = [], []
    for phase in PHASES:
        net = load_network(phase)
        mutual = net.counts == 2
        edge_avg = np.average(net.semantic,weights=net.counts)
        pair_avg = net.semantic.mean()
        reciprocal_avg = net.semantic[mutual].mean()
        single_avg = net.semantic[~mutual].mean()
        gamma = .5
        all_freq_mass = net.frequency.sum()
        min_freq_mass = 2*np.minimum(net.frequency[net.reciprocal_forward],
                                    net.frequency[net.reciprocal_reverse]).sum()
        obs_formula = ((1-gamma)*min_freq_mass + 2*gamma*mutual.sum()*reciprocal_avg) / (
                        (1-gamma)*all_freq_mass + gamma*len(net.src)*edge_avg)
        def ratio_for(scores):
            return ((1-gamma)*min_freq_mass + 2*gamma*scores[mutual].sum())/(
                    (1-gamma)*all_freq_mass + gamma*np.dot(scores,net.counts))
        checks = []
        for draw in range(100):
            rng = np.random.default_rng(placebo_seed(phase,draw))
            values = net.semantic.copy()
            values[mutual] = rng.permutation(values[mutual])
            values[~mutual] = rng.permutation(values[~mutual])
            checks.append(ratio_for(values))
        np.testing.assert_allclose(checks,obs_formula,atol=2e-15,rtol=0)
        scores = net.semantic[net.dyad]
        diag = []
        for draw in range(1000):
            rng = np.random.default_rng([placebo_seed(phase,draw),98])
            w = (1-gamma)*net.frequency+gamma*rng.permutation(scores)
            value = 2*np.minimum(w[net.reciprocal_forward],w[net.reciprocal_reverse]).sum()/w.sum()
            diag.append(value)
        directed_rows.append(dict(phase=phase,observed=obs_formula,**empirical_test(obs_formula,diag)))
        rows.append(dict(phase=phase,directed_edges=len(net.src),reciprocal_dyads=mutual.sum(),
            nonreciprocal_dyads=(~mutual).sum(),reciprocal_cosine_mean=reciprocal_avg,
            nonreciprocal_cosine_mean=single_avg,unordered_cosine_mean=pair_avg,edge_cosine_mean=edge_avg,
            model_b_reciprocity_from_formula=obs_formula,stratified_draws=len(checks),
            max_abs_change_under_stratified_shuffle=np.max(abs(np.asarray(checks)-obs_formula))))
    write_table(rows,"results","reciprocity_stratification")
    write_table(directed_rows,"results","reciprocity_directed_shuffle_diagnostic")


def qap_diagnostics():
    for phase in PHASES:
        folder = OUT/"results"
        path = folder / f"qap_results_{phase}.csv"
        rows = pd.read_csv(path)
        draws = pd.read_csv(folder / f"qap_draws_{phase}.csv")
        difference = empirical_test(rows.observed.iloc[-1],draws.A_B_minus_A_O,"two-sided")
        for key,value in difference.items():
            rows.loc[rows.index[-1],key] = value
        write_table(rows,"results",path.stem)


def temporal_directional_proxy():
    """Recompute the archived positive cross-phase cosine difference."""
    frame = pd.read_parquet(
        HISTORICAL/"edge_features"/"hybrid_edges_qwen3_06b_after_2026_02_22.parquet",columns=OLD_KEYS)
    old, v_old = read_vectors("early")
    new, v_new = read_vectors("development")
    terms = []
    coverage = []
    for earlier, later in [OLD_KEYS, OLD_KEYS[::-1]]:
        left = frame[earlier].map(old).to_numpy(dtype=float)
        right = frame[later].map(new).to_numpy(dtype=float)
        ok = np.isfinite(left)&np.isfinite(right)
        output = np.zeros(len(frame))
        position = np.flatnonzero(ok)
        for start in range(0,len(position),8192):
            block = position[start:start+8192]
            a = np.asarray(v_old[left[block].astype(int)],dtype=float)
            b = np.asarray(v_new[right[block].astype(int)],dtype=float)
            output[block] = np.einsum("ij,ij->i",a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        terms.append(output)
        coverage.append(ok)
    values = np.maximum(0.,terms[0]-terms[1])
    rows = []
    for policy,mask in [
        ("historical_missing_comparison_zero",np.ones(len(frame),dtype=bool)),
        ("both_cross_phase_comparisons_available",coverage[0]&coverage[1]),
    ]:
        kept=values[mask]
        rows.append(dict(policy=policy,n=len(kept),positive_share=(kept>0).mean(),mean=kept.mean(),
                         q95=np.quantile(kept,.95),max=kept.max(),
                         available_forward=coverage[0].sum(),available_backward=coverage[1].sum()))
    write_table(rows,"results","archived_temporal_directional_proxy")


def file_inventory():
    data = [*HISTORICAL.glob("edge_features/*.parquet"), *HISTORICAL.glob("ablation/*.parquet"),
            *HISTORICAL.glob("sensitivity/*/*.parquet"), *ARCHIVE.glob("data/temporal_splits/*/interactions.parquet"),
            *ARCHIVE.glob("moltbook_*_embeddings/agent_level/*"),
            *ARCHIVE.glob("moltbook_qwen_embeddings/edge_features/semantic_edges_*.parquet"),
            *ARCHIVE.glob("moltbook_qwen_embeddings/text_level/*/*.parquet"),
            *ARCHIVE.glob("moltbook_qwen_embeddings/text_level/*.npy"),
            *REPO.glob("revised_*.py"), REPO / "run_revised.py",
            *REPO.glob("tests/test*.py"), *REPO.glob("validation/*.py"),
            *HISTORICAL.glob("scripts/*.py"), HISTORICAL/"deneyler.py", *PROJECT.parent.glob("*.ipynb")]
    rows=[]
    for source in sorted(set(data)):
        if source.is_file():
            with source.open("rb") as handle:
                digest = hashlib.file_digest(handle,"sha256").hexdigest()
            rows.append(dict(relative_to_workspace=source.relative_to(PROJECT.parent).as_posix(),
                             size_bytes=source.stat().st_size,sha256=digest))
    write_table(rows,"reproducibility","input_and_source_hashes")


if __name__=="__main__":
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash",action="store_true")
    args=parser.parse_args()
    reciprocity_diagnostic()
    qap_diagnostics()
    temporal_directional_proxy()
    if args.hash:
        file_inventory()

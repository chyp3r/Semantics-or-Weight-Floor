"""Run and resume the corrected phase-wise placebo experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import psutil

from revised_data import OUT, PHASES, write_table
from revised_metrics import LEIDEN_SEED, Network, empirical_test, holm
from validation.sensitivity import CONTROLLED_GAMMAS, verify_frequency_endpoint

SEED = 20261201
PRIMARY = ["reciprocity", "modularity_common", "isolation_common", "s_core_exact"]
DIAGNOSTICS = {"mean_edge_weight", "eigenvector_residual", "leiden_communities",
               "clustering_defined_nodes"}


def placebo_seed(phase, permutation):
    return int(np.random.SeedSequence([SEED, list(PHASES).index(phase), permutation]).generate_state(1)[0])


def load_network(phase):
    return Network(pd.read_parquet(OUT / "results" / f"canonical_edges_{phase}.parquet"))


def run_batch(task):
    phase, gamma, start, stop, detailed_n = task
    name = f"{phase}_{gamma:.2f}_{start:04d}_{stop:04d}_d{detailed_n:04d}"
    checkpoint = OUT / "reproducibility" / "batches" / (name + ".csv")
    if checkpoint.exists():
        return str(checkpoint)
    t = time.perf_counter()
    data = load_network(phase)
    previous_name = f"{phase}_{gamma:.2f}_{start:04d}_{stop:04d}_d0100"
    previous = checkpoint.with_name(previous_name + ".csv")
    if detailed_n > 100 and previous.exists():
        frame = pd.read_csv(previous)
        for row in frame.loc[frame.draw.between(100, detailed_n-1)].itertuples():
            values = data.detailed_metrics(data.weights("P",gamma,int(row.seed)))
            for key,value in values.items():
                frame.loc[row.Index,key] = value
        write_table(frame,"reproducibility/batches",name)
        print(f"{name} extension seconds={time.perf_counter()-t:.2f} rss_mib={psutil.Process().memory_info().rss/2**20:.1f}",flush=True)
        return str(checkpoint)
    if gamma == 0:
        verify_frequency_endpoint(data)
    rows = []
    observations = ["A", "B", "O"] if start == 0 else ["A"]
    for model in observations:
        metrics = data.metrics(data.weights(model, gamma), detailed=start == 0)
        if start == 0:
            rows.append(dict(phase=phase, gamma=gamma, alpha=1-gamma, model=model,
                             draw=-1, seed=None, **metrics))
    if gamma:
        for draw in range(start, stop):
            seed = placebo_seed(phase, draw)
            metrics = data.metrics(data.weights("P", gamma, seed), detailed=draw < detailed_n)
            rows.append(dict(phase=phase, gamma=gamma, alpha=1-gamma, model="P",
                             draw=draw, seed=seed, **metrics))
    write_table(rows, "reproducibility/batches", name)
    print(f"{name} seconds={time.perf_counter()-t:.2f} rss_mib={psutil.Process().memory_info().rss/2**20:.1f}",
          flush=True)
    return str(checkpoint)


def decompose(phase, gamma, data):
    observed = data.loc[data.model.ne("P")].set_index("model")
    placebo = data.loc[data.model.eq("P")]
    metrics = sorted(set(data.columns) - set(["phase", "gamma", "alpha", "model", "draw", "seed"]) - DIAGNOSTICS)
    for metric in metrics:
        a, b, o = [float(observed.at[model, metric]) for model in ("A", "B", "O")]
        if not np.isfinite([a,b,o]).all():
            continue
        ref = empirical_test(b, placebo[metric].to_numpy())
        total = b - a
        p = ref["reference_mean"] if gamma else a
        residual = b - p
        if gamma:
            assert np.isclose(total, o-a + p-o + residual, equal_nan=True)
        yield dict(phase=phase, gamma=gamma, alpha=1-gamma, metric=metric, A=a, B=b, O=o, P_mean=p,
                   total_change=total, offset_component=o-a, random_assignment_component=p-o,
                   assignment_residual=residual, SSR=residual/total if abs(total) > 1e-9*max(1,abs(a),abs(b)) else np.nan,
                   **ref)


def summarize(paths, scope):
    draws = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    rows = []
    for (phase, gamma), data in draws.groupby(["phase", "gamma"]):
        rows.extend(decompose(phase, gamma, data))
    result = pd.DataFrame(rows)
    if scope == "main":
        primary = result.metric.isin(PRIMARY)
        result["p_holm_primary"] = np.nan
        result.loc[primary, "p_holm_primary"] = holm(result.loc[primary, "p"])
        write_table(result, "results", "decomposition_all_metrics")
        write_table(result.loc[primary], "results", "decomposition_primary")
        write_table(result.loc[result.metric.isin({"pagerank_tau","eigenvector_tau"})], "results", "centrality_comparisons")
        write_table(draws.loc[draws.model.eq("P")], "results", "placebo_distributions")
        write_table(draws.loc[draws.model.ne("P")], "results", "observed_metrics")
    else:
        write_table(result, "results", "sensitivity_sweep")
        write_table(draws, "results", "sensitivity_draws")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["main", "sensitivity"], default="main")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--detailed", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.permutations, args.batch_size, args.workers) < 1 or not 0 <= args.detailed <= args.permutations:
        parser.error("Use positive counts and 0 <= detailed <= permutations")
    gammas = [.5] if args.scope == "main" else CONTROLLED_GAMMAS
    tasks = [(phase, gamma, start, min(start+args.batch_size, args.permutations), args.detailed)
             for start in range(0, args.permutations, args.batch_size)
             for gamma in gammas for phase in PHASES if gamma or start == 0]
    init = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        paths = list(pool.map(run_batch, tasks))
    summarize(paths, args.scope)
    manifest = dict(command=sys.argv, seconds=time.perf_counter()-init, permutations=args.permutations,
                    detailed_permutations=args.detailed, leiden_seed=LEIDEN_SEED, root_seed=SEED, batches=paths)
    (OUT / "reproducibility" / f"{args.scope}_run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build numerical research reports and an explicit experiment inventory."""
import json
import platform
import sys

import pandas as pd

from .data import OUT, PHASES, REPO, write_table
from .metrics import LEIDEN_SEED
from .run import SEED

R = OUT / "results"
M1 = {
    ("early","reciprocity"):(.074,.100,.088111,.080942),
    ("early","modularity_common"):(.382,.382,.365101,.367596),
    ("early","isolation_common"):(2.6210,1.0177,1.000368,1.016765),
    ("early","s_core_exact"):(4.90,15.52,14.603203,14.681351),
    ("development","reciprocity"):(.212,.266,.246796,.225546),
    ("development","modularity_common"):(.328,.253,.286981,.265300),
    ("development","isolation_common"):(2.1182,1.0395,1.008578,1.010971),
    ("development","s_core_exact"):(14.61,59.27,59.002786,59.095422),
}

INVENTORY = [
    ("EXP-00","Topology and degree","metrics/topology.py; Topolojik_Analiz.ipynb","legacy edge parquet; canonical edges","topology.csv","topology.csv","reply-type parallel rows and self-loops","yes","common corrected directed graph"),
    ("EXP-01","Reciprocity","metrics/cohesion.py; deneyler.py","canonical edges","legacy runner log","decomposition_primary.csv","parallel and diagonal weight handling","yes","O, symmetric P, reciprocal-status shuffle"),
    ("EXP-02","Barrat clustering","metrics/cohesion.py; deneyler.py","canonical edges","legacy runner log","decomposition_all_metrics.csv","undirected conversion and undefined local scores","yes","O, symmetric P"),
    ("EXP-03","Modularity","metrics/cohesion.py; deneyler.py","canonical edges","legacy runner log; saved gap memberships","decomposition_all_metrics.csv","random partition and changing partition","yes","fixed A and independent partitions"),
    ("EXP-04","Isolation Gap","metrics/cohesion.py; scripts/13_reproduce_isolation_gap.py","canonical edges","isolation_gap_reproduction/","decomposition_all_metrics.csv","changing partitions and fallback denominators","yes","fixed A and independent partitions"),
    ("EXP-05","Rich club","metrics/hierarchy.py; deneyler.py","canonical edges","legacy runner log","decomposition_all_metrics.csv","historical mean induced weight","yes","global top-mass normalization"),
    ("EXP-06","Flow hierarchy","metrics/hierarchy.py; deneyler.py","canonical edges","legacy runner log","decomposition_all_metrics.csv","algebraic redundancy with reciprocity","yes","O, symmetric P"),
    ("EXP-07","Strength core","metrics/hierarchy.py; deneyler.py","canonical edges","legacy runner log","decomposition_all_metrics.csv","5% batching gives a lower bound","yes","exact strength-core maximum"),
    ("EXP-08","PageRank","metrics/hierarchy.py; deneyler.py","canonical edges","notebook cells","centrality_comparisons.csv","must align IDs and handle ties","yes","frequency reference and symmetric P"),
    ("EXP-09","Eigenvector centrality","metrics/hierarchy.py; deneyler.py","canonical edges","notebook cells","centrality_comparisons.csv","disconnected positive support and numerical ties","yes","frequency reference and symmetric P"),
    ("EXP-10","Weighted paths","metrics/diffusion.py; scripts/11_run_exp_06_average_path_length.py; scripts/12_run_exp_06_average_path_length_weight_floor.py","canonical edges; legacy edge parquet","logs/exp_06*","path_comparisons.csv","zeros inflate epsilon distances and support matters","yes","matched sources and common positive support"),
    ("SENS","Weight sensitivity","validation/sensitivity.py; scripts/10_build_sensitivity_and_ablation.py","canonical edges; saved sensitivity edges","moltbook_alpha_gamma_spectrum.csv","sensitivity_sweep.csv","offset and assignment effects mixed","yes","O and P at each gamma"),
    ("IC","Independent Cascade","metrics/diffusion.py; deneyler.py","canonical edges; legacy edge parquet","notebook cells","diffusion_comparisons.csv","different seed policies and probability scales","yes","same seeds, trial streams and probability means"),
    ("NULL","Model C","validation/null_models.py; models/network_models.py; deneyler.py","canonical edges","notebook convergence figures","null_model_statistics.csv","rewiring invalidates attributes and may retain edges","yes","fresh shuffle, mixing and convergence checks"),
    ("QAP","Matrix correlation","validation/qap.py; deneyler.py","canonical edges; historical feature and random-vector edges","paper_qap_snapshot and synthetic figure nulls","qap_results.csv","positional weight assignment and synthetic null figure","yes","ID alignment and paired difference test"),
    ("ENC","Encoder agreement","validation/cross_encoder.py; scripts/20_compare_embedding_robustness.py","phase Qwen3, E5 and BGE-M3 agent vectors","embedding_robustness_analysis/","encoder_robustness.csv","matched edge coverage and anisotropy","yes","ID-based comparisons and alternative encoder controls"),
    ("HOM","Similarity association and non-edge reference","new; archived score summaries provide comparison","canonical edges; Qwen3 vectors","semantic_edges_summary*.json","homophily_results.csv","degree and activity confounding","yes","uniform and degree-weighted non-edges"),
    ("WIN","Equal temporal windows","scripts/05_build_agent_embeddings_from_text_embeddings.py; new orchestration","timestamped events; Qwen3 text index and matrix","temporal_split_summary.json","equal_window_robustness.csv","full phases span different durations","yes","re-pooled equal-length windows"),
    ("RANK","Rank normalization","M1 reference; current implementation independent","canonical edges","M1 report","rank_normalization.csv","tie policy and dyad scaling","yes","matched rank controls"),
    ("BRIDGE","Bridge content","scripts/14_run_bridge_content_probe.py","historical hybrid edges, phase interactions, content parquet","bridge_content_probe/paper_snapshot_seed42_complete_v2/","archived_bridge_rerun/paper_ready_table.csv","archived selection and matching do not identify semantic causality","yes","archival rerun only"),
    ("SYBIL","Sybil scenarios A–E","models/sybil_attack.py; iterative Colab cells in deneyler.py","legacy graphs; complete scenario run manifests required","original manuscript and graphs","unverified","package function implements similar insertions across A–D; notebook variants lack a single authoritative scenario mapping","yes","exact scenario definitions and archived configs required"),
    ("TEMP","Temporal directional proxy","deneyler.py apply_temporal_shift_to_graph","phase agent embeddings; Development hybrid edges","notebook cells","archived_temporal_directional_proxy.csv","cross-phase cosine difference with missing comparisons coerced to zero","yes","complete-case comparison"),
]


def read(name):
    return pd.read_csv(R / (name + ".csv"))


def md(frame):
    def fmt(value):
        if pd.isna(value):
            return "—"
        if isinstance(value,float):
            return f"{value:.6g}"
        return str(value)
    columns = list(frame.columns)
    rows = [columns,["---"]*len(columns),*([fmt(cell) for cell in row] for row in frame.itertuples(index=False,name=None))]
    return "\n".join("| "+" | ".join(row)+" |" for row in rows)


def report_file(name,text):
    path = OUT / "reports" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip()+"\n", encoding="utf-8")


def legacy(primary):
    history=[]
    for row in primary.itertuples():
        snapshot=M1[row.phase,row.metric]
        values=[row.A,row.B,row.O,row.P_mean]
        result=dict(phase=row.phase,metric=row.metric)
        for name,old,new in zip(["A","B","O","P_mean"],snapshot,values):
            result.update({f"M1_{name}":old,f"corrected_{name}":new,f"difference_{name}":new-old})
        history.append(result)
    table=pd.DataFrame(history)
    write_table(table,"results","historical_vs_corrected")
    report_file("historical_vs_corrected_results", """# Historical and corrected results

The M1 columns below are the figures supplied in the research prompt. The corrected columns come from the new canonical population. The historical runner recomputed weighted reciprocity of 0.074015 and 0.099777 in Early and 0.212339 and 0.266383 in Development for A and B. Its accelerated core values were 4.906816 and 15.527721 in Early and 14.616576 and 58.865586 in Development. The old Development B value of 59.27 was not recovered with the package runner. The historical runner’s modularity and Isolation Gap varied materially from the M1 values under its unseeded, model-specific partitions.

""" + md(table[[col for col in table if not col.startswith("difference_")]]) + """

Cleaning excludes self-replies and collapses reply-type parallel edges into directed frequency counts. It also gives A and B the same edge set and the same normalized frequency vector. These changes explain why the original levels are not the corrected baselines. The magnitude and sometimes direction of the differences also depend on holding partitions fixed, using exact strength peeling, and permuting across unordered pairs. These changes were applied together, so the table cannot allocate each historical discrepancy to a single correction.

The notebook's hard-coded QAP summary is archival. The aligned historical A–B correlations were approximately 0.469 and 0.554. A versus the archived random-agent-vector ablation was approximately 0.952 and 0.936, materially above the plotted placebo values of 0.710 and 0.644. No verified construction was found that reproduces those plotted placebo values. The archived random-vector ablation creates a distinct control from shuffled observed cosine.
""")


def main():
    primary=read("decomposition_primary")
    legacy(primary)
    inv=[]
    for ident,name,source,inputs,historical,output,issue,rerun,control in INVENTORY:
        inv.append(dict(experiment=ident,name=name,source_implementation=source,required_inputs=inputs,
                        historical_output=historical,new_output=output,
                        status="executed" if (R/output).exists() else "unverified_or_incomplete",
                        issue=issue,rerun_required=rerun,new_control=control))
    write_table(inv,"audit","experiment_inventory")
    primary["offset_share"]=primary.offset_component/primary.total_change
    columns=["phase","metric","A","B","O","P_mean","reference_q025","reference_q975",
             "total_change","offset_component","random_assignment_component","assignment_residual","SSR",
             "n","p","p_holm_primary"]
    report_file("significance_summary", """# Semantic placebo inference

The confirmatory family comprises reciprocity, fixed-partition modularity, fixed-partition Isolation Gap and exact maximum strength core across both phases. Sampled p-values use the inclusive two-sided Monte Carlo test, and Holm adjustment covers the eight comparisons. Each primary metric crossed the simulated 95% range. The smallest attainable two-sided raw value with 1,000 draws is 0.001998. A separated percentile range describes the observed assignment relative to this reference. Shared endpoints and structural covariates limit broader inference. Exploratory tests elsewhere in the package are unadjusted.

""" + md(primary[columns]))

    manifest=dict(python=sys.version,platform=platform.platform(),root_seed=SEED,leiden_seed=LEIDEN_SEED,
                  split_utc="2026-02-22T00:00:00Z",alpha=.5,gamma=.5,phase_labels=list(PHASES),
                  primary_permutations=int(primary.n.min()),test_log="test_results.txt",
                  code="; ".join(["run_revised.py", *(
                      path.relative_to(REPO).as_posix() for path in sorted(
                          (REPO / "semantic_decomposition").glob("*.py"))
                  )]),
                  inputs="input_and_source_hashes.csv",status_inventory="../audit/experiment_inventory.csv",
                  artifacts=[p.relative_to(OUT).as_posix() for p in sorted(OUT.rglob("*"))
                             if p.is_file() and p.relative_to(OUT).parts[0]!="dependencies"
                             and "mplcache" not in p.parts])
    reproducibility = OUT / "reproducibility"
    reproducibility.mkdir(parents=True, exist_ok=True)
    (reproducibility/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    seeds=dict(root=SEED,leiden=LEIDEN_SEED,phase_index=dict(zip(PHASES,range(len(PHASES)))),
               placebo_seed_sequence=["root","phase_index","draw"],trial_seed_sequence=["root",41,"trial"],
               structural_seed_sequence=["root",52,"phase_index","draw"],
               structural_weight_shuffle=["structural_seed",19],
               qap=["root",60,"phase_index"],historical_qap=["root",61,"phase_index"],
               path_sources=["root",30],homophily=["root",81],anisotropy=["root",71],historical_cascade=["root",42,"trial"])
    (reproducibility/"seeds.json").write_text(json.dumps(seeds,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

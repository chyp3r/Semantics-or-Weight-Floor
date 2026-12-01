"""Assemble corrected tables and render vector PDFs and PNG previews."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import OUT, PHASES, write_table
from .metrics import empirical_test

R = OUT / "results"
COLORS = {"A":"#596775","B":"#185891","O":"#B15728","P":"#197D75","uniform":"#8A668D"}
TITLES = {
    "reciprocity":"Reciprocity", "clustering":"Weighted clustering",
    "modularity_independent":"Modularity, independent", "modularity_common":"Modularity, fixed",
    "isolation_independent":"Isolation gap, independent", "isolation_common":"Isolation gap, fixed",
    "s_core_exact":"Exact strength core", "s_core_historical_algorithm":"5% strength core",
    "rich_club_historical_mean":"Mean rich-club weight", "rich_club_global_top_mass":"Rich-club weight mass",
    "pagerank_tau":"PageRank agreement", "eigenvector_tau":"Eigenvector agreement",
    "weighted_average_path":"Mean weighted distance", "weighted_path_scaled":"Scale-adjusted distance",
}
FIGURES = []
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":.2,"axes.axisbelow":True,
                     "pdf.fonttype":42,"font.family":"DejaVu Sans","savefig.dpi":300})


def read(name):
    return pd.read_csv(R / f"{name}.csv")


def collect(name):
    paths = [R / f"{name}_{phase}.csv" for phase in PHASES]
    if not all(path.exists() for path in paths):
        return None
    data = pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
    write_table(data,"results",name)
    return data


def axes_grid(n, *, cols=2, height=2.55):
    count = int(np.ceil(n/cols))
    fig,ax = plt.subplots(count,cols,figsize=(7.2,height*count),layout="constrained",squeeze=False)
    for axis in list(ax.flat)[n:]:
        axis.set_visible(False)
    return fig,list(ax.flat)[:n]


def save(fig, name, caption, data):
    for kind in ["PDF","PNG"]:
        path = OUT / "figures" / kind / f"{name}.{kind.lower()}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path,facecolor="white",bbox_inches="tight")
    plt.close(fig)
    FIGURES.append((name,caption,data))


def panel_points(frame, metrics, name, caption, source, *, log_metrics=()):
    fig,axes = axes_grid(len(metrics))
    for ax,metric in zip(axes,metrics):
        sub = frame.loc[frame.metric==metric].set_index("phase")
        for x,model in enumerate(["A","B","O","P"]):
            for j,phase in enumerate(PHASES):
                value = sub.at[phase,model if model!="P" else "P_mean"]
                pos=x+[-.10,.10][j]
                marker=["o","D"][j]
                ax.plot(pos,value,marker,color=COLORS[model],label=phase.title() if x==0 else None)
                if model=="P":
                    ax.vlines(pos,sub.at[phase,"reference_q025"],sub.at[phase,"reference_q975"],color=COLORS[model],lw=1.4)
        ax.set_xticks(range(4),["A","B","O","P"])
        ax.set_title(TITLES.get(metric,metric))
        if metric in log_metrics:
            ax.set_yscale("log")
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,name,caption,source)


def decomposition(data,name,caption,source):
    metrics = ["reciprocity","modularity_common","isolation_common","s_core_exact"]
    fig,axes = axes_grid(4)
    parts = ["offset_component","random_assignment_component","assignment_residual","total_change"]
    colors = ["#B15728","#197D75","#185891","#222222"]
    for ax,metric in zip(axes,metrics):
        axis_frame = data.loc[data.metric==metric].set_index("phase").reindex(PHASES)
        for i,(part,c) in enumerate(zip(parts,colors)):
            x = np.arange(2)+(i-1.5)*.18
            ax.bar(x,axis_frame[part],width=.16,color=c,label=part.replace("_"," ").title())
        ax.axhline(0,c="#54616D",lw=.7)
        ax.set_xticks([0,1],["Early","Development"])
        ax.set_title(TITLES[metric])
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=2,frameon=False,fontsize=8)
    save(fig,name,caption,source)


def path_tables():
    paths = [R / f"path_draws_{phase}.csv" for phase in PHASES]
    if not all(path.exists() for path in paths):
        return
    extension = sorted((OUT/"reproducibility"/"batches").glob("paths_*.csv"))
    data = pd.concat([pd.read_csv(path) for path in [*paths,*extension]],ignore_index=True)
    if data.duplicated(["phase","policy","model","draw"]).any():
        raise ValueError("Overlapping path batches")
    write_table(data,"results","path_draws")
    rows=[]
    for (phase,policy),group in data.groupby(["phase","policy"]):
        observed=group.loc[group.model.ne("P")].set_index("model")
        values = observed.weighted_average_path
        ref = empirical_test(values["B"],group.loc[group.model.eq("P"),"weighted_average_path"])
        a,b,o = (values[k] for k in ["A","B","O"])
        p = ref["reference_mean"]
        rows.append(dict(phase=phase,policy=policy,metric="weighted_average_path" if policy=="historical_regularizer" else "weighted_path_scaled",
                         A=a,B=b,O=o,P_mean=p,total_change=b-a,offset_component=o-a,
                         random_assignment_component=p-o,assignment_residual=b-p,SSR=(b-p)/(b-a),
                         source_count=observed.source_count.iloc[0],coverage=observed.coverage.iloc[0],**ref))
    write_table(rows,"results","path_comparisons")
    data = pd.DataFrame(rows)
    panel_points(data,["weighted_average_path","weighted_path_scaled"],"06_weighted_path_length",
                 "Corrected weights on 64 matched source vertices per phase. Bars on P span the 2.5th to 97.5th placebo percentiles. Left uses the historical regularizer on a logarithmic axis and right uses mean-scaled weights on common positive-frequency support.",
                 "path_comparisons.csv and path_draws.csv",log_metrics=("weighted_average_path",))


def topology():
    data=collect("topology")
    if data is None:
        return
    fig,axs=axes_grid(4)
    specs=[("nodes","Vertices"),("edges","Directed edges"),("max_k_core","Maximum k-core"),("avg_path_length","Mean directed path length")]
    for ax,(metric,title) in zip(axs,specs):
        for offset,(population,group) in enumerate(data.groupby("population",sort=False)):
            group=group.set_index("phase").reindex(PHASES)
            ax.bar(np.arange(2)+.28*(offset-.5),group[metric],.27,color=["#778592","#185891"][offset],
                   label=population.replace("_"," "))
        ax.set_xticks([0,1],["Early","Development"])
        ax.set_title(title)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,["Historical", "Corrected A/B/O/P"],loc="outside upper center",ncols=2,frameon=False,fontsize=8)
    save(fig,"01_topological_evolution","Historical reply-type multigraphs and cleaned common directed graphs. Directed path length excludes unreachable pairs. The k-core uses total directed degree.","topology.csv")


def sensitivity():
    data=read("sensitivity_sweep")
    names=["reciprocity","clustering","modularity_common","isolation_common","s_core_exact","pagerank_tau"]
    fig,axs=axes_grid(len(names),cols=3,height=2.7)
    for ax,metric in zip(axs,names):
        for i,phase in enumerate(PHASES):
            group=data.loc[data.metric.eq(metric)&data.phase.eq(phase)].sort_values("gamma")
            style=["-","--"][i]
            for model in ["B","O","P"]:
                ax.plot(group.gamma,group[model if model!="P" else "P_mean"],style,color=COLORS[model],marker=".",
                        lw=1.3,label=model+" "+phase.title())
            lo=group.reference_q025.fillna(group.P_mean)
            hi=group.reference_q975.fillna(group.P_mean)
            ax.fill_between(group.gamma,lo,hi,color=COLORS["P"],alpha=.13)
        ax.set_title(TITLES[metric],fontsize=9)
        ax.set_xlabel("Semantic weight (gamma)")
        ax.set_xticks([0,.25,.5,.75,1])
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False,fontsize=8)
    save(fig,"08_alpha_gamma_controls","Matched controls at five weight mixtures. Shading represents the central 95% of the 100 placebo draws. Solid lines indicate Early and dashed lines Development.","sensitivity_sweep.csv")


def diffusion():
    data=collect("diffusion_comparisons")
    if data is None:
        return
    trials=collect("diffusion_trials")
    if trials is not None:
        rows=[]
        corrected=trials.loc[trials.design.eq("corrected")]
        for (phase,seeds),subset in corrected.groupby(["phase","seed_policy"]):
            for metric in ["depth","reach"]:
                observed=subset.loc[subset.model.ne("P")].groupby("model")[metric].mean()
                placebo=subset.loc[subset.model.eq("P")].groupby("draw")[metric].mean()
                a,b,o=[observed[k] for k in ["A","B","O"]]
                ref=empirical_test(b,placebo)
                mean=ref["reference_mean"]
                rows.append(dict(phase=phase,seed_policy=seeds,metric=metric,A=a,B=b,O=o,P_mean=mean,
                    total_change=b-a,offset_component=o-a,random_assignment_component=mean-o,
                    assignment_residual=b-mean,SSR=(b-mean)/(b-a) if abs(b-a)>1e-9 else np.nan,
                    uniform=observed["uniform"],**ref))
        write_table(rows,"results","diffusion_decomposition")
    fig,axs=axes_grid(4)
    for ax,(phase,metric) in zip(axs,[(p,m) for p in PHASES for m in ("depth","reach")]):
        f=data.loc[data.phase.eq(phase)&data.metric.eq(metric)&data.design.eq("corrected")]
        for i,(policy,group) in enumerate(f.groupby("seed_policy")):
            order=["uniform","A","O","P","B"]
            group=group.set_index("model").reindex(order)
            pos=np.arange(len(order))+(i-.5)*.17
            scale=100 if metric=="reach" else 1
            ax.scatter(pos,group["mean"]*scale,c=[COLORS[m] for m in order],marker=["o","D"][i],
                       label=policy.replace("_"," "),s=24)
            ax.vlines(pos,group.trial_q025*scale,group.trial_q975*scale,color=[COLORS[m] for m in order],alpha=.45)
        ax.set_xticks(range(5),order)
        ax.set_title(phase.title()+" - "+("reach (%)" if metric=="reach" else "cascade depth"))
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=2,frameon=False,fontsize=8)
    save(fig,"07_matched_cascade","Corrected independent cascades share seed sets and 400 trial streams. All settings have mean transmission probability 0.05. Bars depict central trial ranges. P averages 25 draws.","diffusion_comparisons.csv")


def encoders():
    data=collect("encoder_robustness")
    if data is None:
        return
    for table in ["encoder_decomposition","encoder_anisotropy"]:
        collect(table)
    fig,axs=axes_grid(2)
    for phase,ax in zip(PHASES,axs):
        g=data.loc[data.phase.eq(phase)].copy()
        vals=g[["spearman_rho","kendall_tau_b","jaccard_1","jaccard_5","jaccard_10"]].to_numpy()
        ax.grid(False)
        ax.imshow(vals,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        clean_names=[a+" / "+b for a,b in zip(g.encoder_a,g.encoder_b)]
        ax.set_yticks(range(len(g)),clean_names,fontsize=8)
        ax.set_xticks(range(5),["rho","tau-b","J1","J5","J10"])
        for i,j in np.ndindex(vals.shape):
            ax.text(j,i,f"{vals[i,j]:.2f}",ha="center",va="center",color="white" if vals[i,j]>.62 else "#182A35")
        ax.set_title(phase.title())
    save(fig,"10_encoder_agreement","Pairwise agreement on the intersection of agent coverage. J1, J5 and J10 are Jaccard overlaps for the top 1%, 5% and 10% directed edges.","encoder_robustness.csv")


def homophily():
    outcomes=collect("homophily_results")
    collect("frequency_semantic_correlations")
    if outcomes is None:
        return
    data=collect("homophily_draws")
    fig,axs=axes_grid(2)
    labels={"observed_unordered_edges":"Observed edges","uniform_non_edges":"Uniform non-edges",
            "degree_endpoint_reference":"Degree-weighted non-edges"}
    for ax,phase in zip(axs,PHASES):
        for i,(population,group) in enumerate(data.loc[data.phase.eq(phase)].groupby("population")):
            ax.hist(group.semantic,bins=np.linspace(0,1,51),density=True,histtype="step",linewidth=1.8,
                    label=labels[population],color=list(COLORS.values())[i])
        ax.set_title(phase.title())
        ax.set_xlabel("Qwen3 cosine similarity")
        ax.set_ylabel("Density")
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False,fontsize=7)
    save(fig,"11_edge_and_nonedge_similarity","Cosine distributions for observed unordered edges and two 100,000-pair non-edge samples within the edge-active vertex population.","homophily_draws.csv and homophily_results.csv")


def qap():
    data=collect("qap_results")
    collect("historical_qap")
    if data is None:
        return
    fig,axs=axes_grid(2)
    for ax,phase in zip(axs,PHASES):
        g=data.loc[data.phase.eq(phase)].reset_index()
        for x,row in g.iterrows():
            ax.vlines(x,row.reference_q025,row.reference_q975,color="#197D75",lw=2)
            ax.scatter(x,row.observed,color="#185891",s=22)
        ax.set_xticks(range(len(g)),["A vs. B","A vs. O","Difference"])
        ax.set_title(phase.title())
        ax.set_ylabel("Off-diagonal matrix correlation")
    save(fig,"09_aligned_matrix_qap","Blue points indicate observed matrix correlations and their paired difference. Green marks span central intervals across 10,000 shared vertex permutations.","qap_results.csv and qap_draws_*.csv")


def null_models():
    if not (R/"null_convergence.csv").exists():
        return
    stats=read("null_model_statistics")
    data=read("null_convergence")
    data=data.loc[data.policy.eq("independent_weight_shuffle")&data.metric.isin(["reciprocity","modularity_common","rich_club_historical_mean"])]
    fig,axs=axes_grid(4)
    for ax,metric in zip(axs[:3],["reciprocity","modularity_common","rich_club_historical_mean"]):
        for phase in PHASES:
            g=data.loc[data.phase.eq(phase)&data.metric.eq(metric)]
            ax.plot(g.n,g.reference_mean,marker="o",label=phase.title())
        ax.set_title(TITLES[metric])
        ax.set_xlabel("Structural null draws")
    for i,phase in enumerate(PHASES):
        g=data.loc[data.phase.eq(phase)&data.metric.eq("reciprocity")]
        axs[3].plot(g.n,g.p,ls="none",marker=["o","D"][i],fillstyle="none",ms=[7,4][i],label=phase.title())
    axs[3].plot(g.n,g.resolution,"--",lw=.8,color="#666666",label="Resolution")
    axs[3].legend(frameon=False,fontsize=7)
    axs[3].set_title("Reciprocity tail probability")
    axs[3].set_xlabel("Structural null draws")
    axs[0].legend(frameon=False)
    save(fig,"13_structural_null_convergence","Running structural-null means and two-sided reciprocity tail probabilities. Dashed lines show the finite-draw resolution. Weights are independently shuffled after rewiring.","null_convergence.csv")
    fig,axs=axes_grid(2)
    upper = stats.loc[stats.policy.eq("independent_weight_shuffle")&
                      stats.metric.isin(["reciprocity","modularity_common","rich_club_historical_mean"]),"z"].max()
    for phase,ax in zip(PHASES,axs):
        g=stats.loc[stats.phase.eq(phase)&stats.policy.eq("independent_weight_shuffle")&
                    stats.metric.isin(["reciprocity","modularity_common","rich_club_historical_mean"])]
        ax.barh([TITLES[m] for m in g.metric],g.z,color="#185891")
        ax.set_title(phase.title())
        ax.set_xlabel("Standardized effect vs. Model C")
        ax.set_xlim(0,upper*1.06)
    save(fig,"14_standardized_structural_effects","Standardized effects use the independently shuffled Model C weight policy. Each effect compares observed B to the structural reference.","null_model_statistics.csv")


def main():
    primary=read("decomposition_primary")
    data=read("decomposition_all_metrics")
    topology()
    panel_points(data,["reciprocity","clustering","modularity_common","modularity_independent"],
                 "02_weighted_cohesion","Observed weights and placebo mean with central 95% permutation ranges. Fixed and independently detected Leiden partitions are shown separately.","decomposition_all_metrics.csv")
    panel_points(data,["isolation_common","isolation_independent","s_core_exact","s_core_historical_algorithm"],
                 "03_isolation_and_cores","Isolation uses the ratio of within- to between-community mean weight. Exact and accelerated weighted strength cores are plotted separately. P bars span the central 95% of draw statistics.","decomposition_all_metrics.csv")
    decomposition(primary,"04_observed_assignment_decomposition","The three components sum to total change in each panel. Signs reflect changes in the corresponding metric's native units.","decomposition_primary.csv")
    panel_points(data,["pagerank_tau","eigenvector_tau"],"05_centrality_agreement",
                 "Kendall tau-b relative to frequency-only centralities after ID alignment. P bars show central permutation percentiles.","centrality_comparisons.csv")
    panel_points(data,["rich_club_historical_mean","rich_club_global_top_mass"],"15_weighted_rich_club",
                 "Weighted rich club for the top-strength decile, including cutoff ties. The left panel uses historical mean induced weight and the right divides induced weight mass by the global top weights available for the same number of edges.",
                 "decomposition_all_metrics.csv")
    path_tables()
    collect("path_exact")
    diffusion()
    sensitivity()
    qap()
    encoders()
    homophily()
    windows=collect("equal_window_robustness")
    if windows is not None:
        decomposition(windows,"12_equal_duration_windows","Matched UTC windows around the split, with semantic vectors re-pooled using only text created in each window.","equal_window_robustness.csv")
    null_models()
    collect("rank_normalization")
    report=["# Figure manifest","","Each PDF is a vector export. The corresponding PNG is rendered from the same figure source. Configuration, draw counts, and seeds accompany the numerical data.",""]
    for name,caption,data_source in sorted(FIGURES):
        report.extend([f"## {name}","",caption,"",f"Data in {data_source}. Source in `semantic_decomposition/figures.py`.",
                       f"[Vector PDF](../figures/PDF/{name}.pdf) · [PNG preview](../figures/PNG/{name}.png)",""])
    manifest = OUT / "reports" / "figure_manifest.md"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(report), encoding="utf-8")


if __name__=="__main__":
    main()

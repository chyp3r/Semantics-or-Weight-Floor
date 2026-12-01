"""Supplementary robustness analyses on original Moltbook records and caches."""
import argparse
from itertools import combinations
import json
import random
import time

import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.stats import kendalltau, pearsonr, spearmanr

from revised_data import (
    ARCHIVE, HISTORICAL, KEYS, OLD_KEYS, OUT, PHASES, SPLIT, cosine_pairs,
    prepare_phase, read_vectors, score_edges, write_table,
)
from revised_metrics import Network, empirical_test, rank_unit
from run_revised import PRIMARY, SEED, decompose, load_network, placebo_seed


def summarize_weights(phase, name, net, n, *, detailed=False, rank=False):
    rows = []
    for m in ["A","B","O"]:
        values = net.metrics(net.weights(m), detailed=detailed, rank=rank)
        rows.append(dict(phase=phase, model=m, draw=-1, seed=None, **values))
    for draw in range(n):
        seed = placebo_seed(phase, draw)
        values = net.metrics(net.weights("P", seed=seed), detailed=detailed, rank=rank)
        rows.append(dict(phase=phase, model="P", draw=draw, seed=seed, **values))
    data = pd.DataFrame(rows).assign(gamma=.5, alpha=.5)
    return ([dict(variant=name, **row) for row in decompose(phase, .5, data)], data.assign(variant=name))


def calibrate(weights, target=.05, half_range=.05):
    """Mean-center an affine map with bounds [0, 1] and common mean."""
    weights = np.asarray(weights, dtype=float)
    if not (0 <= target <= 1) or half_range < 0 or not np.isfinite(weights).all() or not len(weights):
        raise ValueError("Invalid probabilities or weights")
    centered = weights - weights.mean()
    scale = abs(centered).max()
    if not scale:
        return np.full_like(weights, target)
    return target + min(half_range,target,1-target) * centered / scale


def cascade(network, probes, probabilities, uniforms):
    """Traverse the live-edge realization, recording breadth-first depth."""
    src, dst, order, pointers, n = network
    active = np.zeros(n, dtype=bool)
    active[probes] = True
    current = np.asarray(probes)
    depth = 0
    while len(current):
        outgoing = np.concatenate([order[pointers[v]:pointers[v+1]] for v in current])
        live = outgoing[uniforms[outgoing] < probabilities[outgoing]]
        targets = dst[live]
        current = np.unique(targets[~active[targets]])
        active[current] = True
        depth += bool(len(current))
    return depth, active.mean()


def indexed_for_cascade(src, dst, n):
    order = np.argsort(src, kind="stable")
    pointer = np.r_[0, np.cumsum(np.bincount(src, minlength=n))]
    return src, dst, order, pointer, n


def diffusion(phase, draws, trials):
    from metrics.diffusion import calibrate_transmission_probabilities
    from utils.graph_utils import build_graph_safe

    data = load_network(phase)
    network = indexed_for_cascade(data.src, data.dst, data.n)
    strengths = np.bincount(data.src, data.frequency, data.n) + np.bincount(data.dst, data.frequency, data.n)
    order = np.lexsort((np.arange(data.n),-strengths))
    seeds = {"frequency_strength": order[:10],
             "unweighted_out_degree": np.lexsort((np.arange(data.n),-np.bincount(data.src,minlength=data.n)))[:10]}
    policies = []
    for selection, probes in seeds.items():
        for m in ["A","B","O","uniform"]:
            weights = data.weights(m) if m != "uniform" else np.ones(len(data.src))
            policies.append((selection, m, -1, None, probes, calibrate(weights)))
        for draw in range(draws):
            ps = placebo_seed(phase, draw)
            policies.append((selection,"P",draw,ps,probes,calibrate(data.weights("P",seed=ps))))
    records = []
    for selection, model, draw, permutation, probes, probs in policies:
        for trial in range(trials):
            trial_seed = int(np.random.SeedSequence([SEED,41,trial]).generate_state(1)[0])
            u = np.random.default_rng(trial_seed).random(len(data.src))
            depth, reach = cascade(network, probes, probs, u)
            records.append((phase, "corrected",selection,model,draw,permutation,trial,trial_seed,depth,reach,
                            probs.mean(),probs.std(),probs.min(),probs.max()))
    suffix = PHASES[phase]
    for m, file, attr in [
        ("A", f"frequency_edges_{phase}.parquet", "freq_weight"),
        ("B", f"hybrid_edges_qwen3_06b_{suffix}.parquet", "hybrid_weight"),
    ]:
        graph = build_graph_safe(pd.read_parquet(HISTORICAL / "edge_features" / file), attr)
        endpoints = np.asarray(graph.get_edgelist())
        index = indexed_for_cascade(endpoints[:,0], endpoints[:,1], graph.vcount())
        weights = np.asarray(graph.es[attr])
        authority = graph.degree() if m == "A" else graph.strength(weights=weights.tolist())
        probes = np.argsort(authority)[-10:]
        probs = np.full(len(weights),.05) if m=="A" else calibrate_transmission_probabilities(weights)
        for trial in range(100):
            ts = int(np.random.SeedSequence([SEED,42,trial]).generate_state(1)[0])
            depth, reach = cascade(index, probes, probs, np.random.default_rng(ts).random(len(weights)))
            records.append((phase,"historical_policy","model_specific",m,-1,None,trial,ts,depth,reach,
                            probs.mean(),probs.std(),probs.min(),probs.max()))
    frame = pd.DataFrame(records, columns=["phase","design","seed_policy","model","draw","permutation_seed",
            "trial","trial_seed","depth","reach","mean_p","sd_p","min_p","max_p"])
    write_table(frame,"results",f"diffusion_trials_{phase}")
    rows = []
    for (design, selection, model), group in frame.groupby(["design","seed_policy","model"]):
        for metric in ("depth","reach"):
            value = group[metric]
            by_perm = group.groupby("draw")[metric].mean()
            by_trial = group.groupby("trial")[metric].mean()
            if model in {"B","O","P"} and design == "corrected":
                a = frame.loc[(frame.design == design)&(frame.seed_policy == selection)&(frame.model == "A")].set_index("trial")[metric]
                delta = by_trial - a
            else:
                delta = pd.Series(dtype=float)
            rows.append(dict(phase=phase,design=design,seed_policy=selection,model=model,metric=metric,
                mean=value.mean(),sd=value.std(),trial_q025=value.quantile(.025),trial_q975=value.quantile(.975),
                permutation_mean_q025=by_perm.quantile(.025) if model=="P" else np.nan,
                permutation_mean_q975=by_perm.quantile(.975) if model=="P" else np.nan,
                paired_change_mean=delta.mean(),paired_mc_se=delta.std()/np.sqrt(len(delta)) if len(delta)>1 else np.nan,
                trials=group.trial.nunique(),permutations=len(by_perm) if model=="P" else 0,
                mean_p=group.mean_p.mean(),sd_p=group.sd_p.mean(),min_p=group.min_p.min(),max_p=group.max_p.max()))
    return rows


def path_length(phase, draws, sources_count, *, start=0):
    net = load_network(phase)
    rng = np.random.default_rng([SEED,30])
    sources = np.sort(rng.choice(net.n, size=min(sources_count,net.n),replace=False))
    rows = []
    observed = [(m,-1) for m in ["A","B","O"]] if start == 0 else []
    for model, draw in observed + [("P",j) for j in range(start,start+draws)]:
        seed = placebo_seed(phase,draw) if draw >=0 else None
        w = net.weights(model,seed=seed)
        for policy in ["historical_regularizer", "positive_common_support"]:
            keep = np.ones(len(w),dtype=bool) if policy=="historical_regularizer" else net.frequency>0
            selected = w[keep]
            if policy != "historical_regularizer":
                selected = selected / selected.mean()
            transformed = 1/(selected + 1e-9)
            matrix = sparse.csr_matrix((transformed,(net.src[keep],net.dst[keep])),shape=(net.n,net.n))
            distances = dijkstra(matrix, directed=True, indices=sources)
            distances[np.arange(len(sources)),sources] = np.inf
            finite = np.isfinite(distances)
            rows.append(dict(phase=phase,model=model,draw=draw,seed=seed,policy=policy,source_count=len(sources),
                reachable_pairs=int(finite.sum()), eligible_pairs=len(sources)*(net.n-1),
                coverage=finite.sum()/(len(sources)*(net.n-1)),weighted_average_path=distances[finite].mean(),
                near_zero_directed_edges=int(np.sum(w <= 1e-9))))
    if start == 0:
        write_table(dict(agent_id=net.names[sources]),"reproducibility",f"path_sources_{phase}")
        write_table(rows,"results",f"path_draws_{phase}")
    else:
        write_table(rows,"reproducibility/batches",f"paths_{phase}_{sources_count}_{start:04d}_{start+draws:04d}")
    return pd.DataFrame(rows)


def aligned_matrix(graph, attr, labels):
    indices = pd.Index(labels).get_indexer(graph.vs["name"])
    if (indices < 0).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("Matrix alignment requires distinct known identities")
    edges = np.asarray(graph.get_edgelist(), dtype=int).reshape(-1,2)
    return sparse.csr_matrix((np.asarray(graph.es[attr],float),(indices[edges[:,0]],indices[edges[:,1]])),
                             shape=(len(labels),len(labels)))


def qap_compare(matrix, alternatives, n, seed):
    size = matrix.shape[0] * (matrix.shape[0]-1)
    m1 = matrix.sum()/size
    sd1 = np.sqrt(matrix.power(2).sum()/size - m1*m1)
    info = []
    for other in alternatives:
        m2 = other.sum()/size
        sd2 = np.sqrt(other.power(2).sum()/size - m2*m2)
        offset = m1*m2
        scale = sd1*sd2
        obs = (matrix.multiply(other).sum()/size-offset)/scale
        info.append((other,offset,scale,obs))
    results = np.empty((n,len(info)))
    rng = np.random.default_rng(seed)
    for i in range(n):
        shuffle = rng.permutation(matrix.shape[0])
        shuffled_a = matrix[shuffle,:][:,shuffle]
        for j,(other,offset,scale,obs) in enumerate(info):
            results[i,j] = (shuffled_a.multiply(other).sum()/size-offset)/scale
    return np.asarray([row[3] for row in info]),results


def qap(phase, draws):
    net = load_network(phase)
    a = net.matrix(net.weights("A"))
    b = net.matrix(net.weights("B"))
    o = net.matrix(net.weights("O"))
    correction_seed = int(np.random.SeedSequence([SEED,60,list(PHASES).index(phase)]).generate_state(1)[0])
    observed, distribution = qap_compare(a,[b,o],draws,correction_seed)
    summary = [dict(phase=phase, comparison=label, observed=obs, seed=correction_seed,
                    **empirical_test(obs,arr,tail)) for label,obs,arr,tail in zip(
        ["A–B","A–O","A–B minus A–O"], [*observed, observed[0]-observed[1]],
        [distribution[:,0],distribution[:,1],distribution[:,0]-distribution[:,1]], ["upper","upper","two-sided"])]
    write_table(dict(draw=np.arange(draws), seed=correction_seed, A_B=distribution[:,0],
                     A_O=distribution[:,1], A_B_minus_A_O=distribution[:,0]-distribution[:,1]),
                "results",f"qap_draws_{phase}")
    return summary


def analyze_encoders(phase, draws):
    edges = pd.read_parquet(OUT/"results"/f"canonical_edges_{phase}.parquet")
    vectors = {m:read_vectors(phase,m) for m in ["Qwen3","E5","BGE-M3"]}
    scores = {enc:score_edges(edges,*value) for enc,value in vectors.items()}
    matched = np.logical_and.reduce([np.isfinite(score) for score in scores.values()])
    table = edges.loc[matched].reset_index(drop=True)
    ids = pd.MultiIndex.from_frame(table[KEYS])
    rows, decomp, permutation_rows, anisotropy = [], [], [], []
    for left,right in combinations(scores,2):
        a,b = scores[left][matched],scores[right][matched]
        stats = dict(phase=phase,encoder_a=left,encoder_b=right,n=len(a),
                     missing_outside_intersection=int((~matched).sum()),
                     pearson_r=pearsonr(a,b).statistic,spearman_rho=spearmanr(a,b).statistic,
                     kendall_tau_b=kendalltau(a,b).statistic)
        for k in (1,5,10):
            size = max(1,int(len(ids)*k/100))
            one = set(ids[np.argsort(-a,kind="stable")[:size]])
            two = set(ids[np.argsort(-b,kind="stable")[:size]])
            stats[f"jaccard_{k}"] = len(one&two)/len(one|two)
        rows.append(stats)
    for enc,(ids_v,matrix) in vectors.items():
        table["semantic"] = scores[enc][matched]
        if (table.semantic < 0).any():
            continue
        net = Network(table)
        part, permutations = summarize_weights(phase,enc,net,draws)
        decomp.extend(r for r in part if r["metric"] in PRIMARY)
        permutation_rows.append(permutations)
        rng = np.random.default_rng([SEED,71])
        a,b = rng.integers(len(ids_v),size=(2,8000))
        keep = a != b
        center = matrix.mean(axis=0,dtype=np.float64)
        full = cosine_pairs(a[keep],b[keep],matrix)
        centered = cosine_pairs(a[keep],b[keep],matrix,center=center)
        anisotropy.append(dict(phase=phase,encoder=enc,matched_edge_mean=table.semantic.mean(),
                            matched_edge_sd=table.semantic.std(),samples=len(full),
                            random_pair_mean=full.mean(),random_pair_sd=full.std(),
                            centered_random_pair_mean=centered.mean(),centered_random_pair_sd=centered.std()))
    write_table(pd.concat(permutation_rows),"results",f"encoder_placebo_draws_{phase}")
    return rows,decomp,anisotropy


def homophily(phase, n=100000):
    net = load_network(phase)
    index, vec = read_vectors(phase)
    lookup = index.reindex(net.names).to_numpy(dtype=int)
    observed = net.semantic
    degrees = np.bincount(np.r_[net.u_src,net.u_dst],minlength=net.n)
    rng = np.random.default_rng([SEED,81])
    existing = net.u_src * net.n + net.u_dst
    rows, samples = [], []
    for matched in [False, True]:
        # For the sensitivity reference, sample independently from endpoint stubs.
        accepted = []
        while sum(len(block) for block in accepted) < n:
            endpoints = rng.choice(net.n,size=(2,n),p=degrees/degrees.sum() if matched else None)
            lo,hi = endpoints.min(axis=0),endpoints.max(axis=0)
            key = lo*net.n + hi
            keep = (lo<hi)&~np.isin(key,existing)
            accepted.append(key[keep])
        pair = np.concatenate(accepted)
        if not matched:
            # Uniform sample without replacement. Keep order of first observation.
            _, take = np.unique(pair,return_index=True)
            pair = pair[np.sort(take)]
            while len(pair) < n:
                uv = rng.integers(net.n,size=(2,n))
                lo,hi=uv.min(axis=0),uv.max(axis=0)
                k=lo*net.n+hi
                k=k[(lo<hi)&~np.isin(k,existing)&~np.isin(k,pair)]
                _, pos=np.unique(k,return_index=True)
                pair=np.r_[pair,k[np.sort(pos)]]
        pair=pair[:n]
        placebo = cosine_pairs(lookup[pair//net.n],lookup[pair%net.n],vec)
        label = "degree_endpoint_reference" if matched else "uniform_non_edges"
        samples.append(pd.DataFrame(dict(phase=phase,population=label,semantic=placebo)))
        gap = observed.mean()-placebo.mean()
        rows.append(dict(phase=phase,population=label,n_edges=len(observed),n_non_edges=n,
             edge_mean=observed.mean(),edge_sd=observed.std(ddof=1),non_edge_mean=placebo.mean(),
             non_edge_sd=placebo.std(ddof=1),mean_difference=gap,
             standardized_difference=gap/np.sqrt((observed.var()+placebo.var())/2),
             conditional_non_edge_mc_se=placebo.std(ddof=1)/np.sqrt(n),
             non_edge_q025=np.quantile(placebo,.025),non_edge_q975=np.quantile(placebo,.975)))
    samples.append(pd.DataFrame(dict(phase=phase,population="observed_unordered_edges",semantic=observed)))
    write_table(pd.concat(samples),"results",f"homophily_draws_{phase}")
    semantics = net.semantic[net.dyad]
    return rows,dict(phase=phase,n=len(semantics),mean=semantics.mean(),sd=semantics.std(ddof=1),
        q025=np.quantile(semantics,.025),median=np.median(semantics),q975=np.quantile(semantics,.975),
        pearson_r=pearsonr(net.frequency,semantics).statistic,spearman_rho=spearmanr(net.frequency,semantics).statistic)


def enhanced_rank(phase, draws):
    edges = pd.read_parquet(OUT/"results"/f"canonical_edges_{phase}.parquet")
    rows, distributions = [], []
    for variant in ["Rank-S","Rank-Both"]:
        net = Network(edges)
        net.semantic = rank_unit(net.semantic)
        if variant == "Rank-Both":
            net.frequency = rank_unit(net.frequency)
            net.reference = net.partition(net.frequency)
            net.reference_within = net.reference[net.src] == net.reference[net.dst]
        result, data = summarize_weights(phase,variant,net,draws,rank=True)
        rows.extend(result)
        distributions.append(data)
    write_table(pd.concat(distributions),"results",f"rank_placebo_draws_{phase}")
    return rows


def pool_window_vectors(window_events, start, end):
    directory = ARCHIVE / "moltbook_qwen_embeddings" / "text_level"
    vectors = np.load(directory / "text_embeddings_qwen3_06b_all.npy", mmap_mode="r")
    names = pd.Index(pd.unique(window_events[KEYS].to_numpy().ravel())).dropna().sort_values()
    sums = np.zeros((len(names),vectors.shape[1]),dtype=np.float64)
    counts = np.zeros(len(names),dtype=np.int64)
    for part in sorted((directory / "text_embedding_index_qwen3_06b_all_parts").glob("*.parquet")):
        frame = pd.read_parquet(part, columns=["author_id","created_at","row_idx"])
        frame = frame.loc[frame.created_at.ge(start)&frame.created_at.lt(end)&frame.author_id.isin(names)]
        codes = names.get_indexer(frame.author_id)
        pos = frame.row_idx.to_numpy(dtype=int)
        for start_at in range(0,len(pos),8192):
            sl = slice(start_at,start_at+8192)
            np.add.at(sums,codes[sl],vectors[pos[sl]])
        counts += np.bincount(codes,minlength=len(names))
    have = counts > 0
    result = sums[have]
    result /= np.linalg.norm(result,axis=1)[:,None]
    return pd.Series(np.arange(have.sum()),index=names[have]),result


def matched_windows(phase, draws):
    raw = {p: pd.read_parquet(ARCHIVE/"data"/"temporal_splits"/suffix/"interactions.parquet")
           for p,suffix in PHASES.items()}
    duration = min(SPLIT-raw["early"].timestamp.min(),raw["development"].timestamp.max()-SPLIT).floor("D")
    start,end = (SPLIT-duration,SPLIT) if phase=="early" else (SPLIT,SPLIT+duration)
    events = raw[phase].loc[raw[phase].timestamp.ge(start)&raw[phase].timestamp.lt(end)]
    vectors = pool_window_vectors(events,start,end)
    edges,_,_,_,_ = prepare_phase(phase,events=events,vectors=vectors)
    net = Network(edges)
    rows, dist = summarize_weights(phase,"matched_duration_window_only_semantics",net,draws)
    write_table(dist,"results",f"equal_window_placebo_draws_{phase}")
    return [dict(start_utc=start,end_utc_exclusive=end,days=duration.days,events=len(events),edges=len(edges),**r)
            for r in rows if r["metric"] in PRIMARY]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis",choices=["diffusion","paths","qap","encoders","homophily","ranks","windows"])
    parser.add_argument("--phase",choices=PHASES,required=True)
    parser.add_argument("--draws",type=int,default=100)
    parser.add_argument("--trials",type=int,default=1000)
    parser.add_argument("--sources",type=int,default=64)
    parser.add_argument("--start",type=int,default=0,help="Starting permutation index for path batches")
    args = parser.parse_args()
    p, n = args.phase,args.draws
    t = time.perf_counter()
    if args.analysis=="diffusion":
        write_table(diffusion(p,n,args.trials),"results",f"diffusion_comparisons_{p}")
    elif args.analysis=="paths":
        path_length(p,n,args.sources,start=args.start)
    elif args.analysis=="qap":
        write_table(qap(p,n),"results",f"qap_results_{p}")
    elif args.analysis=="encoders":
        for label,rows in zip(["encoder_robustness","encoder_decomposition","encoder_anisotropy"],analyze_encoders(p,n)):
            write_table(rows,"results",f"{label}_{p}")
    elif args.analysis=="homophily":
        rows, corr = homophily(p)
        write_table(rows,"results",f"homophily_results_{p}")
        write_table([corr],"results",f"frequency_semantic_correlations_{p}")
    elif args.analysis=="ranks":
        write_table(enhanced_rank(p,n),"results",f"rank_normalization_{p}")
    elif args.analysis=="windows":
        write_table(matched_windows(p,n),"results",f"equal_window_robustness_{p}")
    print(args.analysis,p,f"{time.perf_counter()-t:.1f}s",flush=True)


if __name__ == "__main__":
    main()

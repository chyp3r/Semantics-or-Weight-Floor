"""Seeded structural null and separate rewiring adequacy spot checks."""
import argparse
import random
import time

import igraph as ig
import numpy as np
import pandas as pd

from models.network_models import generate_degree_preserving_null_graph
from revised_data import PHASES, write_table
from revised_metrics import LEIDEN_SEED, empirical_test
from run_revised import SEED, load_network


def run_null(phase, draws, start):
    net = load_network(phase)
    weights = net.weights("B")
    net.graph.es["weight"] = weights.tolist()
    net.graph.vs["name"] = net.names.tolist()
    target_in = np.bincount(net.dst,minlength=net.n)
    target_out = np.bincount(net.src,minlength=net.n)
    observed = net.metrics(weights, detailed=True, rank=False)
    sorted_codes = np.sort(net.code)
    rows = []
    for draw in range(start,start+draws):
        for attempts in ([2,10] if draw < 5 else [2]):
            seed = int(np.random.SeedSequence([SEED,52,list(PHASES).index(phase),draw]).generate_state(1)[0])
            graph = generate_degree_preserving_null_graph(net.graph,n_rewires=attempts,seed=seed)
            edges = np.asarray(graph.get_edgelist())
            src,dst=edges.T
            assert graph.is_simple() and graph.vs["name"] == net.graph.vs["name"]
            np.testing.assert_array_equal(target_in,np.bincount(dst,minlength=net.n))
            np.testing.assert_array_equal(target_out,np.bincount(src,minlength=net.n))
            retained = graph.es["weight"]
            missing_rewired_attributes = sum(value is None for value in retained)
            # The original notebook assigned vectors positionally after rewiring.
            assigned = weights.copy()
            np.testing.assert_array_equal(np.sort(assigned),np.sort(weights))
            rng = np.random.default_rng([seed,19])
            shuffled = rng.permutation(weights)
            codes = src*net.n+dst
            order = np.argsort(codes)
            rev = dst*net.n+src
            pos = np.searchsorted(codes[order],rev).clip(max=len(codes)-1)
            rmask = codes[order[pos]]==rev
            within = net.reference[src]==net.reference[dst]
            place = np.searchsorted(sorted_codes,codes).clip(max=len(codes)-1)
            overlap = (sorted_codes[place] == codes).mean()
            for name,w in [("historical_positional_assignment",assigned),("independent_weight_shuffle",shuffled)]:
                out_strength = np.bincount(src,w,net.n)
                in_strength = np.bincount(dst,w,net.n)
                r = np.minimum(w[rmask],w[order[pos][rmask]]).sum()/w.sum()
                q,gap = net.partition_metrics(w,within,out_strength,in_strength,net.reference)
                strength = out_strength+in_strength
                club = strength >= np.quantile(strength,.9)
                inside = w[club[src]&club[dst]]
                row = dict(phase=phase,draw=draw,attempts_per_edge=attempts,seed=seed,weight_policy=name,
                           original_edge_overlap=overlap,missing_rewired_attributes=missing_rewired_attributes,
                           reciprocity=r,flow_hierarchy=1-r,modularity_common=q,
                           isolation_common=gap,rich_club_historical_mean=inside.mean() if len(inside) else np.nan,
                           weight_source_degree_r=np.corrcoef(w,target_out[src])[0,1],
                           weight_target_degree_r=np.corrcoef(w,target_in[dst])[0,1])
                if draw < 100 and attempts == 2 and name == "independent_weight_shuffle":
                    ig.set_random_number_generator(random.Random(LEIDEN_SEED))
                    membership=np.asarray(graph.community_leiden(weights=w.tolist(),objective_function="modularity",
                                          resolution=1,n_iterations=2).membership)
                    row["modularity_independent"],row["isolation_independent"] = net.partition_metrics(
                        w,membership[src]==membership[dst],out_strength,in_strength,membership)
                rows.append(row)
        if (draw+1-start)%10==0:
            write_table(rows,"reproducibility/batches",f"null_{phase}_{start:04d}")
            print(phase,draw,flush=True)
    write_table(rows,"reproducibility/batches",f"null_{phase}_{start:04d}")
    return observed


def summarize_null():
    from revised_data import OUT

    paths = sorted((OUT/"reproducibility"/"batches").glob("null_*.csv"))
    all_draws = pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    write_table(all_draws,"results","null_model_draws")
    metrics=["reciprocity","modularity_common","modularity_independent","isolation_common",
             "isolation_independent","rich_club_historical_mean","flow_hierarchy"]
    summaries,convergence=[],[]
    for phase in PHASES:
        observed=load_network(phase).metrics(load_network(phase).weights("B"),detailed=True,rank=False)
        main=all_draws.loc[(all_draws.phase==phase)&(all_draws.attempts_per_edge==2)]
        for policy,values in main.groupby("weight_policy"):
            values=values.sort_values("draw")
            for metric in metrics:
                if metric not in values or not values[metric].notna().any():
                    continue
                obs = observed[metric]
                for n in [25,50,100,250,500]:
                    if len(values) >= n and values[metric].iloc[:n].notna().sum()==n:
                        convergence.append(dict(phase=phase,policy=policy,metric=metric,observed=obs,
                            **empirical_test(obs,values[metric].iloc[:n])))
                summaries.append(dict(phase=phase,policy=policy,metric=metric,observed=obs,
                                      **empirical_test(obs,values[metric])))
    write_table(summaries,"results","null_model_statistics")
    write_table(convergence,"results","null_convergence")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=PHASES)
    parser.add_argument("--draws",type=int,default=100)
    parser.add_argument("--start",type=int,default=0)
    args=parser.parse_args()
    t=time.perf_counter()
    if args.phase:
        run_null(args.phase,args.draws,args.start)
    else:
        summarize_null()
    print(f"seconds={time.perf_counter()-t:.1f}",flush=True)

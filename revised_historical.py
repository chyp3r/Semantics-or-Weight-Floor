"""Execute historical checks that are independent of the original runner."""
import argparse
import itertools
import time

import igraph as ig
import numpy as np
import pandas as pd

from metrics.topology import calculate_topological_metrics
from revised_data import ARCHIVE, HISTORICAL, OUT, PHASES, write_table
from revised_metrics import empirical_test
from revised_supplement import aligned_matrix, qap_compare
from run_revised import SEED, load_network
from utils.graph_utils import build_graph_safe


def legacy_graph(phase, model):
    suffix = PHASES[phase]
    root = HISTORICAL / "edge_features"
    if model == "A":
        path, attr = root / f"frequency_edges_{phase}.parquet", "freq_weight"
    elif model == "B":
        path, attr = root / f"hybrid_edges_qwen3_06b_{suffix}.parquet", "hybrid_weight"
    else:
        path = HISTORICAL / "ablation" / f"model_c_random_semantic_edges_{phase}.parquet"
        attr = "hybrid_weight"
    return build_graph_safe(pd.read_parquet(path),attr),attr


def topology(phase):
    net = load_network(phase)
    hist,_ = legacy_graph(phase,"A")
    rows = [dict(phase=phase,population=tag,**calculate_topological_metrics(g))
            for tag,g in [("historical",hist),("corrected_ABOP",net.graph)]]
    degrees = []
    for tag,g,names in [("historical",hist,hist.vs["name"]),("corrected_ABOP",net.graph,net.names)]:
        degrees.append(pd.DataFrame(dict(phase=phase,population=tag,agent_id=names,
                        in_degree=g.indegree(),out_degree=g.outdegree())))
    write_table(rows,"results",f"topology_{phase}")
    write_table(pd.concat(degrees),"results",f"degree_distributions_{phase}")


def exact_paths(phase):
    net = load_network(phase)
    rows = []
    coverage = {}
    for model in ("A","B","O"):
        w = net.weights(model)
        for policy in ["historical_regularizer","positive_common_support"]:
            if policy=="historical_regularizer":
                graph = net.graph
                w_use = w
            else:
                pos = np.flatnonzero(net.frequency>0)
                graph = net.graph.subgraph_edges(pos.tolist(),delete_vertices=False)
                w_use = w[pos]/w[pos].mean()
            length = graph.average_path_length(directed=True,unconn=True,weights=(1/(w_use+1e-9)).tolist())
            if policy not in coverage:
                coverage[policy] = graph.path_length_hist(directed=True).unconnected
            unreachable = coverage[policy]
            pairs = net.n*(net.n-1)
            rows.append(dict(phase=phase,population="corrected_ABOP",model=model,policy=policy,
                        weighted_average_path=length,reachable_pairs=pairs-unreachable,eligible_pairs=pairs,
                        coverage=1-unreachable/pairs))
            write_table(rows,"results",f"path_exact_{phase}")
    for model in ("A","B"):
        graph,attr = legacy_graph(phase,model)
        w = np.asarray(graph.es[attr])
        length = graph.average_path_length(directed=True,unconn=True,weights=(1/(w+1e-9)).tolist())
        unreachable = graph.path_length_hist(directed=True).unconnected
        pairs = graph.vcount()*(graph.vcount()-1)
        rows.append(dict(phase=phase,population="historical",model=model,policy="historical_regularizer",
                    weighted_average_path=length,reachable_pairs=pairs-unreachable,eligible_pairs=pairs,
                    coverage=1-unreachable/pairs))
        write_table(rows,"results",f"path_exact_{phase}")
    write_table(rows,"results",f"path_exact_{phase}")


def historical_qap(phase,n):
    ga,attr_a = legacy_graph(phase,"A")
    gb,attr_b = legacy_graph(phase,"B")
    gc,attr_c = legacy_graph(phase,"historical_random_agent_vectors")
    names = sorted(set(itertools.chain.from_iterable(g.vs["name"] for g in [ga,gb,gc])))
    matrices = [aligned_matrix(g,attr,names) for g,attr in [(ga,attr_a),(gb,attr_b),(gc,attr_c)]]
    for matrix in matrices:
        matrix.setdiag(0.)
        matrix.eliminate_zeros()
    seed = int(np.random.SeedSequence([SEED,61,list(PHASES).index(phase)]).generate_state(1)[0])
    obs, null = qap_compare(matrices[0],matrices[1:],n,seed)
    rows = [dict(phase=phase,comparison=name,observed=ob,seed=seed,**empirical_test(ob,ref,"upper"))
            for name,ob,ref in zip(["Historical A–B aligned","Historical A–random vectors aligned"],obs,null.T)]
    write_table(rows,"results",f"historical_qap_{phase}")
    write_table(dict(draw=np.arange(n),A_B=null[:,0],A_random_vectors=null[:,1]),
                "results",f"historical_qap_draws_{phase}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis",choices=["topology","paths","qap"])
    parser.add_argument("--phase",choices=PHASES,required=True)
    parser.add_argument("--draws",type=int,default=1000)
    args=parser.parse_args()
    t=time.perf_counter()
    if args.analysis=="topology":
        topology(args.phase)
    elif args.analysis=="paths":
        exact_paths(args.phase)
    else:
        historical_qap(args.phase,args.draws)
    print(args.analysis,args.phase,f"{time.perf_counter()-t:.1f}s",flush=True)

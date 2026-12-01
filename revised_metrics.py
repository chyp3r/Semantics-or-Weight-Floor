"""Weight controls and metrics for the corrected Moltbook experiment."""
import heapq
import random

import igraph as ig
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.stats import kendalltau

from models.network_models import compute_hybrid_weights
from revised_data import KEYS, coordinates, undirected_keys

LEIDEN_SEED = 72321


def empirical_test(observed, reference, tail="two-sided"):
    values = np.asarray(reference, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if tail not in {"lower", "upper", "two-sided"}:
        raise ValueError(f"Unknown permutation tail {tail!r}")
    empty = dict(p=np.nan, z=np.nan, reference_mean=np.nan, reference_sd=np.nan,
                 reference_q025=np.nan, reference_q975=np.nan)
    if not n:
        return dict(**empty, n=n, tail=tail, resolution=np.nan)
    average = values.mean()
    std = values.std(ddof=1) if n > 1 else np.nan
    low_tail = 1 + np.count_nonzero(values <= observed)
    high_tail = 1 + np.count_nonzero(values >= observed)
    b = {"lower": low_tail, "upper": high_tail, "two-sided": 2 * min(low_tail, high_tail)}[tail]
    p = min(1., b / (n + 1)) if np.isfinite(observed) and std > 0 else np.nan
    lo, hi = np.quantile(values, [.025, .975])
    resolution = (2 if tail == "two-sided" else 1) / (n + 1)
    return dict(p=p, z=(observed-average) / std if std > 0 else np.nan,
                reference_mean=average, reference_sd=std, reference_q025=lo, reference_q975=hi,
                n=n, tail=tail, resolution=resolution)


def holm(values):
    p = np.asarray(values, float)
    adjusted = np.full(len(p), np.nan)
    order = np.argsort(p)
    order = order[np.isfinite(p[order])]
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return adjusted


def rank_unit(values):
    from scipy.stats import rankdata

    return (rankdata(values, method="average") - .5) / len(values)


def exact_core(matrix, lower_bound=0.0):
    """Largest induced minimum strength, pruning first at a witnessed lower bound."""
    mask = np.ones(matrix.shape[0], dtype=bool)
    while True:
        current = matrix @ mask.astype(float)
        remove = mask & (current < lower_bound - 1e-10)
        if not remove.any():
            break
        mask[remove] = False
    work = matrix[mask][:, mask].tocsr()
    strengths = np.asarray(work.sum(axis=1)).ravel()
    queue = list(zip(strengths.tolist(), range(len(strengths))))
    heapq.heapify(queue)
    taken = np.zeros(len(queue), dtype=bool)
    max_minimum = lower_bound
    while queue:
        value, node = heapq.heappop(queue)
        if taken[node] or value != strengths[node]:
            continue
        taken[node] = True
        max_minimum = max(max_minimum, value)
        start, end = work.indptr[node:node+2]
        neighbors = work.indices[start:end]
        alive = ~taken[neighbors]
        neighbors = neighbors[alive]
        updated = strengths[neighbors] - work.data[start:end][alive]
        strengths[neighbors] = updated
        for pair in zip(updated.tolist(), neighbors.tolist()):
            heapq.heappush(queue, pair)
    return max_minimum


def historical_core(matrix):
    keep = np.ones(matrix.shape[0], dtype=bool)
    value = 0.0
    while keep.any():
        strengths = matrix @ keep.astype(float)
        alive = strengths[keep]
        value = max(value, float(alive.min()))
        keep &= strengths > np.quantile(alive, .05)
    return value


class Network:
    def __init__(self, edges):
        edges = edges.sort_values(KEYS)
        self.names, self.src, self.dst = coordinates(edges)
        self.n = len(self.names)
        self.code = self.src * self.n + self.dst
        if len(np.unique(self.code)) != len(self.code) or (self.src == self.dst).any():
            raise ValueError("Network requires unique, non-diagonal directed edges")
        lo, hi = undirected_keys(self.src, self.dst)
        keys, self.dyad, counts = np.unique(lo * self.n + hi, return_inverse=True, return_counts=True)
        self.counts = counts
        self.u_src, self.u_dst = keys // self.n, keys % self.n
        self.frequency = edges.frequency.to_numpy(dtype=float)
        self.semantic = self.dyad_scores(edges.semantic)
        self.reciprocal_forward = np.flatnonzero((counts[self.dyad] == 2) & (self.src < self.dst))
        reverse_key = self.dst[self.reciprocal_forward] * self.n + self.src[self.reciprocal_forward]
        order = np.argsort(self.code)
        self.reciprocal_reverse = order[np.searchsorted(self.code[order], reverse_key)]
        self.graph = ig.Graph(n=self.n, edges=list(zip(self.src.tolist(), self.dst.tolist())), directed=True)
        self.undirected = ig.Graph(n=self.n, edges=list(zip(self.u_src.tolist(), self.u_dst.tolist())))
        self.reference = self.partition(self.frequency)
        self.reference_within = self.reference[self.src] == self.reference[self.dst]
        self.base_rank = None

    def dyad_scores(self, semantic):
        semantic = np.asarray(semantic, dtype=float)
        if not np.isfinite(semantic).all():
            raise ValueError("Semantic weights must be finite")
        means = np.bincount(self.dyad, weights=semantic) / self.counts
        if not np.allclose(means[self.dyad], semantic, atol=2e-6, rtol=0):
            raise ValueError("Reciprocal cosine differs beyond float tolerance")
        return means

    def weights(self, model, gamma=.5, seed=None, scores=None):
        semantic = self.semantic if scores is None else scores
        if model == "A" or gamma == 0:
            return self.frequency.copy()
        if model == "B":
            values = semantic[self.dyad]
        elif model == "O":
            values = np.average(semantic, weights=self.counts)
        elif model == "P":
            values = np.random.default_rng(seed).permutation(semantic)[self.dyad]
        else:
            raise ValueError(model)
        return compute_hybrid_weights(self.frequency, values, 1-gamma, gamma)

    def matrix(self, weights):
        return sparse.csr_matrix((weights, (self.src, self.dst)), shape=(self.n, self.n))

    def partition(self, weights):
        if not weights.sum():
            return np.arange(self.n)
        ig.set_random_number_generator(random.Random(LEIDEN_SEED))
        return np.asarray(self.graph.community_leiden(objective_function="modularity",
                          weights=weights.tolist(), resolution=1, n_iterations=2).membership)

    def partition_metrics(self, weights, within, out_strength, in_strength, labels):
        total = weights.sum()
        if not total:
            return np.nan, np.nan
        within_sum = weights[within].sum()
        expected = np.dot(np.bincount(labels, out_strength), np.bincount(labels, in_strength))
        q = within_sum / total - expected / total**2
        outside_sum = weights[~within].sum()
        gap = within_sum / within.sum() / (outside_sum / (~within).sum()) if within.any() and outside_sum > 0 else np.nan
        return q, gap

    def centrality(self, weights, uw):
        pr = np.asarray(self.graph.pagerank(damping=.85, weights=weights.tolist(), implementation="prpack"))
        mat = sparse.csr_matrix((uw, (self.u_src, self.u_dst)), shape=(self.n,self.n))
        mat += mat.T
        if not mat.nnz or not np.any(mat.data):
            return pr, np.full(self.n, np.nan), np.nan
        eigenvalue, vectors = eigsh(mat, k=1, which="LA", tol=1e-10, v0=np.ones(self.n))
        eig = np.abs(vectors[:,0])
        eig[eig <= eig.max() * 1e-10] = 0
        residual = np.linalg.norm(mat @ eig - eigenvalue[0] * eig)
        return pr, eig, residual

    def detailed_metrics(self, weights):
        w = np.asarray(weights, dtype=float)
        incoming = np.bincount(self.dst, weights=w, minlength=self.n)
        outgoing = np.bincount(self.src, weights=w, minlength=self.n)
        membership = self.partition(w)
        within = membership[self.src] == membership[self.dst]
        q, gap = self.partition_metrics(w, within, outgoing, incoming, membership)
        uw = np.bincount(self.dyad, weights=w) / self.counts
        local = np.asarray(self.undirected.transitivity_local_undirected(weights=uw.tolist(), mode="nan"))
        finite = local[np.isfinite(local)]
        return dict(modularity_independent=q, isolation_independent=gap,
                    leiden_communities=len(np.unique(membership)),
                    clustering=finite.mean() if finite.size else np.nan,
                    clustering_defined_nodes=finite.size)

    def metrics(self, weights, *, detailed=False, rank=True):
        w = np.asarray(weights, dtype=float)
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Weight vectors must be finite and nonnegative")
        incoming = np.bincount(self.dst, weights=w, minlength=self.n)
        outgoing = np.bincount(self.src, weights=w, minlength=self.n)
        strengths = incoming + outgoing
        total = w.sum()
        r = 2 * np.minimum(w[self.reciprocal_forward], w[self.reciprocal_reverse]).sum() / total if total else np.nan
        q, gap = self.partition_metrics(w, self.reference_within, outgoing, incoming, self.reference)
        core_matrix = self.matrix(w)
        core_matrix += core_matrix.T
        fast_core = historical_core(core_matrix)
        core = exact_core(core_matrix, fast_core)
        elite = strengths >= np.quantile(strengths, .90)
        inside = w[elite[self.src] & elite[self.dst]]
        historical_rich = inside.mean() if inside.size else np.nan
        top = np.partition(w, -len(inside))[-len(inside):].sum() if inside.size else 0.
        result = dict(reciprocity=r, flow_hierarchy=1-r, modularity_common=q, isolation_common=gap,
                      s_core_exact=core, s_core_historical_algorithm=fast_core,
                      rich_club_historical_mean=historical_rich,
                      rich_club_global_top_mass=inside.sum()/top if top > 0 else np.nan,
                      mean_edge_weight=w.mean())
        uw = np.bincount(self.dyad, weights=w) / self.counts
        if rank and self.n > 2:
            p, e, residual = self.centrality(w, uw)
            if self.base_rank is None:
                if np.array_equal(w, self.frequency):
                    self.base_rank = (p, e)
                else:
                    baseline = np.bincount(self.dyad, weights=self.frequency) / self.counts
                    self.base_rank = self.centrality(self.frequency, baseline)[:2]
            result.update(pagerank_tau=kendalltau(np.round(self.base_rank[0],15), np.round(p,15)).statistic,
                          eigenvector_tau=kendalltau(np.round(self.base_rank[1],12), np.round(e,12)).statistic,
                          eigenvector_residual=residual)
        if detailed:
            result.update(self.detailed_metrics(w))
        return result

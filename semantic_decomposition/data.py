"""Canonical Moltbook edge populations derived from the archived event export."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from utils.graph_utils import log_minmax_normalize

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parents[1]
ARCHIVE = PROJECT / "data" / "moltbook_project"
HISTORICAL = PROJECT / "moltbook_project"
OUT = REPO / "output" / "revised_semantic_decomposition"
SPLIT = pd.Timestamp("2026-02-22", tz="UTC")
PHASES = {"early": "before_2026_02_22", "development": "after_2026_02_22"}
KEYS = ["source_agent", "target_agent"]
OLD_KEYS = ["source_author_id", "target_author_id"]
ENCODERS = {"Qwen3": "qwen", "E5": "e5", "BGE-M3": "bge_m3"}


def write_table(frame, directory, name):
    path = OUT / directory / (name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    pd.DataFrame(frame).to_csv(temp, index=False)
    temp.replace(path)


def aggregate(events):
    """Keep distinct replies, aggregate their counts across reply types."""
    valid = events.dropna(subset=KEYS)
    valid = valid.loc[valid[KEYS[0]].ne(valid[KEYS[1]])]
    return valid.groupby(KEYS, sort=True).size().rename("count").reset_index()


def undirected_keys(source, target):
    return np.minimum(source, target), np.maximum(source, target)


def coordinates(frame):
    names = pd.Index(pd.unique(frame[KEYS].to_numpy().ravel())).sort_values()
    return names, *(names.get_indexer(frame[key]) for key in KEYS)


def graph_summary(frame):
    names, src, dst = coordinates(frame.dropna(subset=KEYS))
    n = len(names)
    mat = sparse.csr_matrix((np.ones(len(src), dtype=bool), (src, dst)), shape=(n, n))
    count, labels = connected_components(mat, directed=True, connection="weak")
    gcc = int(np.bincount(labels).max()) if n else 0
    diag = int(mat.diagonal().sum())
    return dict(nodes=n, edges=len(frame), unique_directed_edges=mat.nnz, weak_components=count,
                giant_weak_nodes=gcc, giant_weak_share=gcc / n if n else np.nan,
                reciprocal_dyads=(mat.multiply(mat.T).nnz - diag) // 2,
                self_loop_dyads=diag)


def read_vectors(phase, encoder="Qwen3"):
    name = ENCODERS[encoder]
    folder = ARCHIVE / f"moltbook_{name}_embeddings" / "agent_level"
    part = f"qwen3_06b_{PHASES[phase]}" if name == "qwen" else phase
    index = pd.read_parquet(folder / f"agent_embedding_index_{part}.parquet")
    path = folder / f"agent_embeddings_{part}.npy"
    if index.author_id.duplicated().any() or index.row_idx.duplicated().any():
        raise ValueError(f"Nonunique embedding keys in {path}")
    return index.set_index("author_id").row_idx, np.load(path, mmap_mode="r")


def cosine_pairs(left, right, vectors, *, center=None):
    result = np.empty(len(left), dtype=np.float64)
    for start in range(0, len(left), 8192):
        sl = slice(start, start + 8192)
        u = np.asarray(vectors[left[sl]], dtype=np.float64)
        v = np.asarray(vectors[right[sl]], dtype=np.float64)
        if center is not None:
            u -= center
            v -= center
        denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        result[sl] = np.einsum("ij,ij->i", u, v) / denom
    return np.clip(result, -1, 1)


def score_edges(edges, index, vectors):
    left, right = [edges[key].map(index).to_numpy(dtype=float) for key in KEYS]
    ok = np.isfinite(left) & np.isfinite(right)
    scores = np.full(len(edges), np.nan)
    scores[ok] = cosine_pairs(left[ok].astype(int), right[ok].astype(int), vectors)
    return scores


def prepare_phase(phase, events=None, vectors=None):
    suffix = PHASES[phase]
    event_path = ARCHIVE / "data" / "temporal_splits" / suffix / "interactions.parquet"
    historical_path = HISTORICAL / "edge_features" / f"frequency_edges_{phase}.parquet"
    semantic_path = ARCHIVE / "moltbook_qwen_embeddings" / "edge_features" / f"semantic_edges_qwen3_06b_{suffix}.parquet"
    historical = pd.read_parquet(historical_path)
    reference = pd.read_parquet(semantic_path)
    events = pd.read_parquet(event_path) if events is None else events
    index, embeddings = read_vectors(phase) if vectors is None else vectors
    edges = aggregate(events)
    edges["semantic"] = score_edges(edges, index, embeddings)
    invalid = ~np.isfinite(edges.semantic.to_numpy())
    missing = edges.loc[invalid].copy()
    edges = edges.loc[~invalid].copy()
    if (edges.semantic < 0).any():
        raise ValueError("Negative cosine requires an explicit nonnegative weighting convention")
    edges["frequency"] = log_minmax_normalize(edges["count"])
    edges.insert(0, "phase", phase)
    return edges, missing, events, historical, reference


def phase_audit(phase, edges, missing, events, historical, reference):
    raw = events.dropna(subset=KEYS)
    loops = raw[KEYS[0]].eq(raw[KEYS[1]])
    begin, end = events.timestamp.min(), events.timestamp.max()
    count_norm = log_minmax_normalize(historical.raw_interaction_count)
    source_semantic = reference.cosine_similarity
    result = dict(
        phase=phase, observation_start_utc=begin, observation_end_utc=end,
        elapsed_days=(end - begin).total_seconds() / 86400,
        source_events=len(events), raw_unique_agents=len(pd.unique(raw[KEYS].to_numpy().ravel())),
        exact_duplicate_events=int(events.duplicated().sum()),
        duplicate_reply_content_ids=int(events.source_content_id.dropna().duplicated().sum()),
        valid_id_rows=len(raw), missing_id_rows=len(events) - len(raw),
        missing_timestamp=int(events.timestamp.isna().sum()), self_loop_records=int(loops.sum()),
        repeated_directed_records=int(raw.duplicated(KEYS).sum()),
        historical_parallel_rows=int(historical.duplicated(OLD_KEYS).sum()),
        historical_duplicate_type_rows=int(historical.duplicated(OLD_KEYS + ["interaction_type"]).sum()),
        historical_raw_count_sum=int(historical.raw_interaction_count.sum()),
        historical_nonfinite_frequency=int((~np.isfinite(historical.freq_weight)).sum()),
        historical_frequency_normalization_max_error=float(abs(count_norm - historical.freq_weight).max()),
        historical_semantic_missing=int((~np.isfinite(source_semantic)).sum()),
        historical_semantic_exact_one=int(source_semantic.eq(1).sum()),
        historical_semantic_above_one=int(source_semantic.gt(1).sum()),
        missing_semantic_dyads=len(missing), excluded_for_semantics_events=int(missing["count"].sum()),
        included_events=int(edges["count"].sum()), identity_merges=0,
        distinct_agent_exact_cos_one=int(edges.semantic.eq(1).sum()),
        zero_frequency_edges=int(edges.frequency.eq(0).sum()),
    )
    for prefix, frame in [("raw", raw), ("clean", edges)]:
        result.update({f"{prefix}_{key}": val for key, val in graph_summary(frame).items()})
    for label, values in [("cached", source_semantic), ("clean", edges.semantic)]:
        result.update({f"{label}_semantic_{stat}": val for stat, val in values.describe(
            percentiles=[.025, .25, .5, .75, .975]).items()})
    cached = reference.groupby(OLD_KEYS, sort=False).cosine_similarity.mean().rename("cached")
    matched = edges.merge(cached.reset_index(), left_on=KEYS, right_on=OLD_KEYS)
    differences = abs(matched.semantic - matched.cached)
    result["cached_cosine_max_abs_error"] = float(differences.max())
    result["cached_cosine_mean_abs_error"] = float(differences.mean())
    for key, count in events.interaction_type.value_counts().items():
        result[str(key)] = int(count)
    return result


def run_audit():
    results_dir = OUT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stats, cleaning, topology = [], [], []
    for phase in PHASES:
        edges, missing, events, historical, reference = prepare_phase(phase)
        stats.append(phase_audit(phase, edges, missing, events, historical, reference))
        for population, frame in [
            ("historical", historical.rename(columns=dict(zip(OLD_KEYS, KEYS)))),
            ("clean", edges),
        ]:
            topology.append(dict(phase=phase, population=population, **graph_summary(frame)))
        valid = events.dropna(subset=KEYS)
        self_loop = valid.loc[valid[KEYS[0]].eq(valid[KEYS[1]])].groupby(KEYS).size()
        clean_loops = self_loop.rename("count").reset_index().assign(reason="verified_self_loop")
        clean_missing = missing[KEYS + ["count"]].assign(reason="missing_phase_embedding")
        invalid_ids = events.loc[events[KEYS].isna().any(axis=1), KEYS].assign(
            count=1, reason="missing_agent_id")
        cleaning.append(pd.concat([clean_loops, clean_missing, invalid_ids]).assign(phase=phase))
        edges.to_parquet(results_dir / f"canonical_edges_{phase}.parquet", index=False)
        print(phase, len(edges), flush=True)
    write_table(stats, "audit", "data_audit")
    write_table(pd.concat(cleaning), "audit", "cleaning_log")
    write_table(topology, "results", "topology_basic")


if __name__ == "__main__":
    run_audit()

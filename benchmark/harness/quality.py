"""Correctness gate: embedding agreement with baseline reference + retrieval quality. numpy only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def cosine_stats(ref: np.ndarray, emb: np.ndarray) -> dict:
    """Row-wise cosine between reference and variant embeddings (both [N, D])."""
    ref = np.asarray(ref, dtype=np.float64)
    emb = np.asarray(emb, dtype=np.float64)
    if ref.shape != emb.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {emb.shape}")
    num = (ref * emb).sum(1)
    den = np.linalg.norm(ref, axis=1) * np.linalg.norm(emb, axis=1)
    cos = num / np.maximum(den, 1e-12)
    return {"n": len(cos), "mean": float(cos.mean()), "min": float(cos.min()), "p01": float(np.percentile(cos, 1))}


def query_ranks(query_emb: np.ndarray, doc_emb: np.ndarray, relevant_doc) -> np.ndarray:
    """1-based rank of each query's relevant doc (ties: stable order)."""
    q = np.asarray(query_emb, dtype=np.float64)
    d = np.asarray(doc_emb, dtype=np.float64)
    if len(q) != len(relevant_doc):
        raise ValueError("relevant_doc length must equal number of queries")
    scores = q @ d.T
    order = np.argsort(-scores, axis=1, kind="stable")
    rel = np.asarray(relevant_doc)
    return np.array([int(np.where(order[i] == rel[i])[0][0]) + 1 for i in range(len(q))])


def ndcg10_from_ranks(ranks: np.ndarray) -> np.ndarray:
    return np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)


def per_query_ndcg10(query_emb: np.ndarray, doc_emb: np.ndarray, relevant_doc: list[int]) -> np.ndarray:
    """NDCG@10 of each query (binary relevance, one relevant doc): shape [n_queries]."""
    return ndcg10_from_ranks(query_ranks(query_emb, doc_emb, relevant_doc))


def retrieval_metrics(query_emb: np.ndarray, doc_emb: np.ndarray, relevant_doc: list[int], ks=(1, 5, 10)) -> dict:
    """Binary relevance, one relevant doc per query. Returns Recall@K and NDCG@10 (ties: stable order)."""
    ranks = query_ranks(query_emb, doc_emb, relevant_doc)
    out = {"n_queries": len(ranks), "n_docs": len(doc_emb)}
    for k in ks:
        out[f"recall@{k}"] = float((ranks <= k).mean())
    out["ndcg@10"] = float(ndcg10_from_ranks(ranks).mean())
    return out


def paired_ci(
    run: np.ndarray,
    base: np.ndarray,
    groups: np.ndarray,
    n: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
    n_groups: int | None = None,
    chunk: int = 2000,
) -> tuple[float, float, float]:
    """Cluster (document-level) paired bootstrap of mean(run - base) over queries.

    Resamples groups (documents) with replacement and carries every query of a drawn group; the statistic of
    one resample is the summed per-query delta over the carried queries divided by their count. Documents
    with no queries are drawn like any other (they only change the denominator). Returns (mean, lo, hi),
    percentile CI at level 1 - alpha.
    """
    delta = np.asarray(run, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    groups = np.asarray(groups)
    if delta.shape != groups.shape:
        raise ValueError("run, base and groups must have the same length")
    g = int(n_groups if n_groups is not None else groups.max() + 1)
    sums = np.bincount(groups, weights=delta, minlength=g)
    counts = np.bincount(groups, minlength=g).astype(np.float64)
    rng = np.random.default_rng(seed)
    stats = np.empty(n)
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        idx = rng.integers(0, g, size=(m, g))
        c = counts[idx].sum(1)
        stats[start : start + m] = np.where(c > 0, sums[idx].sum(1) / np.maximum(c, 1.0), np.nan)
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(delta.mean()), float(lo), float(hi)


def ref_cache_key(manifest_hash: str, processor_settings: dict, modality: str) -> str:
    blob = json.dumps({"manifest": manifest_hash, "proc": processor_settings, "modality": modality}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def ref_cache_path(root: Path, key: str) -> Path:
    return Path(root) / "_cache" / "ref_embeddings" / f"{key}.npz"


def save_ref(path: Path, ids: list[str], emb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), emb=np.asarray(emb, dtype=np.float32))


def load_ref(path: Path) -> tuple[list[str], np.ndarray] | None:
    if not path.exists():
        return None
    z = np.load(path)
    return [str(i) for i in z["ids"]], z["emb"]

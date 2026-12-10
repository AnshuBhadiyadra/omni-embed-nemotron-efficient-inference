"""Document-level paired bootstrap of NDCG@10 between a base run and one or more variant runs, offline.

Reads `<run>/embeddings.npz` (ids, emb), `<run>/metrics.json` (`tokens.per_video`) and the base run's
`query_embeddings.npz` (emb). Queries are text only and identical across arms (Sage and FP8 skip inputs under
1024 tokens), so the base run's query embeddings score every arm; when a variant also saved them, the script
checks max |delta| < --query-tol (default 1e-3; exit 1 otherwise, the value goes into the output). The relevant document of each query comes from the manifest (row order = embeddings
order). Documents (not queries) are resampled with replacement, each carrying all of its queries.

  uv run python scripts/paired_bootstrap.py --base results/<base run> --run results/<run> [--run ...] \
      --manifest data_manifests/full.jsonl [--n 50000 --seed 0 --alpha 0.05] [--equal-tokens] --out out.json

`--equal-tokens` asserts that every video has the same video-token count in base and run (the quality-at-equal-
budget comparison); otherwise it prints how many videos differ, the first 20, and exits 1.

`--own-queries`: score each run's documents with that run's own `query_embeddings.npz` (the base with the base's),
for arms whose query path differs (the baseline pipeline vs the fast one); the --query-tol check is skipped and the
output says `"queries": "own"`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.harness.quality import cosine_stats, ndcg10_from_ranks, paired_ci, query_ranks
from benchmark.workloads import build_workload


def _load_embeddings(run: Path) -> tuple[list[str], np.ndarray]:
    z = np.load(run / "embeddings.npz")
    return [str(i) for i in z["ids"]], z["emb"].astype(np.float32)


def _video_tokens(run: Path) -> dict[str, int]:
    per_video = json.loads((run / "metrics.json").read_text())["tokens"]["per_video"]
    return {r["video_id"]: int(r["video"]) for r in per_video}


def _harness_ndcg(run: Path) -> float | None:
    """NDCG@10 the harness stored in `<run>/metrics.json` (quality.retrieval), or None when absent."""
    retrieval = json.loads((run / "metrics.json").read_text()).get("quality", {}).get("retrieval")
    return None if not retrieval else float(retrieval["ndcg@10"])


def _ndcg_mismatch(run: Path, recomputed: float, tol: float = 1e-4) -> str | None:
    harness = _harness_ndcg(run)
    if harness is not None and abs(recomputed - harness) > tol:
        return (
            f"{run}: recomputed NDCG@10 {recomputed:.6f} differs from the harness value {harness:.6f} "
            f"in metrics.json (tol {tol})"
        )
    return None


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--run", required=True, action="append", type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--equal-tokens", action="store_true")
    p.add_argument(
        "--query-tol", type=float, default=1e-3, help="max |delta| run vs base query embeddings"
    )
    p.add_argument(
        "--own-queries",
        action="store_true",
        help="score each run with its own query_embeddings.npz (base with the base's); skips --query-tol",
    )
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = _parse(argv)
    wl = build_workload({"manifest": str(a.manifest.resolve()), "modality": "video"})
    manifest_ids = [r["video_id"] for r in wl.rows]
    _, rel = wl.queries()
    rel_arr = np.asarray(rel)

    base_ids, base_emb = _load_embeddings(a.base)
    assert base_ids == manifest_ids, "base embedding ids differ from manifest order"
    qpath = a.base / "query_embeddings.npz"
    if not qpath.exists():
        sys.exit(f"{qpath} missing: rerun the base with the harness that saves query embeddings")
    q = np.load(qpath)["emb"]
    assert len(q) == len(rel), f"{len(q)} query embeddings vs {len(rel)} manifest queries"
    base_tok = _video_tokens(a.base)
    missing = next((v for v in base_ids if v not in base_tok), None)
    if missing is not None:
        print(f"video {missing} missing from tokens.per_video of {a.base}", file=sys.stderr)
        return 1
    base_ranks = query_ranks(q, base_emb, rel)
    base_ndcg = ndcg10_from_ranks(base_ranks)
    if err := _ndcg_mismatch(a.base, float(base_ndcg.mean())):
        print(err, file=sys.stderr)
        return 1

    results = []
    for run in a.run:
        ids, emb = _load_embeddings(run)
        assert ids == base_ids, f"{run}: embedding ids differ from base"
        run_q = run / "query_embeddings.npz"
        own_ndcg = None  # the run's own queries scored against its own docs, as the harness did
        diff = None
        rq = None
        if a.own_queries and not run_q.exists():
            print(f"--own-queries: {run_q} missing", file=sys.stderr)
            return 1
        if run_q.exists():
            rq = np.load(run_q)["emb"]
            if rq.shape != q.shape:
                print(
                    f"{run}: query embeddings shape {rq.shape} != base {q.shape}", file=sys.stderr
                )
                return 1
            diff = float(np.abs(rq.astype(np.float64) - q.astype(np.float64)).max())
            if not a.own_queries and not diff < a.query_tol:
                print(
                    f"{run}: query embeddings differ from base (max |d| = {diff:.2e} >= --query-tol "
                    f"{a.query_tol:g}); --own-queries scores each arm with its own queries",
                    file=sys.stderr,
                )
                return 1
            own_ndcg = float(ndcg10_from_ranks(query_ranks(rq, emb, rel)).mean())
            if err := _ndcg_mismatch(run, own_ndcg):
                print(err, file=sys.stderr)
                return 1
        tok = _video_tokens(run)
        missing = next((v for v in base_ids if v not in tok), None)
        if missing is not None:
            print(f"video {missing} missing from tokens.per_video of {run}", file=sys.stderr)
            return 1
        if a.equal_tokens:
            bad = [vid for vid in base_ids if tok[vid] != base_tok[vid]]
            if bad:
                print(
                    f"--equal-tokens: {len(bad)} videos differ in video tokens between {run} and base"
                    f"{' (first 20)' if len(bad) > 20 else ''}:",
                    file=sys.stderr,
                )
                for vid in bad[:20]:
                    print(f"  {vid} run={tok[vid]} base={base_tok[vid]}", file=sys.stderr)
                return 1
        ranks = query_ranks(rq if a.own_queries else q, emb, rel)
        run_ndcg = ndcg10_from_ranks(ranks)
        mean, lo, hi = paired_ci(
            run_ndcg, base_ndcg, rel_arr, n=a.n, seed=a.seed, alpha=a.alpha, n_groups=len(base_ids)
        )
        cos = cosine_stats(base_emb, emb)
        results.append(
            {
                "run": str(run),
                "queries": "own" if a.own_queries else "base",
                "query_max_abs_diff": diff,
                "delta_ndcg10": mean,
                "ci": [lo, hi],
                "ndcg10_base": float(base_ndcg.mean()),
                "ndcg10_base_harness": _harness_ndcg(a.base),
                "ndcg10_run": float(run_ndcg.mean()),
                "ndcg10_run_own_queries": own_ndcg,
                "ndcg10_run_harness": _harness_ndcg(run),
                "delta_recall1": float((ranks <= 1).mean() - (base_ranks <= 1).mean()),
                "video_tokens_run": sum(tok.values()),
                "video_tokens_base": sum(base_tok.values()),
                "video_token_ratio": sum(tok.values()) / sum(base_tok.values()),
                "doc_cosine": {k: cos[k] for k in ("mean", "p01", "min")},
                "n_resamples": a.n,
                "alpha": a.alpha,
                "seed": a.seed,
            }
        )
    out = {
        "base": str(a.base),
        "manifest": str(a.manifest),
        "n_queries": len(rel),
        "n_docs": len(base_ids),
        "equal_tokens": bool(a.equal_tokens),
        "queries": "own" if a.own_queries else "base",
        "query_tol": a.query_tol,
        "runs": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

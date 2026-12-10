"""CLI: uv run python -m benchmark.run --config configs/bench/<name>.yaml [--profile] [--plumbing-only]"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import yaml

from benchmark.harness.env import ROOT, capture_env
from benchmark.harness.results import SCHEMA_VERSION, RunWriter, make_run_id
from benchmark.suites import get_suite


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="benchmark.run")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--profile", action="store_true", help="few iterations + cudaProfilerStart/Stop (for nsys/ncu)")
    p.add_argument("--plumbing-only", action="store_true", help="mark results as plumbing check, not a baseline")
    p.add_argument("--set", action="append", default=[], metavar="a.b=value", help="override a config field (YAML-parsed value)")
    return p.parse_args(argv)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for o in overrides:
        key, _, val = o.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def save_embeddings(out_dir: Path, ids, emb, query_emb=None) -> None:
    """embeddings.npz (ids, emb) and, when query_emb is given, query_embeddings.npz (emb [n_queries, D] float32)."""
    import numpy as np

    np.savez_compressed(Path(out_dir) / "embeddings.npz", ids=np.array(ids), emb=emb)
    if query_emb is not None:
        np.savez_compressed(Path(out_dir) / "query_embeddings.npz", emb=np.asarray(query_emb, dtype=np.float32))


def main(argv=None) -> int:
    args = _parse(argv)
    cfg = apply_overrides(yaml.safe_load(args.config.read_text()), args.set)
    rank = int(os.environ.get("RANK", "0"))

    from omni_embed_fastpath.pipelines.base import get_pipeline

    get_pipeline(cfg["pipeline"])  # fail fast on unknown names
    env = capture_env()
    short = (env["git"]["sha"] or "")[:7] or None
    run_id = make_run_id(cfg["pipeline"], cfg["suite"], short)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    writer = RunWriter(args.results_root, run_id) if rank == 0 else None
    if writer:
        writer.write_config(cfg)
    log = logging.getLogger("benchmark.run")
    log.info("run_id=%s config=%s", run_id, args.config)
    if env.get("nvidia_smi_compute_apps"):
        log.warning("other GPU processes present; timings may be invalid:\n%s", env["nvidia_smi_compute_apps"])

    suite_fn = get_suite(cfg["suite"])
    ctx = {"results_root": args.results_root, "profile": args.profile, "plumbing_only": args.plumbing_only}
    res = suite_fn(cfg, ctx)
    env["manifest_hash"] = res.pop("_manifest_hash", None)
    stage_rows = res.pop("_stage_rows", [])
    emb_ids, emb = res.pop("_embeddings", (None, None))
    query_emb = res.pop("_query_embeddings", None)
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "pipeline": cfg["pipeline"],
        "suite": cfg["suite"],
        "flags": {
            "plumbing_only": bool(args.plumbing_only),
            "profile_mode": bool(args.profile),
            "gpu_shared_with_other_processes": bool(env.get("nvidia_smi_compute_apps")),
        },
        **res,
    }
    if writer:
        writer.write_env(env)
        writer.write_metrics(metrics)
        writer.write_stages(stage_rows)
        if emb is not None:  # per-video embeddings (small); enables per-video cosine analysis offline
            save_embeddings(writer.dir, emb_ids, emb, query_emb)
        log.info("wrote %s", writer.dir)
        writer.close()
        print(writer.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Suite: encode a manifest-derived workload with any registered Pipeline; measure time, tokens, memory,
energy, per-stage times, and the correctness gate. Despite the name, it is pipeline-agnostic: the same
suite runs optimized variants (multi-GPU variants own their internal placement).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from benchmark.harness.energy import EnergyMeter
from benchmark.harness.quality import (
    cosine_stats,
    load_ref,
    ref_cache_key,
    ref_cache_path,
    retrieval_metrics,
    save_ref,
)
from benchmark.harness.timing import cuda_sync, summarize, timed_repeats
from benchmark.suites import suite
from benchmark.workloads import build_workload
from omni_embed_fastpath.instrument import StageRecorder
from omni_embed_fastpath.pipelines.base import get_pipeline

log = logging.getLogger("benchmark.suite")


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _encode_all(pipe, workload) -> tuple[np.ndarray, list[dict]]:
    embs, toks = [], []
    for batch in workload.batches():
        out = pipe.encode_videos(batch, workload.modality)
        embs.append(_np(out.embeddings))
        toks.extend(out.token_counts)
    return np.concatenate(embs), toks


def _cuda_ids(pipe) -> list[int]:
    return pipe.device_ids


@suite("single_gpu_baseline")
def run_suite(cfg: dict, ctx: dict) -> dict:
    """ctx: {'results_root': Path, 'profile': bool, 'plumbing_only': bool}"""
    import torch

    results_root = Path(ctx["results_root"])
    wl = build_workload(cfg["workload"])
    recorder = StageRecorder(sync_timing=False)
    pipe_cls = get_pipeline(cfg["pipeline"])
    pipe_cfg = dict(cfg.get("pipeline_args") or {})
    pipe_cfg["gpus"] = cfg.get("gpus", {"ids": [0]})
    pipe_cfg["video"] = cfg.get("video", {})
    pipe_cfg["audio"] = cfg.get("audio", {})
    pipe = pipe_cls(pipe_cfg, recorder)
    dev_ids = _cuda_ids(pipe)
    n_videos = len(wl.rows)
    warmup = int(cfg.get("warmup", 1))
    repeats = int(cfg.get("repeats", 3))
    stage_repeats = int(cfg.get("stage_repeats", 1))
    if ctx.get("profile"):
        repeats = min(repeats, int(cfg.get("profile", {}).get("iterations", 2)))
        warmup = min(warmup, 1)
        stage_repeats = 0

    # ---- cold start ----
    cuda_sync(dev_ids)
    t0 = time.perf_counter()
    pipe.load()
    cuda_sync(dev_ids)
    load_s = time.perf_counter() - t0
    log.info("model load: %.2fs", load_s)

    energy = EnergyMeter(dev_ids)
    clocks_start = energy.clocks_and_power()

    # ---- e2e pass (warm-up excluded; first warm-up call = cold first batch) ----
    if torch.cuda.is_available():
        for i in dev_ids:
            torch.cuda.reset_peak_memory_stats(i)
    recorder.sync_timing = False
    state: dict = {}
    profiling = bool(ctx.get("profile")) and torch.cuda.is_available()

    def one_pass():
        state["embs"], state["toks"] = _encode_all(pipe, wl)


    # Warm-up + timed repeats; energy and profiler bracket only the timed repeats.
    first_call_s = None
    for i in range(warmup):
        cuda_sync(dev_ids)
        t = time.perf_counter()
        one_pass()
        cuda_sync(dev_ids)
        if i == 0:
            first_call_s = time.perf_counter() - t
    if profiling:
        torch.cuda.cudart().cudaProfilerStart()
    energy.start()
    run = timed_repeats(one_pass, warmup=0, repeats=repeats, device_ids=dev_ids)
    cuda_sync(dev_ids)
    energy_res = energy.stop()
    if profiling:
        torch.cuda.cudart().cudaProfilerStop()
    clocks_end = energy.clocks_and_power()
    peak = {str(i): int(torch.cuda.max_memory_allocated(i)) for i in dev_ids} if torch.cuda.is_available() else {}
    times = run.times_s
    stat = summarize(times)
    toks = state["toks"]
    tok_total: dict[str, int] = {}
    for d in toks:
        for k, v in d.items():
            tok_total[k] = tok_total.get(k, 0) + int(v)
    tok_all = sum(tok_total.values())
    throughput = {
        "videos_per_sec": n_videos / stat["median"],
        "tokens_per_sec": tok_all / stat["median"],
        "tokens_per_sec_by_modality": {k: v / stat["median"] for k, v in tok_total.items()},
    }

    # ---- stage pass ----
    stage_rows: list[tuple[int, str, float]] = []
    recorder.sync_timing = True
    for it in range(stage_repeats):
        recorder.reset()
        one_pass()
        stage_rows.extend((it, name, dt) for name, dt in recorder.records)
    recorder.sync_timing = False

    # ---- correctness gate ----
    quality: dict = {"enabled": bool(cfg.get("quality", {}).get("enabled", True))}
    qemb = None
    if quality["enabled"] and not ctx.get("profile"):
        embs = state["embs"]
        proc = {"video": cfg.get("video", {}), "audio": cfg.get("audio", {}), "args": pipe_cfg.get("processor", {})}
        key = ref_cache_key(wl.manifest_hash, proc, wl.modality.value)
        rpath = ref_cache_path(results_root, key)
        quality["ref_cache_key"] = key
        ids = [r["video_id"] for r in wl.rows]
        if pipe.name == "baseline" and ctx.get("plumbing_only"):
            quality["reference"] = "not written (plumbing-only run)"
        elif pipe.name == "baseline":
            save_ref(rpath, ids, embs)
            quality["reference"] = "written"
        else:
            ref = load_ref(rpath)
            if ref is None:
                quality["reference"] = "MISSING (run the baseline on the same manifest/processor settings first)"
            else:
                rids, remb = ref
                if rids != ids:
                    quality["reference"] = "MISMATCH (video ids/order differ from reference)"
                else:
                    quality["reference"] = "ok"
                    quality["cosine_vs_ref"] = cosine_stats(remb, embs)
        qs, rel = wl.queries()
        ks = tuple(cfg.get("quality", {}).get("ks", (1, 5, 10)))
        if qs:
            # one query per forward: padded batches are embedded causally under sdpa
            qemb = np.concatenate([_np(pipe.encode_texts(qs[i : i + 1]).embeddings) for i in range(len(qs))])
            quality["retrieval"] = retrieval_metrics(qemb, embs, rel, ks)
        else:
            quality["retrieval"] = None
    pipeline_stats = pipe.run_stats()
    pipe.shutdown()
    energy.close()

    nj = energy_res["total_j"]
    return {
        "timing": {
            "cold_start": {"model_load_s": load_s, "first_batch_pass_s": first_call_s},
            "e2e_s": stat,
            "per_iteration_s": times,
            "warmup": warmup,
            "repeats": repeats,
            "stage_repeats": stage_repeats,
        },
        "throughput": throughput,
        "memory": {"peak_allocated_bytes": peak},
        "energy": {
            **energy_res,
            "joules_per_video": (nj / (n_videos * repeats)) if nj is not None else None,
            "clocks_start": clocks_start,
            "clocks_end": clocks_end,
        },
        "quality": quality,
        "tokens": {"total_by_modality": tok_total, "per_video": [{"video_id": r["video_id"], **t} for r, t in zip(wl.rows, toks)]},
        "workload": {"n_videos": n_videos, "modality": wl.modality.value, "batch_size": wl.batch_size, "manifest_hash": wl.manifest_hash},
        **({"pipeline_stats": pipeline_stats} if pipeline_stats else {}),
        "_stage_rows": stage_rows,
        "_embeddings": ([r["video_id"] for r in wl.rows], state["embs"]),
        "_query_embeddings": qemb,
        "_manifest_hash": wl.manifest_hash,
    }

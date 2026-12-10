"""Motion-vector export feasibility, and the per-unit MV score cache for the pruning probe. DIAGNOSTIC.

PyAV decodes with `flags2=+export_mvs` and reads each frame's MOTION_VECTORS side data (FFmpeg AVMotionVector;
reference: FFmpeg doc/examples/extract_mvs.c). A block covers source pixels [dst - size/2, dst + size/2); it is
mapped onto the ViT unit grid (28 x 28 px units of the second-resize target (h2, w2), i.e. one LLM video token
per unit and temporal patch). A unit's per-frame value is the max motion magnitude (source px) of the blocks
covering it, NaN if no block does (intra-coded or no MV exported).

Score of temporal patch t (2 sampled frames): accumulated motion over all decoded frames after the last sampled
frame of patch t-1 up to the last sampled frame of patch t: per-unit max; a unit NaN in any of those frames
becomes inf (intra somewhere: treated as changed); t = 0 -> inf. A patch whose interval holds a keyframe has no
usable MVs: its score is NaN and its index goes to `keyframe_patches` (the pruning signal fills it from pixels).

Known blind spot: zero MV with a large residual reads as static (export_mvs exposes no residual / skip flag,
UNVERIFIED against the FFmpeg source).

Per video it reports decode seconds with and without export (same thread settings), MV coverage of inter-frame
macroblocks, static fraction between consecutive patches at 0 / 0.5 / 1 / 2 px, share of `inf` units, share of
keyframe patches, and the count of MVs with future references (`source > 0`, B-frames).

Usage: python scripts/mv_probe.py --manifest data_manifests/dev.jsonl --dataset-dir dataset/dev --limit 5 \
         --out results/_diag/<job>-mv_probe.json [--write-cache results/_cache/mv --jobs 16 --no-plain-decode]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

UNIT = 28  # source of one LLM video token per temporal patch: 2x2 merged 14 px patches
MB = 16
THRESHOLDS = (0.0, 0.5, 1.0, 2.0)
# PyAV MotionVectors.to_ndarray() dtype (mirrors FFmpeg AVMotionVector)
MV_DTYPE = np.dtype(
    [
        ("source", "int32"),
        ("w", "uint8"),
        ("h", "uint8"),
        ("src_x", "int16"),
        ("src_y", "int16"),
        ("dst_x", "int16"),
        ("dst_y", "int16"),
        ("flags", "uint64"),
        ("motion_x", "int32"),
        ("motion_y", "int32"),
        ("motion_scale", "uint16"),
    ],
    align=True,
)


def _cells(mvs: np.ndarray, sy: float, sx: float, cell: int, gh: int, gw: int, h0: int, w0: int):
    """(block index, flat cell index) pairs for every grid cell each block overlaps."""
    w = mvs["w"].astype(np.float64)
    h = mvs["h"].astype(np.float64)
    x0 = np.clip(mvs["dst_x"] - w / 2, 0, w0) * sx
    x1 = np.clip(mvs["dst_x"] + w / 2, 0, w0) * sx
    y0 = np.clip(mvs["dst_y"] - h / 2, 0, h0) * sy
    y1 = np.clip(mvs["dst_y"] + h / 2, 0, h0) * sy
    c0 = np.clip(np.floor(x0 / cell).astype(np.int64), 0, gw)
    c1 = np.clip(np.ceil(x1 / cell).astype(np.int64), 0, gw)
    r0 = np.clip(np.floor(y0 / cell).astype(np.int64), 0, gh)
    r1 = np.clip(np.ceil(y1 / cell).astype(np.int64), 0, gh)
    nc, nr = np.maximum(c1 - c0, 0), np.maximum(r1 - r0, 0)
    cnt = nc * nr
    blk = np.repeat(np.arange(len(mvs)), cnt)
    if blk.size == 0:
        return blk, blk
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    local = np.arange(blk.size) - start
    ncb = nc[blk]
    rr = r0[blk] + local // ncb
    cc = c0[blk] + local % ncb
    return blk, rr * gw + cc


def block_to_units(mvs: np.ndarray, h0: int, w0: int, h2: int, w2: int) -> tuple[np.ndarray, int]:
    gh, gw = h2 // UNIT, w2 // UNIT
    grid = np.full(gh * gw, -np.inf)
    covered = np.zeros(gh * gw, dtype=bool)
    if len(mvs):
        mag = np.hypot(mvs["motion_x"], mvs["motion_y"]) / np.maximum(mvs["motion_scale"], 1)
        blk, cell = _cells(mvs, h2 / h0, w2 / w0, UNIT, gh, gw, h0, w0)
        np.maximum.at(grid, cell, mag[blk])
        covered[cell] = True
    grid[~covered] = np.nan
    return grid.reshape(gh, gw), int((mvs["source"] > 0).sum()) if len(mvs) else 0


def mb_coverage(mvs: np.ndarray, h0: int, w0: int) -> float:
    """Share of the frame's 16x16 macroblocks overlapped by at least one exported MV block."""
    gh, gw = -(-h0 // MB), -(-w0 // MB)
    if not len(mvs):
        return 0.0
    _, cell = _cells(mvs, 1.0, 1.0, MB, gh, gw, h0, w0)
    return float(np.unique(cell).size) / (gh * gw)


def static_fraction(grid: np.ndarray, thr: float) -> float:
    g = np.asarray(grid, dtype=np.float64)
    return float(np.mean(np.where(np.isnan(g), False, g <= thr)))


def accumulate(grids: list[np.ndarray]) -> np.ndarray:
    out = np.stack(grids).max(axis=0)  # NaN propagates per unit
    out[np.isnan(out)] = np.inf
    return out


def patch_scores(
    grids: dict[int, np.ndarray],
    key_frames,
    sampled: list[int],
    temporal_patch_size: int = 2,
    grid_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    if grid_hw is None:
        grid_hw = next(iter(grids.values())).shape
    keys = set(key_frames)
    nan_grid = np.full(grid_hw, np.nan)
    n_t = math.ceil(len(sampled) / temporal_patch_size)
    scores = np.empty((n_t, *grid_hw), dtype=np.float32)
    kp: list[int] = []
    prev_last = None
    for t in range(n_t):
        last = sampled[min((t + 1) * temporal_patch_size, len(sampled)) - 1]
        if t == 0:
            scores[0] = np.inf
        else:
            frames = range(prev_last + 1, last + 1)
            if any(f in keys for f in frames):
                scores[t] = np.nan
                kp.append(t)
            elif len(frames) == 0:  # same frame sampled again: nothing moved
                scores[t] = 0.0
            else:
                scores[t] = accumulate([grids.get(f, nan_grid) for f in frames])
        prev_last = last
    return scores, kp


# ---- per-video probe (decode-heavy; runs in worker processes)
def _mv_side_data(frame):
    """MOTION_VECTORS side data as a structured array, or None. PyAV's SideDataContainer iterates like a
    mapping (it yields side-data type keys, not the side-data objects)."""
    sdc = frame.side_data
    for key in list(sdc or ()):
        if "MOTION_VECTORS" in str(key):
            return sdc[key].to_ndarray()
    return None


def _decode_time(path: str, threads: int, export: bool) -> tuple[float, int]:
    import av

    t0 = time.perf_counter()
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        s.codec_context.thread_count = threads
        if export:
            s.codec_context.options = {"flags2": "+export_mvs"}
        n = sum(1 for _ in c.decode(s))
    return time.perf_counter() - t0, n


def probe_video(job: dict) -> dict:
    import av

    from omni_embed_fastpath.fastpath.gpu_pre import first_resize_hw, sample_indices, second_resize_hw

    vid, path = job["id"], job["path"]
    out: dict = {"id": vid}
    try:
        sampled = sample_indices(path, 2.0)
        proc_s = 0.0
        grids: dict[int, np.ndarray] = {}
        keys: list[int] = []
        cov: list[float] = []
        n_future = n_mv_frames = n_frames = 0
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            s.codec_context.thread_count = job["threads"]
            s.codec_context.options = {"flags2": "+export_mvs"}
            h0, w0 = s.codec_context.height, s.codec_context.width
            h1, w1 = first_resize_hw(len(sampled), h0, w0)
            h2, w2 = second_resize_hw(h1, w1, job["vopts"])
            for i, f in enumerate(c.decode(s)):
                n_frames += 1
                if f.key_frame:
                    keys.append(i)
                    continue
                mvs = _mv_side_data(f)
                if mvs is None:
                    continue  # no side data: intra frame -> NaN grid (inf after accumulation)
                n_mv_frames += 1
                tp = time.perf_counter()
                grids[i], nf = block_to_units(mvs, h0, w0, h2, w2)
                n_future += nf
                cov.append(mb_coverage(mvs, h0, w0))
                proc_s += time.perf_counter() - tp
        scores, kp = patch_scores(grids, keys, sampled, grid_hw=(h2 // UNIT, w2 // UNIT))
        usable = [t for t in range(1, scores.shape[0]) if t not in set(kp)]
        out.update(
            frames=n_frames,
            frames_with_mvs=n_mv_frames,
            keyframes=len(keys),
            grid=[int(scores.shape[0]), int(scores.shape[1]), int(scores.shape[2])],
            source_hw=[h0, w0],
            grid_math_s=proc_s,
            mv_coverage_mean=statistics.fmean(cov) if cov else None,
            mv_coverage_min=min(cov) if cov else None,
            future_ref_mvs=n_future,
            keyframe_patches=len(kp),
            patches=int(scores.shape[0]),
            inf_unit_share=float(np.isinf(scores[usable]).mean()) if usable else None,
            static_fraction={
                str(thr): statistics.fmean(static_fraction(scores[t], thr) for t in usable)
                if usable
                else None
                for thr in THRESHOLDS
            },
        )
        if job["plain"]:
            # Export cost = dedicated decodes with no grid math, order-balanced (plain, export, export, plain),
            # best of two each. Not the loop above: with frame threads, decoding overlaps the grid math there.
            th = job["threads"]
            p1, e1, e2, p2 = (
                _decode_time(path, th, export=x)[0] for x in (False, True, True, False)
            )
            plain_s, export_s = min(p1, p2), min(e1, e2)
            out["plain_decode_s"] = plain_s
            out["export_decode_s"] = export_s
            out["export_overhead"] = export_s / plain_s - 1.0 if plain_s > 0 else None
        if job["cache"]:
            d = Path(job["cache"])
            d.mkdir(parents=True, exist_ok=True)
            np.savez(
                d / f"{vid}.npz", scores=scores, keyframe_patches=np.asarray(kp, dtype=np.int64)
            )
    except Exception as e:  # noqa: BLE001 - reported per video; the summary counts errors
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize(videos: list[dict]) -> dict:
    ok = [v for v in videos if "error" not in v]
    patches = sum(v["patches"] for v in ok)
    return {
        "n_videos": len(videos),
        "n_errors": len(videos) - len(ok),
        "mv_coverage_median": _med(v["mv_coverage_mean"] for v in ok),
        "mv_coverage_min": min(
            (v["mv_coverage_min"] for v in ok if v["mv_coverage_min"] is not None), default=None
        ),
        "inf_unit_share_median": _med(v["inf_unit_share"] for v in ok),
        "export_overhead_median": _med(v.get("export_overhead") for v in ok),
        "keyframe_patch_share_pooled": sum(v["keyframe_patches"] for v in ok) / patches
        if patches
        else None,
        "videos_with_future_refs": sum(1 for v in ok if v["future_ref_mvs"] > 0),
        "static_fraction_median": {
            str(t): _med(v["static_fraction"][str(t)] for v in ok) for t in THRESHOLDS
        },
        "blind_spot": "zero MV with large residual reads as static (no residual/skip flag in export_mvs)",
    }


def main(argv=None) -> int:
    from benchmark.workloads import build_workload

    ap = argparse.ArgumentParser(
        description="motion-vector export probe and per-unit MV cache (DIAGNOSTIC)"
    )
    ap.add_argument("--manifest", default="data_manifests/dev.jsonl")
    ap.add_argument("--dataset-dir", default="dataset/dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument(
        "--threads", type=int, default=4, help="decode threads per video (both timed decodes)"
    )
    ap.add_argument("--min-pixels", type=int, default=6272)
    ap.add_argument("--max-pixels", type=int, default=50176)
    ap.add_argument("--write-cache", type=Path)
    ap.add_argument(
        "--no-plain-decode", action="store_true", help="skip the timing decode without export"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    wl = build_workload(
        {
            "manifest": a.manifest,
            "dataset_dir": a.dataset_dir,
            "modality": "video",
            "limit": a.limit,
        }
    )
    vopts = {"min_pixels": a.min_pixels, "max_pixels": a.max_pixels}
    jobs = [
        {
            "id": it.video_id,
            "path": it.video_path,
            "threads": a.threads,
            "vopts": vopts,
            "plain": not a.no_plain_decode,
            "cache": str(a.write_cache) if a.write_cache else None,
        }
        for it in wl.items()
    ]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            videos = list(ex.map(probe_video, jobs))
    else:
        videos = [probe_video(j) for j in jobs]
    for v in videos:
        print(
            json.dumps(
                {
                    k: v.get(k)
                    for k in (
                        "id",
                        "error",
                        "mv_coverage_mean",
                        "inf_unit_share",
                        "export_overhead",
                        "keyframe_patches",
                        "patches",
                    )
                }
            )
        )
    out = {
        "label": "DIAGNOSTIC",
        "manifest": a.manifest,
        "vopts": vopts,
        "videos": videos,
        "summary": summarize(videos),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 1 if out["summary"]["n_errors"] == len(videos) else 0


if __name__ == "__main__":
    raise SystemExit(main())

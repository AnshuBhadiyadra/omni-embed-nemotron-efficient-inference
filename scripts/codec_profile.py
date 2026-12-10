"""Codec profile of a manifest: codec/profile, B-frames, GOP, I/P/B shares, keyframes per temporal patch. DIAGNOSTIC.

Per video (ffprobe, no decode): stream info and packet flags + pts. Keyframe positions are packet indices in pts
order (presentation order, which is what the frame sampler indexes). Frame `pict_type` needs a decode, so it runs
only on the first `--pict-sample` videos. The keyframe-patch share uses the fps-2 sample indices of the benchmark
(`gpu_pre.sample_indices`): patch t covers the frames after the last sampled frame of patch t-1 up to its own last
sampled frame (patch 0 starts at frame 0); a patch "contains a keyframe" if any keyframe lies in that interval.

Usage: python scripts/codec_profile.py --manifest data_manifests/full.jsonl --dataset-dir dataset/full \
         --out results/_diag/<job>-codec_full.json [--jobs 16 --pict-sample 30 --limit N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_INT = {"has_b_frames"}
_RATE = {"avg_frame_rate", "r_frame_rate"}


def parse_stream(line: str) -> dict:
    out: dict = {}
    for tok in line.strip().split("|"):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in _INT:
            out[k] = int(v) if v.lstrip("-").isdigit() else None
        elif k in _RATE:
            num, _, den = v.partition("/")
            out[k] = float(Fraction(int(num), int(den))) if den and int(den) else None
        else:
            out[k] = v
    return out


def flags_in_pts_order(lines: list[str]) -> list[str]:
    """`ffprobe -show_entries packet=pts,flags -of csv=p=0` lines -> flags sorted by pts (packets without pts dropped)."""
    rows = []
    for line in lines:
        pts, _, flags = line.strip().partition(",")
        if pts.lstrip("-").isdigit():
            rows.append((int(pts), flags.rstrip(",")))
    rows.sort(key=lambda r: r[0])
    return [f for _, f in rows]


def gop_stats(flags: list[str]) -> dict:
    flags = [f.strip().rstrip(",") for f in flags]
    keys = [i for i, f in enumerate(flags) if f.startswith("K")]
    n = len(flags)
    gops = [b - a for a, b in itertools.pairwise(keys)] + ([n - keys[-1]] if keys else [])
    return {
        "frames": n,
        "keyframes": len(keys),
        "gop_mean": statistics.fmean(gops) if gops else None,
        "gop_max": max(gops) if gops else None,
    }


def pict_counts(lines: list[str]) -> dict:
    c = Counter(s for s in (x.strip().rstrip(",") for x in lines) if s)
    return {"I": c.pop("I", 0), "P": c.pop("P", 0), "B": c.pop("B", 0), **c}


def patches_with_keyframe(
    key_frames, sampled: list[int], temporal_patch_size: int = 2
) -> list[bool]:
    keys = sorted(key_frames)
    out, prev_last = [], -1
    for s in range(0, len(sampled), temporal_patch_size):
        last = sampled[min(s + temporal_patch_size, len(sampled)) - 1]
        out.append(any(prev_last < k <= last for k in keys))
        prev_last = last
    return out


def keyframe_patch_share(
    key_frames, sampled: list[int], temporal_patch_size: int = 2
) -> float | None:
    flags = patches_with_keyframe(key_frames, sampled, temporal_patch_size)
    return sum(flags) / len(flags) if flags else None


def _ffprobe(args: list[str]) -> list[str]:
    r = subprocess.run(
        ["ffprobe", "-v", "error", *args], capture_output=True, text=True, check=True
    )
    return r.stdout.splitlines()


def profile_video(video_id: str, path: str, pict: bool) -> dict:
    from omni_embed_fastpath.fastpath.gpu_pre import sample_indices

    try:
        line = _ffprobe(
            [
                "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,profile,pix_fmt,has_b_frames,avg_frame_rate,color_space,color_range",
                "-of", "compact", path,
            ]
        )  # fmt: skip
        d = {"id": video_id, **parse_stream(line[0] if line else "")}
        flags = flags_in_pts_order(
            _ffprobe(
                [
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts,flags",
                    "-of",
                    "csv=p=0",
                    path,
                ]
            )
        )
        d.update(gop_stats(flags))
        keys = [i for i, f in enumerate(flags) if f.startswith("K")]
        sampled = sample_indices(path, 2.0)
        kp = patches_with_keyframe(keys, sampled)
        d["patches"] = len(kp)
        d["patches_with_keyframe"] = sum(kp)
        if pict:
            d["pict"] = pict_counts(
                _ffprobe(
                    [
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "frame=pict_type",
                        "-of",
                        "csv=p=0",
                        path,
                    ]
                )
            )
    except Exception as e:  # noqa: BLE001 - one bad file is reported, not fatal
        d = {"id": video_id, "error": f"{type(e).__name__}: {e}"[:300]}
    return d


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))] if xs else None


def summarize(videos: list[dict]) -> dict:
    ok = [v for v in videos if "error" not in v]
    gm = [v["gop_mean"] for v in ok if v.get("gop_mean") is not None]
    pict = Counter()
    for v in ok:
        pict.update(v.get("pict", {}))
    tot_pict = sum(pict.values())
    patches = sum(v["patches"] for v in ok)
    return {
        "n_videos": len(videos),
        "n_errors": len(videos) - len(ok),
        "codec_profile": dict(Counter(f"{v.get('codec_name')}/{v.get('profile')}" for v in ok)),
        "share_has_b_frames": sum(1 for v in ok if (v.get("has_b_frames") or 0) > 0) / len(ok)
        if ok
        else None,
        "gop_mean_median": statistics.median(gm) if gm else None,
        "gop_mean_p90": _pct(gm, 0.9),
        "pict_sample_videos": sum(1 for v in ok if "pict" in v),
        "pict_shares": {k: n / tot_pict for k, n in pict.items()} if tot_pict else None,
        "keyframe_patch_share_pooled": sum(v["patches_with_keyframe"] for v in ok) / patches
        if patches
        else None,
        "keyframe_patch_share_video_median": statistics.median(
            v["patches_with_keyframe"] / v["patches"] for v in ok if v["patches"]
        )
        if ok
        else None,
    }


def main(argv=None) -> int:
    from benchmark.workloads import build_workload

    ap = argparse.ArgumentParser(description="codec profile of a manifest (DIAGNOSTIC)")
    ap.add_argument("--manifest", default="data_manifests/full.jsonl")
    ap.add_argument("--dataset-dir", default="dataset/full")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--pict-sample", type=int, default=30)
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
    items = wl.items()
    with ThreadPoolExecutor(a.jobs) as ex:
        videos = list(
            ex.map(
                lambda ia: profile_video(ia[1].video_id, ia[1].video_path, ia[0] < a.pict_sample),
                enumerate(items),
            )
        )
    out = {
        "label": "DIAGNOSTIC",
        "manifest": a.manifest,
        "videos": videos,
        "summary": summarize(videos),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

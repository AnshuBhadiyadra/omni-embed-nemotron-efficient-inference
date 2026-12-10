"""How often does NVDEC (torchcodec CUDA) return a different picture than the CPU decoder for the same frame index?

For every dev video: decode the benchmark's sampled frames (fps 2) with the CPU decoder (bit-exact with the ffmpeg CLI,
checked on 3 frames of one video) and with NVDEC, compare per frame. A frame is "shifted" when its mean abs pixel diff vs the
CPU frame at the same index is > 3 levels (the colour-conversion baseline is ~0.6); for shifted frames the best-matching CPU
frame among index offsets -3..+3 is recorded. Also records codec / has_b_frames / pix_fmt of each video via ffprobe.

  PYTHONPATH=$HOME/venvs/nvdec-overlay uv run python scripts/nvdec_shift_scan.py [--limit N]
Writes results/nvdec_shift_dev.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]


def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,profile,has_b_frames,pix_fmt,r_frame_rate,avg_frame_rate", "-of", "json", path],
        capture_output=True, text=True, check=False,
    ).stdout
    s = json.loads(out)["streams"][0]
    cfr = s["r_frame_rate"] == s["avg_frame_rate"]
    return {"codec": s["codec_name"], "profile": s.get("profile"), "b_frames": int(s.get("has_b_frames", 0)),
            "pix_fmt": s["pix_fmt"], "cfr": cfr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thresh", type=float, default=3.0)
    a = ap.parse_args()

    from nvdec_bench import sample_indices
    from torchcodec.decoders import VideoDecoder

    rows = [json.loads(line) for line in (ROOT / "data_manifests/dev.jsonl").read_text().splitlines() if line.strip()]
    rows = rows[: a.limit]
    VideoDecoder(str(ROOT / "dataset/dev" / rows[0]["file"]), device="cuda").get_frames_at(indices=[0])  # warm
    res = []
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        path = str(ROOT / "dataset/dev" / r["file"])
        idx = sample_indices(path)
        cdec = VideoDecoder(path, num_ffmpeg_threads=4)
        cpu = cdec.get_frames_at(indices=idx).data
        try:
            gpu = VideoDecoder(path, device="cuda").get_frames_at(indices=idx).data.cpu()
        except Exception as e:  # noqa: BLE001  record decode failures (unsupported stream etc.)
            res.append({"video_id": r["file"][:-4], "error": str(e)[:200], **probe(path)})
            continue
        d = (gpu.int() - cpu.int()).abs().float().mean(dim=(1, 2, 3))
        shifted = [i for i in range(len(idx)) if float(d[i]) > a.thresh]
        offs = {}
        for i in shifted:
            best, bo = float(d[i]), 0
            for o in (-3, -2, -1, 1, 2, 3):
                j = idx[i] + o
                if j < 0 or j >= cdec.metadata.num_frames:
                    continue
                v = float((gpu[i].int() - cdec.get_frames_at(indices=[j]).data[0].int()).abs().float().mean())
                if v < best - 0.5:
                    best, bo = v, o
            offs[bo] = offs.get(bo, 0) + 1
        res.append({
            "video_id": r["file"][:-4], "frames": len(idx), "shifted": len(shifted), "offsets": offs,
            "median_mad": round(float(d.median()), 3), **probe(path),
        })
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(rows)} {time.perf_counter() - t0:.0f}s", flush=True)
    (ROOT / "results" / "nvdec_shift_dev.json").write_text(json.dumps(res))

    ok = [r for r in res if "error" not in r]
    tf = sum(r["frames"] for r in ok)
    ts = sum(r["shifted"] for r in ok)
    print(f"videos={len(res)} decode errors={len(res) - len(ok)} frames={tf} shifted={ts} ({ts / max(tf, 1):.3%})")
    print(f"videos with >=1 shifted frame: {sum(1 for r in ok if r['shifted'])}/{len(ok)}")
    by_b: dict = {}
    for r in ok:
        key = (r["codec"], r["profile"], f"b={r['b_frames']}", "cfr" if r["cfr"] else "vfr")
        s = by_b.setdefault(key, [0, 0, 0])
        s[0] += 1
        s[1] += r["frames"]
        s[2] += r["shifted"]
    for key, (nv, nf, ns) in sorted(by_b.items(), key=lambda kv: -kv[1][0]):
        print(f"  {key}: {nv} videos, {nf} frames, shifted {ns} ({ns / max(nf, 1):.3%})")
    offsets: dict = {}
    for r in ok:
        for o, n in r["offsets"].items():
            offsets[o] = offsets.get(o, 0) + n
    print("best-matching CPU frame offset of shifted frames:", offsets)
    worst = sorted(ok, key=lambda r: -r["shifted"])[:6]
    for r in worst:
        print(f"  {r['video_id']}: shifted {r['shifted']}/{r['frames']} offsets {r['offsets']} b_frames={r['b_frames']} cfr={r['cfr']}")


if __name__ == "__main__":
    main()

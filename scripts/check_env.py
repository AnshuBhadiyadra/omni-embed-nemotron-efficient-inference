"""Verify the environment: python, torch, CUDA (13.0 on aarch64 / 12.6 on x86_64), GPUs, ffmpeg, model dir, dataset dir.

Exit code 0 if all required checks pass, 1 otherwise. Warnings do not fail.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "omni-embed-nemotron-3b"
DATASET_DIR = ROOT / "dataset"
MANIFEST = ROOT / "data_manifests" / "dev.jsonl"
EXPECTED_CUDA = {"aarch64": "13.0", "x86_64": "12.6"}

results: list[tuple[str, str, str]] = []  # (status, name, detail)


def rec(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status:4}] {name}: {detail}")


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()


def check_python() -> None:
    v = sys.version_info
    ok = (v.major, v.minor) == (3, 12)
    rec("OK" if ok else "FAIL", "python", f"{sys.version.split()[0]} (need 3.12)")


def check_torch() -> None:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "torch", f"import failed: {e}")
        return
    cu = torch.version.cuda
    want = EXPECTED_CUDA.get(platform.machine())
    if want is None:
        rec("FAIL", "torch.version.cuda", f"unsupported arch {platform.machine()}")
    else:
        rec(
            "OK" if cu == want else "FAIL",
            "torch.version.cuda",
            f"torch {torch.__version__}, cuda {cu} (need {want} on {platform.machine()})",
        )
    avail = torch.cuda.is_available()
    rec("OK" if avail else "FAIL", "cuda available", str(avail))
    if avail:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            rec("OK", f"gpu{i}", f"{p.name}, cc {p.major}.{p.minor}, {p.total_memory / 2**30:.1f} GiB")
    try:
        import transformers

        rec("OK", "transformers", transformers.__version__)
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "transformers", f"import failed: {e}")


def check_driver() -> None:
    if not shutil.which("nvidia-smi"):
        rec("FAIL", "nvidia-smi", "not found")
        return
    out = run(["nvidia-smi"])
    import re

    m = re.search(r"Driver Version:\s*([\d.]+)\s+CUDA Version:\s*([\d.]+)", out)
    if not m:
        rec("WARN", "driver", "could not parse nvidia-smi output")
        return
    drv, cuda = m.groups()
    want = EXPECTED_CUDA.get(platform.machine())
    if want is None:
        rec("FAIL", "driver CUDA support", f"unsupported arch {platform.machine()}")
    else:
        ok = tuple(int(x) for x in cuda.split(".")) >= tuple(int(x) for x in want.split("."))
        rec("OK" if ok else "FAIL", "driver CUDA support", f"driver {drv} supports CUDA {cuda} (need >= {want})")
    busy = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    if busy:
        rec("WARN", "gpu busy", "other compute processes running -> benchmarks invalid:\n    " + busy.replace("\n", "\n    "))


def check_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path:
            rec("OK", tool, run([tool, "-version"]).splitlines()[0])
        else:
            rec("FAIL", tool, "not found")


def check_model() -> None:
    if not MODEL_DIR.is_dir():
        rec("FAIL", "model dir", f"{MODEL_DIR} missing")
        return
    required = ["config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                "model.safetensors.index.json", "modeling_nv_omni_embed.py"]
    missing = [f for f in required if not (MODEL_DIR / f).exists()]
    idx = MODEL_DIR / "model.safetensors.index.json"
    if idx.exists():
        meta = json.loads(idx.read_text())
        shards = sorted(set(meta["weight_map"].values()))
        for s in shards:
            if not (MODEL_DIR / s).exists():
                missing.append(s)
        total = sum((MODEL_DIR / s).stat().st_size for s in shards if (MODEL_DIR / s).exists())
        expect = meta["metadata"]["total_size"]
        # shard files include small headers, so only flag a clear shortfall
        if not missing and total < expect:
            missing.append(f"shards too small ({total} < {expect} bytes)")
    stale = [p for p in MODEL_DIR.glob(".cache/huggingface/download/*.incomplete") if p.stat().st_size > 0]
    if stale and missing:
        missing.append(f"{len(stale)} non-empty .incomplete download file(s) (download still running?)")
    rec("FAIL" if missing else "OK", "model dir", "missing: " + ", ".join(missing) if missing else "complete")


def check_dataset() -> None:
    if not MANIFEST.exists():
        rec("WARN", "dev manifest", f"{MANIFEST.relative_to(ROOT)} not found")
        return
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    d = DATASET_DIR / "dev"
    present = bad = 0
    for r in rows:
        f = d / r.get("file", f"{r['video_id']}.mp4")
        if not f.exists():
            continue
        present += 1
        if r.get("sha256") and r.get("size_bytes") == f.stat().st_size:
            continue  # cheap check; full sha256 is done by download_dataset.py --verify
        if r.get("sha256"):
            bad += 1
    status = "OK" if present == len(rows) and bad == 0 else "WARN"
    rec(status, "dev dataset", f"{present}/{len(rows)} files present, {bad} size mismatches "
        "(full sha256: scripts/download_dataset.py --tier dev --verify-only)")
    if present < len(rows):
        print("       download: uv run python scripts/download_dataset.py --tier dev")


def check_hf_login() -> None:
    try:
        from huggingface_hub import get_token

        rec("OK" if get_token() else "WARN", "hf login", "token found" if get_token() else "no token (run `uv run hf auth login`)")
    except Exception as e:  # noqa: BLE001
        rec("WARN", "hf login", f"huggingface_hub unavailable: {e}")


def main() -> int:
    check_python()
    check_driver()
    check_torch()
    check_ffmpeg()
    check_model()
    check_dataset()
    check_hf_login()
    fails = [r for r in results if r[0] == "FAIL"]
    print(f"\n{len(results) - len(fails)} passed/warned, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

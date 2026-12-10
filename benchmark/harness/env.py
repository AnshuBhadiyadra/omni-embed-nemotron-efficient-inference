"""Capture the environment for env.json."""

from __future__ import annotations

import os
import platform
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=ROOT, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info() -> dict:
    sha = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {"sha": sha, "dirty": bool(status) if status is not None else None, "describe": _run(["git", "describe", "--tags", "--always"])}


def _version(mod: str) -> str | None:
    try:
        m = __import__(mod)
        return getattr(m, "__version__", None)
    except Exception:  # noqa: BLE001
        return None


def capture_env(manifest_hash: str | None = None) -> dict:
    info: dict = {
        "git": git_info(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "manifest_hash": manifest_hash,
        "versions": {m: _version(m) for m in ("torch", "transformers", "sentence_transformers", "numpy", "pynvml")},
    }
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["gpus"] = [
            {"index": i, "name": torch.cuda.get_device_name(i), "total_memory": torch.cuda.get_device_properties(i).total_memory,
             "capability": list(torch.cuda.get_device_capability(i))}
            for i in range(torch.cuda.device_count())
        ]
        info["gpu_count"] = len(info["gpus"])
    except Exception:  # noqa: BLE001
        info["gpus"] = []
        info["gpu_count"] = 0
    smi = _run(["nvidia-smi"])
    if smi:
        import re

        m = re.search(r"Driver Version:\s*([\d.]+)\s+CUDA Version:\s*([\d.]+)", smi)
        if m:
            info["driver_version"], info["driver_cuda"] = m.groups()
    info["nvidia_smi_topo"] = _run(["nvidia-smi", "topo", "-m"])
    info["nvidia_smi_compute_apps"] = _run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
    )
    return info

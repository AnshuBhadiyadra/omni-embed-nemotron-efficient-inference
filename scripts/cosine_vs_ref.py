"""Correctness-gate cosine of finished runs against a reference, offline, with the harness's `cosine_stats`.

For runs whose harness gate said `reference: MISSING` (node-a's dev reference cache was purged on 2026-11-26)
or to compare two runs directly. Reads `<run>/embeddings.npz` (ids, emb) and a reference npz (ids, emb: the
`results/_cache/ref_embeddings/<key>.npz` cache, or another run's embeddings.npz); ids must match in order.

Usage: python scripts/cosine_vs_ref.py --ref results/_cache/ref_embeddings/<key>.npz RUN_DIR [RUN_DIR ...] \
         [--out results/_diag/<job>-cosine.json]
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

from benchmark.harness.quality import cosine_stats


def load(path: Path) -> tuple[list[str], np.ndarray]:
    z = np.load(path)
    return [str(i) for i in z["ids"]], z["emb"].astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    rids, remb = load(a.ref if a.ref.suffix == ".npz" else a.ref / "embeddings.npz")
    out = {"ref": str(a.ref), "runs": {}}
    for run in a.runs:
        ids, emb = load(run / "embeddings.npz")
        if ids != rids:
            raise SystemExit(f"{run}: video ids/order differ from the reference")
        out["runs"][run.name] = cosine_stats(remb, emb)
        print(run.name, json.dumps(out["runs"][run.name]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

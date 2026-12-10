"""Per-layer retrieval ablation of the LLM stack: how early can we stop?

One pass over the corpus (and one forward per query) with forward hooks on every decoder layer of the Thinker text
model. Each hook mean-pools that layer's output over the (unpadded, batch 1) tokens, in two variants:
  raw   mean_t h_k                      (what a truncated model without the final norm would give)
  norm  mean_t final_norm(h_k)          (final RMSNorm applied; for the last layer this IS the shipped embedding)
Embeddings are L2-normalised; retrieval is scored per layer against the unpadded queries (same layer for both sides,
so truncating the stack at layer k is consistent). If layer k scores within noise of the last layer, layers k+1..N
can be dropped from inference (LLM time ~ proportional to layers; ~38 % of GPU time in the nsys profile).

  uv run python scripts/layer_ablation.py --config configs/bench/fast_gpupre_dev.yaml [--modality video|audio] [--limit N]
Writes results/_layer_ablation/<config-stem>-<modality>.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench/fast_gpupre_dev.yaml")
    ap.add_argument("--modality", default="video", choices=["video", "audio"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch

    from benchmark.harness.quality import retrieval_metrics
    from benchmark.workloads import build_workload
    from omni_embed_fastpath.instrument import StageRecorder
    from omni_embed_fastpath.pipelines.base import Modality, get_pipeline

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    cfg["workload"]["modality"] = a.modality
    if a.limit:
        cfg["workload"]["limit"] = a.limit
    wl = build_workload(cfg["workload"])
    pcfg = dict(cfg.get("pipeline_args") or {})
    pcfg.update(gpus=cfg.get("gpus", {"ids": [0]}), video=cfg.get("video", {}), audio=cfg.get("audio", {}))
    pipe = get_pipeline(cfg["pipeline"])(pcfg, StageRecorder(sync_timing=False))
    pipe.load()

    layers = pipe.model.model.layers
    norm = pipe.model.model.norm
    raw: list[list] = [[] for _ in layers]
    normed: list[list] = [[] for _ in layers]

    def make_hook(k: int):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hf = h.float()
            raw[k].append(hf.mean(dim=1).squeeze(0).cpu())
            normed[k].append(norm(h).float().mean(dim=1).squeeze(0).cpu())

        return hook

    handles = [layer.register_forward_hook(make_hook(k)) for k, layer in enumerate(layers)]
    mod = Modality(a.modality)

    t0 = time.perf_counter()
    for batch in wl.batches():
        pipe.encode_videos(batch, mod)
    n_docs = len(raw[0])
    docs_raw = [torch.stack(r).numpy() for r in raw]
    docs_norm = [torch.stack(r).numpy() for r in normed]
    for r in raw + normed:
        r.clear()
    t1 = time.perf_counter()
    qs, rel = wl.queries()
    for q in qs:  # one query per forward: no padding
        pipe.encode_texts([q])
    assert len(raw[0]) == len(qs), (len(raw[0]), len(qs))
    q_raw = [torch.stack(r).numpy() for r in raw]
    q_norm = [torch.stack(r).numpy() for r in normed]
    t2 = time.perf_counter()
    for h in handles:
        h.remove()

    def l2(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    ks = (1, 5, 10)
    rows = []
    for k in range(len(layers)):
        row = {"layer": k + 1}
        for name, d, q in (("raw", docs_raw[k], q_raw[k]), ("norm", docs_norm[k], q_norm[k])):
            m = retrieval_metrics(l2(q), l2(d), rel, ks)
            row[name] = {key: float(v) for key, v in m.items() if key.startswith(("ndcg", "recall"))}
        rows.append(row)
    out = ROOT / "results" / "_layer_ablation"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(a.config).stem}-{a.modality}.json"
    path.write_text(json.dumps({"docs": n_docs, "queries": len(qs), "layers": rows}, indent=1))

    print(f"docs={n_docs} queries={len(qs)}  docs {t1 - t0:.0f}s queries {t2 - t1:.0f}s")
    print("layer | raw ndcg@10  R@1 | norm ndcg@10  R@1")
    for r in rows:
        print(
            f"{r['layer']:5d} | {r['raw']['ndcg@10']:.4f}  {r['raw']['recall@1']:.3f} | "
            f"{r['norm']['ndcg@10']:.4f}  {r['norm']['recall@1']:.3f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

"""Does `fast.prune` reproduce the normal path when every unit is kept, and hit the matched token budget?

For --limit videos of the config's manifest (spread over duration, as scripts/check_gpu_pre.py), with the
config's `fast` flags (overlap forced off, any `fast.prune` replaced per check):
  (a) pre-ViT, keep 1.0 vs the normal `_forward`: cosine >= --min-cos and the same video-token count;
  (b) budget pre-pass at --match-fps (pixel signal, pre-ViT): the pre-pass predicted the decoded grid (no
      mismatch fallback) and the video tokens == the tokens of the real pipeline run at fps --match-fps
      (the same producer, `_results`, with the spec's fps replaced);
  (c) post-ViT `embed` signal, keep 1.0 vs the normal path: cosine >= --min-cos, same token count;
  (d) signal mv, when the --mv-cache directory exists and video.fps is 2: the number of `inf` units per video
      (t = 0 is always inf; any beyond it are kept unconditionally) and the token count as in (b);
  (e) pruned-ViT geometry gate with K < N units (`vit_mask_checks`): ViT attention never crosses temporal patches,
      so with whole temporal patches kept (t in {0, 2, 3, 5, 6, ...}) every kept unit is invariant, and under a
      50 % random unit mask the fully kept t = 0 units are. Gated per mask, min per-row cosine >= --vit-min-cos
      (0.9999): the pruned encoder's block-0 inputs (window order, rotary) equal the full run's at the kept rows,
      and in every block the attention fed the full run's input at the kept rows with the pruned segments
      reproduces the full attention output at the invariant rows. The end-to-end output is printed, not gated:
      in bf16 the GEMM kernel choice depends on the row count and this ViT amplifies 1-ulp noise (job 74964).
      An exact CPU oracle (tiny random encoder, float32) gives cosine 1.0 for all of them. Run it on a config
      without FP8 (dynamic activation scales change with the kept rows): it tests the geometry, not FP8 noise.
`--checks` picks a subset, e.g. `--checks a,b,c,d` on the FP8 config and `--checks e` on the bf16 one.
Prints one line per video and check; exits 1 if any check fails. Stacked case (fps 1 input, match 0.5):
`--video-fps 1 --match-fps 0.5`.

  uv run python scripts/check_prune.py --config configs/bench/fast_gpupre_fused_packed_sage_fp8_dev.yaml \\
      --limit 4 --mv-cache results/_cache/mv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def vit_mask_checks(
    vis, px, grid, min_cos: float = 0.9999, seed: int = 0
) -> list[tuple[str, bool, str]]:
    """Check (e) for one video: [(name, ok, message)]. `vis` = the vision encoder as the pipeline runs it,
    `px` = `pixel_values_videos` on its device, `grid` = `video_grid_thw` `[1, 3]`. Skipped when T < 2.

    Two masks: whole temporal patches (t in {0, 2, 3, 5, ...}; every kept unit is invariant) and a 50 % random
    unit mask (only the fully kept t = 0 units are invariant). Per mask, gated (min per-row cosine >= min_cos):
      - block-0 inputs: the pruned encoder's own block-0 attention input and rotary tables (built from
        `window_index`, `position_ids`) equal the full run's, restricted to the kept rows;
      - attention per block: in every block, the attention module fed the FULL run's input at the kept rows with
        the pruned `cu_seqlens` / `cu_window_seqlens` reproduces the full run's attention output at the invariant
        rows. Feeding the full run's inputs keeps GEMM noise from crossing blocks.
    Not gated (info): the end-to-end output at the invariant units. In bf16 it is not a geometry test: cuBLAS picks
    a different GEMM kernel for fewer rows (1-ulp differences, seen in `mlp.down_proj`), and this ViT amplifies a
    1-ulp perturbation to per-token cosine ~0.6 even without pruning (job 74964 diagnosis, 2026-11-27)."""
    import torch
    import torch.nn.functional as F
    from transformers.vision_utils import get_vision_window_index

    from omni_embed_fastpath.fastpath import prune as pr

    sms = vis.spatial_merge_size
    unit = sms * sms
    t, gh, gw = (int(v) for v in grid[0].tolist())
    hu, wu = gh // sms, gw // sms
    if t < 2:
        return [
            (
                "e vit masks",
                True,
                f"SKIPPED: T={t}, no mask with K < N keeps whole temporal patches",
            )
        ]
    dev = grid.device
    full_wi = get_vision_window_index(grid, sms, vis.window_size, vis.patch_size)[0].to(dev)
    frames = torch.tensor([i % 3 != 1 for i in range(t)], device=dev)
    whole = frames[:, None, None].expand(t, hu, wu).contiguous()
    gen = torch.Generator().manual_seed(seed)
    sc = torch.rand(t, hu, wu, generator=gen)
    sc[0] = float("inf")
    cases = []
    for name, kept, inv_t0 in (
        ("e vit whole-patch mask", whole, False),
        ("e vit t=0 under 50% unit mask", pr.select_units(sc.to(dev), 0.5, seed), True),
    ):
        kept = kept.to(dev)
        geom = pr.pruned_vision_kwargs(grid, kept, sms, vis.window_size, vis.patch_size)
        kept_w = kept.reshape(-1)[full_wi]  # kept units in HF window order
        inv_w = (
            (full_wi[kept_w] < hu * wu)
            if inv_t0
            else torch.ones_like(full_wi[kept_w], dtype=torch.bool)
        )
        cases.append(
            {
                "name": name,
                "kept": kept,
                "geom": geom,
                "sel": kept_w.repeat_interleave(unit),  # full window-order rows -> kept rows
                "cmp": inv_w.repeat_interleave(unit),  # kept rows -> invariant rows
                "cu": {
                    s: (c, int((c[1:] - c[:-1]).max()))
                    for s, c in (("full", geom["cu_seqlens"]), ("win", geom["cu_window_seqlens"]))
                },
                "cos": [],  # per block: (min, mean)
                "in0": None,  # full run's block-0 attention input / rotary at the kept rows
            }
        )
    layer = {id(b.attn): i for i, b in enumerate(vis.blocks)}
    fullatt = set(vis.fullatt_block_indexes)
    state = {"phase": "full", "busy": False, "case": None, "in0": None}

    def rowcos(a, b):
        return F.cosine_similarity(a.float(), b.float(), dim=-1)

    def hook(mod, args, kwargs, out):
        if state["busy"]:
            return
        x = args[0] if args else kwargs["hidden_states"]
        cos_e, sin_e = kwargs["position_embeddings"]
        i = layer[id(mod)]
        if state["phase"] == "pruned":
            if i == 0:
                state["in0"] = (x, cos_e, sin_e)
            return
        if i == 0:
            for c in cases:
                c["in0"] = tuple(v[c["sel"]] for v in (x, cos_e, sin_e))
        rest = {
            k: v
            for k, v in kwargs.items()
            if k not in ("cu_seqlens", "position_embeddings", "max_seqlen")
        }
        for c in cases:
            cu, mx = c["cu"]["full" if i in fullatt else "win"]
            pe = (cos_e[c["sel"]], sin_e[c["sel"]])
            state["busy"] = True
            try:
                o = mod(x[c["sel"]], cu_seqlens=cu, position_embeddings=pe, max_seqlen=mx, **rest)
            finally:
                state["busy"] = False
            r = rowcos(o[c["cmp"]], out[c["sel"]][c["cmp"]])
            c["cos"].append((float(r.min()), float(r.mean())))

    hooks = [b.attn.register_forward_hook(hook, with_kwargs=True) for b in vis.blocks]
    res = []
    try:
        with torch.inference_mode():
            full = vis(px.type(vis.dtype), grid_thw=grid, return_dict=True).pooler_output
            state["phase"] = "pruned"
            for c in cases:
                k, n = int(c["kept"].sum()), t * hu * wu
                x = pr.prune_patches(px, c["kept"]).type(vis.dtype)
                out = vis(x, grid_thw=grid, return_dict=True, **dict(c["geom"])).pooler_output
                got, ref = state["in0"], c["in0"]
                if any(a.shape != b.shape for a, b in zip(got, ref)):
                    res.append(
                        (
                            f"{c['name']}: block-0 inputs",
                            False,
                            f"shape {tuple(got[0].shape)} != {tuple(ref[0].shape)}",
                        )
                    )
                else:
                    low_h = float(rowcos(got[0], ref[0]).min())
                    # rotary tables: element-wise (sin rows at position 0 are all zero: no cosine)
                    d_rot = max(
                        float((a.float() - b.float()).abs().max()) for a, b in zip(got[1:], ref[1:])
                    )
                    res.append(
                        (
                            f"{c['name']}: block-0 inputs",
                            low_h >= min_cos and d_rot <= 1e-6,
                            (
                                f"K={k} of N={n} units, hidden cos min={low_h:.6f}, "
                                f"rotary max|diff|={d_rot:.2e}"
                            ),
                        )
                    )
                worst = min(range(len(c["cos"])), key=lambda j: c["cos"][j][0])
                low = c["cos"][worst][0]
                mean = sum(m for _, m in c["cos"]) / len(c["cos"])
                res.append(
                    (
                        f"{c['name']}: attention per block",
                        len(c["cos"]) == len(vis.blocks) and low >= min_cos,
                        (
                            f"K={k} of N={n} units, blocks={len(c['cos'])}, "
                            f"cos min={low:.6f} (block {worst}) mean={mean:.6f}"
                        ),
                    )
                )
                mask = pr.kept_token_mask(c["kept"]).to(full.device)
                inv = c["kept"].clone()
                if c["name"].startswith("e vit t=0"):
                    inv[1:] = False
                ref_o = full[pr.kept_token_mask(inv).to(full.device)]
                got_o = out[inv.reshape(-1)[mask.to(inv.device)].to(out.device)]
                e2e = rowcos(got_o, ref_o) if got_o.shape == ref_o.shape else None
                res.append(
                    (
                        f"{c['name']}: end-to-end (info)",
                        True,
                        "shape mismatch"
                        if e2e is None
                        else f"not gated (bf16 GEMM noise), cos mean={float(e2e.mean()):.6f} min={float(e2e.min()):.6f}",
                    )
                )
    finally:
        for h in hooks:
            h.remove()
    return res


CHECKS = "abcde"


def parse_checks(value: str) -> frozenset[str]:
    """`--checks`: comma-separated letters out of a-e (e.g. `a,b,c,d` or `e`)."""
    picked = frozenset(c.strip() for c in value.split(",") if c.strip())
    bad = sorted(c for c in picked if c not in CHECKS)
    if not picked or bad:
        raise argparse.ArgumentTypeError(
            f"--checks takes comma-separated letters from {','.join(CHECKS)}, got {value!r}"
        )
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench/fast_gpupre_fused_packed_sage_fp8_dev.yaml")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--mv-cache", default="results/_cache/mv")
    ap.add_argument("--min-cos", type=float, default=0.9999)
    ap.add_argument("--match-fps", type=float, default=1.0)
    ap.add_argument("--video-fps", type=float, default=None, help="override the config's video.fps")
    ap.add_argument(
        "--vit-min-cos", type=float, default=0.9999, help="check (e): min per-row cosine gate"
    )
    ap.add_argument(
        "--checks",
        type=parse_checks,
        default=frozenset(CHECKS),
        help="which checks to run, e.g. a,b,c,d or e (default all)",
    )
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    import yaml

    from omni_embed_fastpath.instrument import StageRecorder
    from omni_embed_fastpath.pipelines.base import MediaItem, get_pipeline
    from omni_embed_fastpath.pipelines.optimized_fast import _prune_cfg

    cfg = yaml.safe_load(_resolve(a.config).read_text())
    pipe_cfg = dict(cfg.get("pipeline_args") or {})
    fast = dict(pipe_cfg.get("fast") or {})
    fast.pop("overlap", None)  # inline batches: the check calls `_forward` itself
    fast.pop("prune", None)
    pipe_cfg["fast"] = fast
    pipe_cfg["gpus"] = cfg.get("gpus", {"ids": [0]})
    pipe_cfg["video"] = video = dict(cfg.get("video", {}))
    if a.video_fps is not None:
        video["fps"] = a.video_fps
    fps_in = float(video.get("fps") or 2.0)
    pipe_cfg["audio"] = cfg.get("audio", {})

    w = cfg["workload"]
    manifest = _resolve(w["manifest"])
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = sorted(rows, key=lambda r: r.get("duration_s", 0))
    rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    items = [
        MediaItem(
            video_id=r["video_id"],
            video_path=str(_resolve(w["dataset_dir"]) / r.get("file", f"{r['video_id']}.mp4")),
        )
        for r in rows
    ]
    mv_dir = _resolve(a.mv_cache)
    print(
        f"config={a.config} videos={len(items)} fps={fps_in} match_fps={a.match_fps} "
        f"min_cos={a.min_cos} mv_cache={mv_dir} checks={','.join(sorted(a.checks))}"
    )

    pipe = get_pipeline("fast")(pipe_cfg, StageRecorder(sync_timing=False))
    pipe.load()

    def set_prune(**p) -> None:
        pipe._prune = _prune_cfg({"prune": p}, video)

    def cos(x, y) -> float:
        return float(F.cosine_similarity(x.float(), y.float(), dim=-1).min())

    failures: list[str] = []

    def check(vid: str, name: str, ok: bool, msg: str) -> None:
        print(f"  {vid} {name}: {'ok' if ok else 'FAIL'} | {msg}")
        if not ok:
            failures.append(f"{vid} {name}: {msg}")

    m = f"match_fps={a.match_fps:g}"
    match_pre = {"placement": "pre", "match_fps": a.match_fps}
    checks = [  # (name, fast.prune, keep-1 entry (else the budget pre-pass), compare with the normal path)
        ("a pre keep=1", {"signal": "pixel", "placement": "pre"}, True, True),
        (f"b pre {m}", {"signal": "pixel", **match_pre}, False, False),
        ("c post embed keep=1", {"signal": "embed", "placement": "post"}, True, True),
    ]
    mv_ok = mv_dir.is_dir() and fps_in == 2.0
    if mv_ok:
        checks.append((f"d mv {m}", {"signal": "mv", **match_pre}, False, False))
    checks = [c for c in checks if c[0][0] in a.checks]
    need_base = any(vs_base for *_, vs_base in checks)  # a, c compare with the normal path
    need_real = any(
        not vs_base for *_, vs_base in checks
    )  # b, d compare with the real match-fps run

    for it in items:
        vid = it.video_id
        t0 = time.perf_counter()
        spec = pipe._spec("video", it)
        r = next(iter(pipe._results([spec])))
        batch, base_n = r["batch"], r["counts"][0]["video"]
        grid = [int(v) for v in batch["video_grid_thw"][0].tolist()]
        sms = pipe.model.visual.spatial_merge_size
        units = (grid[0], grid[1] // sms, grid[2] // sms)
        full = {"keep": 1.0, "grid": units, "goal": None, "video_id": vid}
        base = pipe._forward(batch) if need_base else None
        print(f"{vid} grid={grid} video_tokens={base_n} ({time.perf_counter() - t0:.1f}s)")
        real_n = real_grid = None
        if need_real:
            try:  # the real run at the match fps: same producer, spec fps replaced
                rm = next(iter(pipe._results([{**spec, "fps": a.match_fps}])))
                real_n = rm["counts"][0]["video"]
                real_grid = [int(v) for v in rm["batch"]["video_grid_thw"][0].tolist()]
                del rm
            except Exception as e:  # noqa: BLE001  report and keep checking the other videos
                check(vid, f"real {m} run", False, f"{type(e).__name__}: {e}")

        for name, p, keep1, vs_base in checks:
            try:
                set_prune(**{"match_fps": fps_in, "mv_cache": str(mv_dir), **p})
                pipe.prune_mismatch.clear()
                entry = full if keep1 else pipe._prune_entries([it])[0]
                if p["signal"] == "mv":
                    dev = pipe._on_device(batch)
                    px, g = dev["pixel_values_videos"], dev["video_grid_thw"]
                    with torch.inference_mode():
                        sc = pipe._unit_scores(px, g, vid)
                    n_inf, n_inf0 = int(torch.isinf(sc).sum()), int(torch.isinf(sc[0]).sum())
                    print(
                        f"  {vid} mv inf units: {n_inf} of {sc.numel()} "
                        f"(t=0: {n_inf0}, beyond t=0: {n_inf - n_inf0})"
                    )
                emb, n = pipe._forward_pruned(batch, entry)
                mismatch = pipe.prune_mismatch.get(vid)
                if vs_base:
                    c = cos(base, emb)
                    ok = c >= a.min_cos and n == base_n
                    check(vid, name, ok, f"cos={c:.6f} tokens={n} (normal {base_n})")
                else:
                    ok = real_n is not None and n == real_n and mismatch is None
                    check(
                        vid,
                        name,
                        ok,
                        f"keep={entry['keep']} predicted grid={entry['grid']} goal={entry['goal']} "
                        f"tokens={n} (real {m} run: {real_n}, grid {real_grid}) mismatch={mismatch}",
                    )
            except Exception as e:  # noqa: BLE001  report and keep checking the other videos
                check(vid, name, False, f"{type(e).__name__}: {e}")
        if "e" in a.checks:
            try:
                dev = pipe._on_device(batch)
                for name, ok, msg in vit_mask_checks(
                    pipe.model.visual,
                    dev["pixel_values_videos"],
                    dev["video_grid_thw"],
                    a.vit_min_cos,
                ):
                    check(vid, name, ok, msg)
                del dev
            except Exception as e:  # noqa: BLE001  report and keep checking the other videos
                check(vid, "e vit masks", False, f"{type(e).__name__}: {e}")
        if "d" in a.checks and not mv_ok:
            print(f"  {vid} d mv: SKIPPED (needs the cache directory {mv_dir} and video.fps 2)")
        torch.cuda.empty_cache()

    pipe.shutdown()
    if failures:
        print(f"FAILED {len(failures)} check(s):")
        for f in failures:
            print(f"  {f}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

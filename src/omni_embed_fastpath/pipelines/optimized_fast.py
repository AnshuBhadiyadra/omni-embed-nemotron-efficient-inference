"""`fast`: the baseline model with composable, exact (embedding-preserving) pipeline fixes.

pipeline_args:
  attn_implementation: sdpa | flash_attention_2        # read by BaselinePipeline.load (default sdpa)
  fast:
    lean: true                     # no (T, vocab) logits, no KV cache, no captured hidden states
    vit_grouped_attention: true    # one attention call per distinct window length (no-op under flash-attn)
    overlap:                       # CPU decode+preprocess workers running ahead of the GPU; omit = inline
      workers: 2                   # 0/omitted = no overlap (decode/preprocess inline, as the baseline)
      backend: process             # process | thread
      depth: 4                     # documents in flight (default 2*workers)
      torch_threads: 4             # intra-op threads per worker (resize); null = torch default
      torchcodec_threads: 4        # TORCHCODEC_NUM_THREADS per worker (ffmpeg decode threads)
      sharing_strategy: null       # torch.multiprocessing sharing strategy for workers (file_system if fd limits bite)
    query_batch_size: null         # null = baseline query path (padded batches of 32); 1 = one query per forward
    gpu_preprocess: false          # video: workers only decode (uint8); resize/normalize/patchify run on the GPU
    nvdec: false                   # video: decode with NVDEC (torchcodec CUDA build) in overlap threads; LOSSY, needs gpu_preprocess + overlap.backend: thread
    fused_ops: false               # torch.compile-fused RMSNorm / SwiGLU / vision rotary (fewer elementwise kernels)
    packed_linear: false           # one GEMM for ViT q/k/v, ViT gate/up, LLM q/k/v (fastpath/packed_linear.py)
    sage_attention: null           # LOSSY: {kernel, min_seq_len, kwargs}; SageAttention on long unmasked LLM
                                   # attention calls (documents); fastpath/sage_attention.py
    fp8_mlp: null                  # LOSSY: {targets, scale, scales, margin, min_rows, pack, fast_accum}; FP8
                                   # tensorwise MLP gate/up, quant fused into the norm; fastpath/fp8_mlp.py
    prune: null                    # LOSSY (video): drop video tokens to a matched budget (fastpath/prune*.py)
      signal: pixel                # pixel | mv | random | embed (embed needs placement: post)
      placement: pre               # pre = prune before the ViT (saves ViT + LLM); post = full ViT, prune LLM tokens
      match_fps: 1.0               # required, <= video.fps: per-video token budget = the count at this fps
      length_alpha: 0.0            # 0 = matched keep per video; > 0 = longer videos pruned harder (same total)
      mv_cache: results/_cache/mv  # signal mv: scripts/mv_probe.py cache (needs video.fps 2); relative = repo root
      seed: 0                      # tie-break / random-signal seed

Overlap needs `workload.batch_size: all` (or >= number of videos): the pipeline can only prefetch the items
it is handed in one `encode_videos` call. With workers > 0 the `decode`/`preprocess` stage rows of the
stage pass are worker-measured busy times (not main-process wall time); `vit`/`llm`/`pool`/`transfer`
are measured in the main process as in the baseline. Correctness gate: cosine vs the baseline reference
must stay ~1.0 for every setting here (all fixes are exact up to floating-point reordering), except the ones
marked LOSSY.

`fast.prune`: `encode_videos` first predicts each video's token count at `video.fps` and at `match_fps`
(container metadata + the pipeline's resize rules, inside the timed call) and turns them into a keep fraction
per video (`prune_budget`; at length_alpha 0 the kept tokens equal the match_fps run's tokens). If the decoded
grid differs from the prediction (e.g. the reader fell back to torchvision) the forward re-derives the keep
from the token goal (or the fps ratio when the metadata was unreadable), warns once per video and records it
in `run_stats()` (metrics.json `pipeline_stats.prune.mismatch`); it never aborts the run. The per-document forward then scores units (one unit = one LLM video token = 4 ViT patch
rows), keeps the first temporal patch plus the best-scoring units, feeds the kept patch rows to the ViT with
matching geometry kwargs (pre) or gathers the kept ViT outputs (post), and runs the LLM on the shortened
sequence with the full-sequence mRoPE positions. Token counts in the results are the pruned counts.
`scripts/check_prune.py` checks that keeping every unit reproduces the normal path.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

from omni_embed_fastpath.fastpath import (
    fp8_mlp,
    fused_ops,
    gpu_pre,
    packed_linear,
    prefetch,
    prune_budget,
    sage_attention,
    vit_attention,
)
from omni_embed_fastpath.instrument import DECODE, POOL, PREPROCESS, TRANSFER
from omni_embed_fastpath.pipelines.base import EncodeOutput, MediaItem, Modality, register
from omni_embed_fastpath.pipelines.baseline import (
    DEFAULT_MODEL_DIR,
    DOC_PREFIX,
    ROOT,
    VIDEO_TOKEN,
    BaselinePipeline,
)

log = logging.getLogger("fastpath.fast")

PRUNE_SIGNALS = ("pixel", "mv", "random", "embed")
PRUNE_PLACEMENTS = ("pre", "post")
_PRUNE_KEYS = {"signal", "placement", "match_fps", "length_alpha", "mv_cache", "seed"}
# qwen_omni_utils FPS, used when video.fps is unset (gpu_pre.read_frames / sample_indices)
_DEFAULT_FPS = 2.0


def _prune_cfg(fast: dict, video: dict) -> dict | None:
    """Validated `fast.prune` with defaults filled (plus `fps_in`), or None when pruning is off."""
    p = fast.get("prune")
    if not p:
        return None
    if not isinstance(p, dict):
        raise TypeError(f"fast.prune must be a mapping, got {p!r}")
    unknown = set(p) - _PRUNE_KEYS
    if unknown:
        raise ValueError(f"fast.prune: unknown keys {sorted(unknown)}")
    signal, placement = p.get("signal"), p.get("placement")
    if signal not in PRUNE_SIGNALS:
        raise ValueError(f"fast.prune.signal must be one of {PRUNE_SIGNALS}, got {signal!r}")
    if placement not in PRUNE_PLACEMENTS:
        raise ValueError(
            f"fast.prune.placement must be one of {PRUNE_PLACEMENTS}, got {placement!r}"
        )
    if signal == "embed" and placement != "post":
        raise ValueError(
            "fast.prune: signal embed scores post-ViT embeddings and needs placement: post"
        )
    fps_in = float(video.get("fps") or _DEFAULT_FPS)
    match_fps = p.get("match_fps")
    if match_fps is None or isinstance(match_fps, bool):
        raise ValueError("fast.prune.match_fps is required (a number of frames per second)")
    match_fps = float(match_fps)
    if not 0 < match_fps <= fps_in:
        raise ValueError(
            f"fast.prune.match_fps must be in (0, video.fps={fps_in}], got {match_fps}"
        )
    if signal == "mv" and fps_in != 2.0:
        raise ValueError(
            f"fast.prune: signal mv needs video.fps 2 (the motion-vector cache is computed at fps 2 only), "
            f"got {fps_in}"
        )
    alpha = float(p.get("length_alpha", 0.0))
    if alpha < 0:
        raise ValueError(f"fast.prune.length_alpha must be >= 0, got {alpha}")
    return {
        "signal": signal,
        "placement": placement,
        "match_fps": match_fps,
        "length_alpha": alpha,
        "mv_cache": str(p.get("mv_cache", "results/_cache/mv")),
        "seed": int(p.get("seed", 0)),
        "fps_in": fps_in,
    }


def _resolve_keep(entry: dict, actual_grid: tuple, cfg: dict) -> tuple[float, str | None]:
    """Keep fraction for the decoded unit grid. The pre-pass prediction holds -> (entry keep, None). Otherwise
    the entry's token goal over the actual tokens ("token goal"), or `match_fps / fps_in` when the pre-pass
    could not read the video ("fps ratio"); capped at 1."""
    if entry["grid"] is not None and tuple(entry["grid"]) == tuple(actual_grid):
        return entry["keep"], None
    if entry["goal"] is not None:
        return min(1.0, entry["goal"] / math.prod(actual_grid)), "token goal"
    return min(1.0, cfg["match_fps"] / cfg["fps_in"]), "fps ratio"


@register("fast")
class FastPipeline(BaselinePipeline):
    def load(self) -> None:
        import torch

        self.fast = dict(self.config.get("fast") or {})
        self.lean = bool(self.fast.get("lean", True))
        # validated before the weights load: a bad config fails fast
        self._prune = _prune_cfg(self.fast, self.config.get("video", {}))
        self.prune_mismatch: dict[str, dict] = {}  # video_id -> record (predicted vs decoded grid)
        self.prune_capped: set[str] = set()  # match_fps grid has more tokens than the input grid
        if self.fast.get("vit_grouped_attention", True):
            vit_attention.patch()
        if self.fast.get("fused_ops", False):
            fused_ops.patch()
        self.gpu_pre = bool(self.fast.get("gpu_preprocess", False))
        self.nvdec = bool(self.fast.get("nvdec", False))
        if self.nvdec and not self.gpu_pre:
            raise ValueError("fast.nvdec requires fast.gpu_preprocess: true")
        if self.nvdec and (self.fast.get("overlap") or {}).get("backend", "process") != "thread":
            raise ValueError(
                "fast.nvdec needs overlap.backend: thread (process workers hide the GPU)"
            )
        super().load()
        fp8 = self.fast.get("fp8_mlp")
        if fp8:  # before packing: it reads the plain gate/up Linears
            fp8 = fp8 if isinstance(fp8, dict) else {}
            counts = fp8_mlp.patch_model(self.model, fp8)
            log.info("fp8_mlp: layers patched %s (%s)", counts, fp8)
            if not all(counts.values()):
                raise RuntimeError(f"fast.fp8_mlp: a target matched no layer: {counts}")
        if self.fast.get("packed_linear", False):
            n = packed_linear.pack_model(self.model)
            log.info("packed_linear: %d projection groups packed", n)
            if n == 0:
                raise RuntimeError(
                    "fast.packed_linear: no projection group matched (transformers changed?)"
                )
        sage = self.fast.get("sage_attention")
        if sage:
            sage = sage if isinstance(sage, dict) else {}
            n = sage_attention.patch_model(self.model, sage)
            log.info("sage_attention: %d LLM attention modules routed (%s)", n, sage)
            if n == 0:
                raise RuntimeError("fast.sage_attention: no LLM attention module found")
        if self.lean:
            self.model.lm_head = (
                torch.nn.Identity()
            )  # output.logits is then the last hidden state (B, T, 2048)
        ov = dict(self.fast.get("overlap") or {})
        self._workers = int(ov.get("workers", 0) or 0)
        self._prefetcher = None
        if self._workers > 0:
            backend = ov.get("backend", "process")
            init_args = (
                str(self.config.get("model_dir", DEFAULT_MODEL_DIR)),
                ov.get("torch_threads"),
                ov.get("torchcodec_threads"),
                backend == "process",  # hide the GPU from worker processes only
                ov.get("sharing_strategy"),
            )
            self._prefetcher = prefetch.Prefetcher(
                backend, self._workers, ov.get("depth"), init_args
            )
        log.info(
            "fast: attn=%s lean=%s vit_grouped=%s overlap=%s",
            getattr(self.model.config, "_attn_implementation", "?"),
            self.lean,
            vit_attention.is_patched(),
            {"workers": self._workers, **{k: v for k, v in ov.items() if k != "workers"}}
            if self._workers
            else None,
        )
        if self._prune is not None:
            log.info("prune: %s", self._prune)

    # ---- spec building (what a worker needs to reproduce the baseline's inputs)
    def _spec(self, kind: str, item: MediaItem | None = None, text: str | None = None) -> dict:
        return {
            "kind": kind,
            "video_path": item.video_path if item else None,
            "text": (DOC_PREFIX + item.text) if (item and item.text) else text,
            "fps": self.config.get("video", {}).get("fps") if kind == "video" else None,
            "vopts": self._vopts(),
            "gpu_pre": self.gpu_pre and kind == "video",
            "nvdec_device": str(self.device) if (self.nvdec and kind == "video") else None,
            "audio_max_length": self.config.get("audio", {}).get("max_length", 2048000),
        }

    # ---- producer
    def _results(self, specs: list[dict]):
        if self._prefetcher is not None:
            if len(specs) == 1:
                log.warning(
                    "overlap enabled but encode_videos received a single item; set workload.batch_size: all"
                )
            yield from self._prefetcher.run(specs)
            return
        for spec in specs:  # inline: same stages, same ranges as the baseline
            if spec.get("gpu_pre"):
                with self.stages.range(DECODE):
                    frames = gpu_pre.read_frames(spec, spec.get("nvdec_device"))
                with self.stages.range(PREPROCESS):
                    batch, counts = gpu_pre.text_inputs(
                        frames.shape[0], frames.shape[2], frames.shape[3], spec, self.processor
                    )
                batch["frames_u8"] = frames
                yield {"batch": batch, "counts": counts}
                continue
            with self.stages.range(DECODE):
                dec = prefetch.decode(spec, self.processor)
            with self.stages.range(PREPROCESS):
                batch, counts = prefetch.preprocess(dec, spec, self.processor)
            yield {"batch": batch, "counts": counts}

    # ---- consumer
    def _on_device(self, batch: dict) -> dict:
        import torch

        with self.stages.range(TRANSFER):
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        frames = batch.pop("frames_u8", None)
        if frames is not None:  # GPU preprocessing: uint8 frames -> pixel_values_videos
            with self.stages.range(PREPROCESS), torch.inference_mode():
                batch["pixel_values_videos"] = gpu_pre.gpu_pixels(
                    frames, self.processor.video_processor, self._vopts()
                )
            del frames
        return batch

    def _llm_pool(self, mask, **inputs):
        """Thinker forward + masked mean pool (call under inference_mode)."""
        import torch.nn.functional as F

        if self.lean:
            hs = self.model(**inputs, use_cache=False).logits  # lm_head is Identity
        else:
            hs = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
        with self.stages.range(POOL):
            m = mask[..., None].bool()
            emb = hs.masked_fill(~m, 0.0).sum(dim=1) / mask.sum(dim=1)[..., None]
            return F.normalize(emb.float(), dim=-1)

    def _forward(self, batch: dict):
        import torch

        batch = self._on_device(batch)
        with torch.inference_mode():
            return self._llm_pool(batch["attention_mask"], **batch)

    def _unit_scores(self, pixel_values, grid_thw, video_id: str):
        """Pre-ViT signal scores `[T, Hu, Wu]` for `fast.prune.signal` pixel | mv | random."""
        from omni_embed_fastpath.fastpath import prune_signals as ps

        cfg = self._prune
        sms = self.model.visual.spatial_merge_size
        if cfg["signal"] == "random":
            return ps.random_scores(grid_thw, cfg["seed"], sms)
        pix = ps.pixel_scores(pixel_values, grid_thw, sms)
        if cfg["signal"] == "pixel":
            return pix
        if cfg["signal"] == "mv":
            cache = Path(cfg["mv_cache"])
            return ps.mv_scores(
                cache if cache.is_absolute() else ROOT / cache, video_id, grid_thw, pix, sms
            )
        raise ValueError(f"no pre-ViT scores for signal {cfg['signal']!r}")

    def _forward_pruned(self, batch: dict, entry: dict):
        """One video document with `fast.prune`; entry from `_prune_entries`. Returns (emb, video tokens)."""
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        from omni_embed_fastpath.fastpath import prune as pr
        from omni_embed_fastpath.fastpath.prune_signals import embed_scores

        cfg, vid = self._prune, entry["video_id"]
        batch = self._on_device(batch)
        ids, mask = batch.pop("input_ids"), batch.pop("attention_mask")
        grid, px = batch.pop("video_grid_thw"), batch.pop("pixel_values_videos")
        spg = batch.pop("video_second_per_grid", None)
        if batch:
            raise ValueError(
                f"video {vid!r}: unexpected batch keys under fast.prune: {sorted(batch)}"
            )
        vis = self.model.visual
        sms = vis.spatial_merge_size
        t, gh, gw = (int(v) for v in grid[0].tolist())
        actual = (t, gh // sms, gw // sms)
        keep, how = _resolve_keep(entry, actual, cfg)
        # prediction failed (reader fallback, unreadable metadata): never abort the run
        if how is not None:
            self._note_mismatch(vid, entry, actual, keep, how)
        with torch.inference_mode():
            # mRoPE positions of the full sequence; surviving tokens keep theirs
            pos, _ = self.model.get_rope_index(ids, None, grid, mask, False, None, spg)
            if cfg["placement"] == "pre":
                kept = pr.select_units(self._unit_scores(px, grid, vid), keep, cfg["seed"])
                geom = pr.pruned_vision_kwargs(grid, kept, sms, vis.window_size, vis.patch_size)
                px = pr.prune_patches(px, kept).type(vis.dtype)
                units = vis(px, grid_thw=grid, return_dict=True, **geom).pooler_output  # `vit` hook
            else:  # post: full ViT, as get_video_features
                units = vis(px.type(vis.dtype), grid_thw=grid, return_dict=True).pooler_output
                if cfg["signal"] == "embed":
                    scores = embed_scores(units, grid, sms)
                else:
                    scores = self._unit_scores(px, grid, vid)
                kept = pr.select_units(scores, keep, cfg["seed"])
                units = units[pr.kept_token_mask(kept).to(units.device)]
            tokens = pr.kept_token_mask(kept)
            ids, mask, pos = pr.prune_llm_inputs(ids, mask, pos, VIDEO_TOKEN, tokens)
            emb = self._llm_pool(
                mask,
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                mm_encoder_outputs={"video": BaseModelOutputWithPooling(pooler_output=(units,))},
            )
        return emb, int(tokens.sum())

    def _note_mismatch(self, vid: str, entry: dict, actual: tuple, keep: float, how: str) -> None:
        predicted = None if entry["grid"] is None else list(entry["grid"])
        if vid not in self.prune_mismatch:
            log.warning(
                "prune: video %r decoded grid %s != predicted %s; keep %.4f from the %s",
                vid,
                list(actual),
                predicted,
                keep,
                how,
            )
        self.prune_mismatch[vid] = {
            "video_id": vid,
            "predicted": predicted,
            "actual": list(actual),
            "keep": keep,
            "resolved_by": how,
        }

    def _prune_entries(self, items: Sequence[MediaItem]) -> list[dict]:
        """Budget pre-pass (container metadata only): per video {video_id, keep, grid, goal}; grid/goal = the
        predicted input unit grid and kept-token goal, all None when the metadata is unreadable."""
        cfg = self._prune
        vp = self.processor.video_processor
        budgets = prune_budget.budget_tokens(
            [it.video_path for it in items],
            cfg["fps_in"],
            cfg["match_fps"],
            self._vopts(),
            tps=vp.temporal_patch_size,
            patch=vp.patch_size,
            merge=vp.merge_size,
        )
        ok = [b for b in budgets if b is not None]
        keeps = iter(
            prune_budget.video_keeps(
                [b["tokens_in"] for b in ok],
                [b["tokens_tgt"] for b in ok],
                cfg["length_alpha"],
                floor=[b["grid_in"][1] * b["grid_in"][2] for b in ok],
            )
            if ok
            else []
        )
        entries = []
        for it, b in zip(items, budgets, strict=True):
            if b is None:
                entries.append({"video_id": it.video_id, "keep": None, "grid": None, "goal": None})
                continue
            if b["tokens_tgt"] > b["tokens_in"]:
                self.prune_capped.add(it.video_id)
            k = next(keeps)
            goal = k * b["tokens_in"]
            entries.append({"video_id": it.video_id, "keep": k, "grid": b["grid_in"], "goal": goal})
        return entries

    def _encode_specs(self, specs: list[dict], prunes: list[dict | None] | None = None):
        """prunes: one `_prune_entries` entry (or None) per spec, in spec order (the producer keeps order)."""
        import torch

        embs, counts = [], []
        prunes = prunes if prunes is not None else [None] * len(specs)
        for r, entry in zip(self._results(specs), prunes, strict=True):
            if self._prefetcher is not None and self.stages.sync_timing:
                self.stages.records.append((DECODE, float(r["decode_s"])))
                self.stages.records.append((PREPROCESS, float(r["preprocess_s"])))
            if entry is None:
                embs.append(self._forward(r["batch"]))
                counts.extend(r["counts"])
            else:
                emb, n_video = self._forward_pruned(r["batch"], entry)
                embs.append(emb)
                counts.extend({**c, "video": n_video} for c in r["counts"])
        return torch.cat(embs, dim=0), counts

    # ---- Pipeline interface
    def encode_texts(self, texts: Sequence[str]) -> EncodeOutput:
        qbs = self.fast.get("query_batch_size")
        if not qbs:
            return super().encode_texts(texts)  # baseline query path (padded batches as handed in)
        import torch

        outs = [
            super(FastPipeline, self).encode_texts(texts[i : i + qbs])
            for i in range(0, len(texts), qbs)
        ]
        return EncodeOutput(
            torch.cat([o.embeddings for o in outs]), [c for o in outs for c in o.token_counts]
        )

    def encode_videos(self, items: Sequence[MediaItem], modality: Modality) -> EncodeOutput:
        import torch.nn.functional as F

        if modality == Modality.TEXT:
            return self.encode_texts([i.text or "" for i in items])
        prune = self._prune is not None and modality != Modality.AUDIO
        prunes = self._prune_entries(items) if prune else None  # timed: part of encode_videos
        if modality in (Modality.VIDEO, Modality.AUDIO):
            emb, counts = self._encode_specs(
                [self._spec(modality.value, it) for it in items], prunes
            )
            return EncodeOutput(emb, counts)
        # audio+video separately: one producer stream (all video docs, then all audio docs) keeps workers busy.
        n = len(items)
        specs = [self._spec("video", it) for it in items] + [
            self._spec("audio", it) for it in items
        ]
        emb, counts = self._encode_specs(specs, prunes + [None] * n if prunes else None)
        ve, ae, vc, ac = emb[:n], emb[n:], counts[:n], counts[n:]
        comb = F.normalize(ve + ae, dim=-1)
        counts = [
            {"text": v["text"] + a["text"], "audio": a["audio"], "video": v["video"]}
            for v, a in zip(vc, ac)
        ]
        return EncodeOutput(comb, counts, {"video": ve, "audio": ae})

    def run_stats(self) -> dict:
        if self._prune is None:
            return {}
        return {
            "prune": {
                **self._prune,
                "mismatch": list(self.prune_mismatch.values()),
                "capped": sorted(self.prune_capped),
            }
        }

    def shutdown(self) -> None:
        if self._prune is not None:
            log.info(
                "prune: %d grid mismatches %s; %d capped",
                len(self.prune_mismatch),
                sorted(self.prune_mismatch)[:20],
                len(self.prune_capped),
            )
        if self.fast.get("sage_attention"):
            log.info("sage_attention calls: %s", sage_attention.STATS)
        if self.fast.get("fp8_mlp"):
            log.info("fp8_mlp calls: %s", fp8_mlp.STATS)
        if self._prefetcher is not None:
            self._prefetcher.close()
            self._prefetcher = None
        super().shutdown()

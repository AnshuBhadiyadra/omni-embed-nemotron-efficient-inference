"""CPU decode + preprocess that runs ahead of the GPU (producer/consumer).

`prepare(spec)` turns one document spec into the processor batch the model consumes. It calls exactly
the same functions as `BaselinePipeline._media_docs` / `_embed_docs` (chat template, qwen_omni_utils
`process_mm_info`, the HF processor, ffmpeg audio decode), so the tensors are identical to the baseline's.

`Prefetcher` runs `prepare` in a pool (processes by default; threads optional) with a bounded number of
in-flight documents and yields results in input order. Worker processes are started with `spawn`,
never see the GPU (`CUDA_VISIBLE_DEVICES=""`), load their own copy of the processor once, and hand
tensors back through torch's shared-memory reducers.

Keep top-level imports light: this module is imported in spawned workers.
"""

from __future__ import annotations

import itertools
import logging
import os
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

log = logging.getLogger("fastpath.prefetch")

_W: dict[str, Any] = {}  # per-process worker state


def init_worker(
    model_dir: str,
    torch_threads: int | None = None,
    torchcodec_threads: int | None = None,
    hide_gpu: bool = False,
    sharing_strategy: str | None = None,
) -> None:
    """Load the processor once per worker. Env vars are set before the libraries that read them are imported."""
    if hide_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if torchcodec_threads:
        os.environ["TORCHCODEC_NUM_THREADS"] = str(torchcodec_threads)
    import torch

    if torch_threads:
        torch.set_num_threads(int(torch_threads))
    if sharing_strategy:
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)
    from transformers import AutoProcessor

    _W["processor"] = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)


def build_doc(spec: dict) -> dict:
    """One chat-template document, same structure as the baseline builds.

    spec: kind (text|audio|video), text (already prefixed, optional for media), video_path, fps.
    """
    kind = spec["kind"]
    if kind == "text":
        return {"role": "user", "content": [{"type": "text", "text": spec["text"]}]}
    if kind == "audio":
        from omni_embed_fastpath.pipelines.baseline import _decode_audio

        el: dict = {"type": "audio", "audio": _decode_audio(spec["video_path"])}
    elif kind == "video":
        el = {"type": "video", "video": spec["video_path"]}
        if spec.get("fps"):
            el["fps"] = spec["fps"]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    content = [el]
    if spec.get("text"):
        content.insert(0, {"type": "text", "text": spec["text"]})
    return {"role": "user", "content": content}


def decode(spec: dict, processor=None) -> dict:
    """Stage `decode`: chat template + media read/sample/resize (qwen_omni_utils)."""
    from qwen_omni_utils import process_mm_info

    proc = processor or _W["processor"]
    docs = [[build_doc(spec)]]  # one conversation per document
    texts = proc.apply_chat_template(docs, add_generation_prompt=False, tokenize=False)
    audio, images, videos = process_mm_info(docs, use_audio_in_video=False)
    return {"texts": texts, "audio": audio, "images": images, "videos": videos}


def preprocess(decoded: dict, spec: dict, processor=None) -> tuple[dict, list[dict]]:
    """Stage `preprocess`: HF processor -> CPU tensors; per-document token counts."""
    from omni_embed_fastpath.pipelines.baseline import AUDIO_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN

    proc = processor or _W["processor"]
    batch = proc(
        text=decoded["texts"],
        images=decoded["images"],
        videos=decoded["videos"],
        audio=decoded["audio"],
        return_tensors="pt",
        text_kwargs={"truncation": True, "padding": True, "max_length": 204800},
        videos_kwargs=spec["vopts"],
        audio_kwargs={"max_length": spec["audio_max_length"]},
    )
    batch = {k: v for k, v in batch.items()}
    ids, mask = batch["input_ids"], batch["attention_mask"]
    counts = []
    for i in range(ids.shape[0]):
        row = ids[i][mask[i].bool()]
        v, a, im = (int((row == t).sum()) for t in (VIDEO_TOKEN, AUDIO_TOKEN, IMAGE_TOKEN))
        counts.append({"text": int(row.numel()) - v - a - im, "audio": a, "video": v + im})
    return batch, counts


def prepare(spec: dict) -> dict:
    """decode + preprocess for one spec (worker entry point). Returns batch, counts and stage seconds.

    spec["gpu_pre"] (video only): decode to uint8 frames + text side; pixels are made on the GPU by the consumer.
    """
    if spec.get("gpu_pre") and spec["kind"] == "video":
        from omni_embed_fastpath.fastpath import gpu_pre

        out = gpu_pre.worker_prepare(spec, _W["processor"])
        out["pid"] = os.getpid()
        return out
    t0 = time.perf_counter()
    dec = decode(spec)
    t1 = time.perf_counter()
    batch, counts = preprocess(dec, spec)
    t2 = time.perf_counter()
    return {
        "batch": batch,
        "counts": counts,
        "decode_s": t1 - t0,
        "preprocess_s": t2 - t1,
        "pid": os.getpid(),
    }


class Prefetcher:
    """Bounded, order-preserving pool. `backend`: process (default) | thread."""

    def __init__(
        self,
        backend: str = "process",
        workers: int = 2,
        depth: int | None = None,
        init_args: tuple | None = None,
    ):
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.backend = backend
        self.workers = workers
        self.depth = int(depth) if depth else 2 * workers
        self.ex: Executor
        if backend == "process":
            import multiprocessing as mp

            kw = (
                {"initializer": init_worker, "initargs": init_args} if init_args is not None else {}
            )
            self.ex = ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn"), **kw
            )
        elif backend == "thread":
            if init_args is not None:
                init_worker(*init_args)
            self.ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prefetch")
        else:
            raise ValueError(f"unknown backend {backend!r}")

    def run(self, specs: Iterable[dict], fn: Callable[[dict], Any] = prepare) -> Iterator[Any]:
        """Yield fn(spec) for each spec, in order, keeping at most `depth` specs in flight."""
        it = iter(specs)
        pending = deque(self.ex.submit(fn, s) for s in itertools.islice(it, self.depth))
        while pending:
            fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(self.ex.submit(fn, nxt))
            yield fut.result()

    def close(self) -> None:
        self.ex.shutdown(wait=True, cancel_futures=True)

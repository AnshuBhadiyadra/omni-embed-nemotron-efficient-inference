"""Prefetcher: order preserved, in-flight bound respected, both backends; build_doc mirrors the baseline."""

from __future__ import annotations

import threading
import time

import pytest

from omni_embed_fastpath.fastpath import prefetch

_lock = threading.Lock()
_state = {"inflight": 0, "max": 0}


def _slow_square(spec: dict) -> int:
    with _lock:
        _state["inflight"] += 1
        _state["max"] = max(_state["max"], _state["inflight"])
    time.sleep(0.01 * (5 - spec["i"] % 5))  # later items finish earlier than earlier ones
    with _lock:
        _state["inflight"] -= 1
    return spec["i"] ** 2


def _square(spec: dict) -> int:
    return spec["i"] ** 2


def test_thread_backend_preserves_order_and_bounds_inflight():
    _state.update(inflight=0, max=0)
    p = prefetch.Prefetcher(backend="thread", workers=3, depth=4)
    try:
        out = list(p.run([{"i": i} for i in range(12)], fn=_slow_square))
    finally:
        p.close()
    assert out == [i * i for i in range(12)]
    assert 1 <= _state["max"] <= 4


def test_process_backend_preserves_order():
    p = prefetch.Prefetcher(backend="process", workers=2, depth=3)
    try:
        out = list(p.run([{"i": i} for i in range(7)], fn=_square))
    finally:
        p.close()
    assert out == [i * i for i in range(7)]


def test_empty_input_and_bad_backend():
    p = prefetch.Prefetcher(backend="thread", workers=1)
    try:
        assert list(p.run([], fn=_square)) == []
    finally:
        p.close()
    with pytest.raises(ValueError):
        prefetch.Prefetcher(backend="gpu")
    with pytest.raises(ValueError):
        prefetch.Prefetcher(backend="thread", workers=0)


def test_build_doc_matches_baseline_shape():
    v = prefetch.build_doc({"kind": "video", "video_path": "/x/a.mp4", "fps": 2, "text": None})
    assert v == {"role": "user", "content": [{"type": "video", "video": "/x/a.mp4", "fps": 2}]}
    v2 = prefetch.build_doc(
        {"kind": "video", "video_path": "/x/a.mp4", "fps": None, "text": "passage: hi"}
    )
    assert v2["content"] == [
        {"type": "text", "text": "passage: hi"},
        {"type": "video", "video": "/x/a.mp4"},
    ]
    t = prefetch.build_doc({"kind": "text", "text": "query: q"})
    assert t == {"role": "user", "content": [{"type": "text", "text": "query: q"}]}
    with pytest.raises(ValueError):
        prefetch.build_doc({"kind": "image"})

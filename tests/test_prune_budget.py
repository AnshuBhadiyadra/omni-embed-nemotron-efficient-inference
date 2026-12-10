import random

import pytest
import torch

from omni_embed_fastpath.fastpath import gpu_pre
from omni_embed_fastpath.fastpath.prune import select_units
from omni_embed_fastpath.fastpath.prune_budget import budget_frames, budget_tokens, video_keeps


def test_alpha0_equals_matched_keep():
    n_in, n_tgt = [40, 100, 384], [20, 50, 300]
    assert video_keeps(n_in, n_tgt) == [0.5, 0.5, 300 / 384]


def test_total_preserved():
    rng = random.Random(0)
    for _ in range(20):
        n_in = [rng.randint(2, 384) for _ in range(30)]
        n_tgt = [rng.randint(1, n) for n in n_in]
        keeps = video_keeps(n_in, n_tgt, length_alpha=0.5)
        total = sum(k * n for k, n in zip(keeps, n_in, strict=True))
        assert abs(total - sum(n_tgt)) <= 1.0
        assert all(0 < k <= 1 for k in keeps)


def test_long_videos_pruned_harder():
    n_in = [10, 20, 40, 80, 160, 320, 384]
    n_tgt = [5, 10, 20, 40, 80, 160, 192]
    keeps = video_keeps(n_in, n_tgt, length_alpha=0.5)
    assert keeps == sorted(keeps, reverse=True)
    assert keeps[0] > keeps[-1]


def test_floor_one_patch():
    n_in = [10, 400]
    keeps = video_keeps(n_in, [10, 1], length_alpha=2.0)
    assert keeps[1] == pytest.approx(1 / 400)
    assert all(k * n >= 1 - 1e-9 for k, n in zip(keeps, n_in, strict=True))


def test_target_above_input_clips_to_one():
    assert video_keeps([10, 20], [30, 30], length_alpha=0.5) == [1.0, 1.0]


def test_capped_video():
    # 768 sampled frames at fps 2 and a 600-frame target: 384 and 300 temporal patches.
    assert video_keeps([384], [300]) == [300 / 384]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        video_keeps([10, 20], [5])


def _fake_meta(monkeypatch, bad=(), hw=(360, 640)):
    """video_meta -> (fps, total, h, w); one 'frame' per path character per unit fps. Returns the open log."""
    opened = []

    def meta(path):
        opened.append(path)
        if path in bad:
            raise OSError("cannot open")
        return 30.0, 1000, *hw

    def idx(path, vfps, total, fps):
        return list(range(int(len(path) * fps)))

    monkeypatch.setattr(gpu_pre, "video_meta", meta)
    monkeypatch.setattr(gpu_pre, "indices_from_meta", idx)
    return opened


def test_budget_frames_opens_each_video_once(monkeypatch):
    opened = _fake_meta(monkeypatch)
    n_in, n_tgt = budget_frames(["aa", "bbbb"], 2.0, 1.0, workers=2)
    assert n_in == [4, 8]
    assert n_tgt == [2, 4]
    assert sorted(opened) == ["aa", "bbbb"]


def test_budget_frames_names_failing_path(monkeypatch):
    _fake_meta(monkeypatch, bad={"bad.mp4"})
    with pytest.raises(RuntimeError, match=r"bad\.mp4: cannot open"):
        budget_frames(["ok.mp4", "bad.mp4"], 2.0, 1.0, workers=2)


VOPTS = {"min_pixels": 6272, "max_pixels": 50176}


def _grid(n, h0, w0):
    h1, w1 = gpu_pre.first_resize_hw(n, h0, w0)
    h2, w2 = gpu_pre.second_resize_hw(h1, w1, VOPTS)
    return (-(-n // 2), h2 // 28, w2 // 28)


def test_budget_tokens_predicts_grids_per_fps(monkeypatch):
    # 1080p: 768 sampled frames at fps 2 vs 400 at fps 1 -> different spatial unit grids (5x11 vs 6x10)
    path = "v" * 384
    opened = _fake_meta(monkeypatch, hw=(1080, 1920))
    (b,) = budget_tokens([path], 2.0, 400 / 384, VOPTS, workers=1)
    assert opened == [path]
    assert b["grid_in"] == _grid(768, 1080, 1920) == (384, 5, 11)
    assert b["grid_tgt"] == _grid(400, 1080, 1920) == (200, 6, 10)
    assert b["tokens_in"] == 384 * 55 and b["tokens_tgt"] == 200 * 60


def test_budget_tokens_unreadable_is_none(monkeypatch, caplog):
    _fake_meta(monkeypatch, bad={"bad.mp4"})
    with caplog.at_level("WARNING"):
        out = budget_tokens(["ok.mp4", "bad.mp4"], 2.0, 1.0, VOPTS, workers=2)
    assert out[0] is not None and out[1] is None
    assert "bad.mp4" in caplog.text


def test_alpha0_token_keep_gives_exact_tokens():
    rng = random.Random(0)
    for _ in range(300):
        t, hu, wu = rng.randint(1, 60), rng.randint(1, 12), rng.randint(1, 12)
        n_in = t * hu * wu
        n_tgt = rng.randint(hu * wu, n_in)  # at least the always-kept first temporal patch
        (keep,) = video_keeps([n_in], [n_tgt])
        kept = select_units(torch.zeros(t, hu, wu), keep)
        assert int(kept.sum()) == n_tgt, (t, hu, wu, n_tgt, keep)


def test_video_keeps_per_video_floor():
    n_in = [400, 4000, 40000]
    floor = [40, 400, 400]
    keeps = video_keeps(n_in, [100, 100, 100], 1.0, floor=floor)
    for k, n, f in zip(keeps, n_in, floor, strict=True):
        assert k * n >= f - 1e-9
    assert keeps == [f / n for f, n in zip(floor, n_in, strict=True)]  # target below the floors
    keeps = video_keeps(n_in, [200, 2000, 20000], 0.5, floor=floor)
    assert sum(k * n for k, n in zip(keeps, n_in, strict=True)) == pytest.approx(22200)
    assert all(k * n >= f - 1e-9 for k, n, f in zip(keeps, n_in, floor, strict=True))
    with pytest.raises(ValueError):
        video_keeps(n_in, [1, 1, 1], 0.5, floor=[1, 1])


def test_budget_tokens_missing_dimensions_is_none(monkeypatch, caplog):
    _fake_meta(monkeypatch, hw=(None, None))  # torchcodec metadata height/width are Optional
    with caplog.at_level("WARNING"):
        assert budget_tokens(["a.mp4"], 2.0, 1.0, VOPTS, workers=1) == [None]
    assert "a.mp4" in caplog.text

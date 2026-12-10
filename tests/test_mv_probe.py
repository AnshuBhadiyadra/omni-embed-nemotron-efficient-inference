import math

import numpy as np
import pytest

from scripts.mv_probe import (
    MV_DTYPE,
    accumulate,
    block_to_units,
    patch_scores,
    static_fraction,
)

VOPTS = {"min_pixels": 6272, "max_pixels": 50176}


def _mvs(rows):
    """rows: (source, w, h, dst_x, dst_y, motion_x, motion_y, motion_scale)"""
    a = np.zeros(len(rows), dtype=MV_DTYPE)
    for i, (src, w, h, dx, dy, mx, my, sc) in enumerate(rows):
        a[i]["source"], a[i]["w"], a[i]["h"] = src, w, h
        a[i]["dst_x"], a[i]["dst_y"] = dx, dy
        a[i]["src_x"], a[i]["src_y"] = dx - mx // sc, dy - my // sc
        a[i]["motion_x"], a[i]["motion_y"], a[i]["motion_scale"] = mx, my, sc
    return a


def _target_hw(h0=360, w0=640, nframes=60):
    from omni_embed_fastpath.fastpath.gpu_pre import first_resize_hw, second_resize_hw

    h1, w1 = first_resize_hw(nframes, h0, w0)
    return second_resize_hw(h1, w1, VOPTS)


def test_block_to_units_one_block():
    h2, w2 = _target_hw()
    assert (h2, w2) == (168, 280)  # the real 360p target: 6 x 10 units of 28 px
    grid, n_future = block_to_units(_mvs([(-1, 16, 16, 8, 8, 8, 0, 2)]), 360, 640, h2, w2)
    assert grid.shape == (6, 10)
    assert grid[0, 0] == pytest.approx(4.0)
    assert np.isnan(grid).sum() == 59
    assert n_future == 0


def test_block_to_units_max_over_blocks_and_spanning():
    # a 64x64 block spans several units; a smaller block with more motion wins in its unit
    mvs = _mvs([(-1, 64, 64, 32, 32, 2, 0, 1), (-1, 8, 8, 4, 4, 0, 6, 1)])
    grid, _ = block_to_units(mvs, 360, 640, 168, 280)
    assert grid[0, 0] == pytest.approx(6.0)
    # 64 source px -> 28 target px exactly at 640 -> 280: unit (0, 1) starts at 64 source px, not covered
    assert np.isnan(grid[0, 1])


def test_block_to_units_counts_future_refs():
    mvs = _mvs(
        [(-1, 16, 16, 8, 8, 0, 0, 1), (1, 16, 16, 24, 8, 0, 0, 1), (1, 16, 16, 40, 8, 0, 0, 1)]
    )
    _, n_future = block_to_units(mvs, 360, 640, 168, 280)
    assert n_future == 2


def test_static_fraction():
    assert static_fraction(np.array([[0, 0.4], [3, np.nan]]), 0.5) == pytest.approx(0.5)


def test_accumulate_nan_is_changed_per_unit():
    a = np.array([[0.0, 1.0], [2.0, 0.0]])
    b = np.array([[np.nan, 3.0], [0.5, 0.0]])
    out = accumulate([a, b])
    assert math.isinf(out[0, 0])
    assert out[0, 1] == pytest.approx(3.0)
    assert out[1, 0] == pytest.approx(2.0)
    assert out[1, 1] == 0.0


def test_patch_scores_intervals_and_first_patch():
    g = lambda v: np.full((2, 2), v)
    # decoded frames 0..5, sampled 0,1 | 2,3 | 4,5 ; frame 1 is a keyframe-free inter frame
    grids = {i: g(float(i)) for i in range(1, 6)}
    scores, kp = patch_scores(grids, key_frames={0}, sampled=[0, 1, 2, 3, 4, 5])
    assert scores.shape == (3, 2, 2)
    assert np.isinf(scores[0]).all()  # t = 0 has no previous patch
    assert scores[1] == pytest.approx(g(3.0))  # frames 2, 3 (interval after frame 1)
    assert scores[2] == pytest.approx(g(5.0))
    assert kp == []


def test_keyframe_patch_flagged():
    grids = {i: np.zeros((2, 2)) for i in (1, 2, 3, 5)}  # frame 4 is a keyframe (no MVs)
    scores, kp = patch_scores(grids, key_frames={0, 4}, sampled=[0, 1, 2, 3, 4, 5])
    assert kp == [2]
    assert np.isnan(scores[2]).all()
    assert (scores[1] == 0).all()


def test_frame_without_mvs_is_intra():
    # a non-key frame with no MV side data (e.g. a non-IDR I frame) makes every unit inf
    grids = {1: np.zeros((2, 2)), 3: np.zeros((2, 2))}
    scores, kp = patch_scores(grids, key_frames={0}, sampled=[0, 1, 2, 3], grid_hw=(2, 2))
    assert np.isinf(scores[1]).all() and kp == []


def _clip(tmp_path):
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    p = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30", "-t", "3",
         "-c:v", "libx264", "-g", "10", "-bf", "2", "-pix_fmt", "yuv420p", str(p)],
        check=True,
    )  # fmt: skip
    return p


def test_real_clip_side_data_dtype_and_probe(tmp_path):
    import av

    from scripts.mv_probe import _mv_side_data, probe_video

    p = _clip(tmp_path)
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        s.codec_context.options = {"flags2": "+export_mvs"}
        arrs = [a for a in (_mv_side_data(f) for f in c.decode(s)) if a is not None]
    assert arrs and arrs[0].dtype == MV_DTYPE  # PyAV's real dtype matches ours
    r = probe_video(
        {"id": "clip", "path": str(p), "threads": 2, "vopts": VOPTS, "plain": True,
         "cache": str(tmp_path / "mv")}
    )  # fmt: skip
    assert "error" not in r
    assert r["frames_with_mvs"] > 0 and r["mv_coverage_mean"] > 0.5
    z = np.load(tmp_path / "mv" / "clip.npz")
    assert z["scores"].shape == (3, 6, 10)
    assert list(z["keyframe_patches"]) == [1, 2]  # keyframes at frames 10 and 20


def test_export_overhead_from_dedicated_decodes(tmp_path, monkeypatch):
    # Smoke job 73647: overhead came out -0.5 because the in-loop timing subtracted grid math that
    # overlapped frame-threaded decoding. Overhead must come from grid-math-free decodes, order-balanced.
    import scripts.mv_probe as mp

    calls = []
    times = {False: [2.0, 1.8], True: [2.2, 2.4]}  # plain, export: best-of = 1.8 and 2.2

    def fake(path, threads, export):
        calls.append(export)
        return times[export].pop(0), 1

    monkeypatch.setattr(mp, "_decode_time", fake)
    p = _clip(tmp_path)
    r = mp.probe_video(
        {"id": "c", "path": str(p), "threads": 2, "vopts": VOPTS, "plain": True, "cache": None}
    )
    assert calls == [False, True, True, False]
    assert r["plain_decode_s"] == pytest.approx(1.8)
    assert r["export_decode_s"] == pytest.approx(2.2)
    assert r["export_overhead"] == pytest.approx(2.2 / 1.8 - 1.0)

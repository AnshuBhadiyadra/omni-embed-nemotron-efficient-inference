import pytest

from scripts.codec_profile import (
    gop_stats,
    keyframe_patch_share,
    parse_stream,
    pict_counts,
)


def test_parse_stream():
    d = parse_stream(
        "stream|codec_name=h264|profile=High|pix_fmt=yuv420p|has_b_frames=2|avg_frame_rate=30/1"
        "|color_space=bt709|color_range=tv"
    )
    assert d == {
        "codec_name": "h264",
        "profile": "High",
        "pix_fmt": "yuv420p",
        "has_b_frames": 2,
        "avg_frame_rate": 30.0,
        "color_space": "bt709",
        "color_range": "tv",
    }


def test_parse_stream_ntsc_and_zero_rate():
    assert parse_stream("stream|avg_frame_rate=30000/1001")["avg_frame_rate"] == pytest.approx(
        29.97, abs=1e-2
    )
    assert parse_stream("stream|avg_frame_rate=0/0")["avg_frame_rate"] is None


def test_gop_stats():
    assert gop_stats(["K_", "__", "__", "K_", "__"]) == {
        "frames": 5,
        "keyframes": 2,
        "gop_mean": 2.5,
        "gop_max": 3,
    }


def test_gop_stats_strips_trailing_csv_and_no_keyframe():
    g = gop_stats(["K__,", "___,"])
    assert g["keyframes"] == 1 and g["frames"] == 2
    assert gop_stats(["__", "__"])["gop_max"] is None


def test_pict_counts():
    assert pict_counts(["I", "P", "B", "P", ""]) == {"I": 1, "P": 2, "B": 1}


def test_keyframe_patch_share():
    # keyframes at frames 0 and 6; sampled frames 0,2,4,6,8,9; patches of 2 samples:
    # patch 0 = samples (0, 2): interval [0, 2] contains key 0
    # patch 1 = samples (4, 6): interval (2, 6] contains key 6
    # patch 2 = samples (8, 9): interval (6, 9] no key
    share = keyframe_patch_share([0, 6], [0, 2, 4, 6, 8, 9], temporal_patch_size=2)
    assert share == pytest.approx(2 / 3)


def test_flags_in_pts_order_handles_b_frame_reorder_and_na():
    from scripts.codec_profile import flags_in_pts_order

    # decode order I P B B (pts 0, 3, 1, 2); a packet without pts is dropped
    lines = ["0,K__", "3,__D", "1,___", "2,___", "N/A,___", ""]
    assert flags_in_pts_order(lines) == ["K__", "___", "___", "__D"]

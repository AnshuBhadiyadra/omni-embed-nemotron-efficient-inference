"""`fast.prune` config validation (`optimized_fast._prune_cfg`), no model needed."""

from __future__ import annotations

import pytest

from omni_embed_fastpath.pipelines.optimized_fast import _prune_cfg, _resolve_keep

VIDEO = {"fps": 2, "min_pixels": 6272, "max_pixels": 50176}


def _fast(**prune):
    return {
        "lean": True,
        "prune": {"signal": "pixel", "placement": "pre", "match_fps": 1.0, **prune},
    }


def test_absent_is_none():
    assert _prune_cfg({}, VIDEO) is None
    assert _prune_cfg({"prune": None}, VIDEO) is None


def test_defaults_filled():
    cfg = _prune_cfg(_fast(), VIDEO)
    assert cfg == {
        "signal": "pixel",
        "placement": "pre",
        "match_fps": 1.0,
        "length_alpha": 0.0,
        "mv_cache": "results/_cache/mv",
        "seed": 0,
        "fps_in": 2.0,
    }


def test_valid_variants():
    assert _prune_cfg(_fast(signal="embed", placement="post"), VIDEO)["signal"] == "embed"
    assert _prune_cfg(_fast(signal="mv", mv_cache="x/y"), VIDEO)["mv_cache"] == "x/y"
    assert _prune_cfg(_fast(signal="random", length_alpha=0.5, seed=3), VIDEO)["seed"] == 3
    assert _prune_cfg(_fast(match_fps=2), VIDEO)["match_fps"] == 2.0


@pytest.mark.parametrize(
    "prune, video, match",
    [
        ({"signal": "optical_flow"}, VIDEO, "signal"),
        ({"placement": "mid"}, VIDEO, "placement"),
        ({"signal": "embed", "placement": "pre"}, VIDEO, "embed"),
        ({"match_fps": None}, VIDEO, "match_fps"),
        ({"match_fps": 0}, VIDEO, "match_fps"),
        ({"match_fps": 3.0}, VIDEO, "match_fps"),
        ({"signal": "mv"}, {**VIDEO, "fps": 1}, "fps 2"),
        ({"length_alpha": -0.1}, VIDEO, "length_alpha"),
        ({"bogus": 1}, VIDEO, "bogus"),
    ],
)
def test_prune_config_validation(prune, video, match):
    with pytest.raises(ValueError, match=match):
        _prune_cfg(_fast(**prune), video)


def test_missing_match_fps():
    fast = _fast()
    del fast["prune"]["match_fps"]
    with pytest.raises(ValueError, match="match_fps"):
        _prune_cfg(fast, VIDEO)


def test_input_fps_default_is_two():
    # unset video.fps samples at qwen_omni_utils' FPS = 2.0 (gpu_pre.read_frames / sample_indices)
    assert _prune_cfg(_fast(signal="mv"), {})["fps_in"] == 2.0
    with pytest.raises(ValueError, match="match_fps"):
        _prune_cfg(_fast(match_fps=2.5), {})


CFG = {"match_fps": 1.0, "fps_in": 2.0}


def test_resolve_keep_prediction_holds():
    entry = {"keep": 0.5, "grid": (10, 5, 11), "goal": 275.0}
    assert _resolve_keep(entry, (10, 5, 11), CFG) == (0.5, None)


def test_resolve_keep_grid_mismatch_uses_token_goal():
    entry = {"keep": 0.5, "grid": (10, 5, 11), "goal": 275.0}
    keep, how = _resolve_keep(entry, (10, 6, 10), CFG)
    assert keep == 275.0 / 600 and how == "token goal"
    keep, _ = _resolve_keep({**entry, "goal": 900.0}, (10, 6, 10), CFG)
    assert keep == 1.0  # capped


def test_resolve_keep_unresolved_uses_fps_ratio():
    entry = {"keep": None, "grid": None, "goal": None}
    assert _resolve_keep(entry, (7, 5, 11), CFG) == (0.5, "fps ratio")

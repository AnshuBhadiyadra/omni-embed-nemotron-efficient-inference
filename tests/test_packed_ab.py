import pytest

from scripts.packed_ab import round_order, summarize_gains


def test_round_order_alternates():
    assert [round_order(r) for r in range(4)] == [
        ("separate", "packed"),
        ("packed", "separate"),
        ("separate", "packed"),
        ("packed", "separate"),
    ]


def test_summarize_gains_paired():
    # gain per round = 1 - packed / sum(separate)
    rounds = [{"separate_ms": 10.0, "packed_ms": p} for p in (9.0, 9.5, 10.5, 9.0, 8.0)]
    s = summarize_gains(rounds)
    assert s["n_rounds"] == 5
    assert s["gain_median"] == pytest.approx(0.10)
    assert s["share_rounds_packed_faster"] == pytest.approx(0.8)
    assert s["gain_p10"] <= s["gain_median"] <= s["gain_p90"]


def test_summarize_gains_empty():
    s = summarize_gains([])
    assert s["n_rounds"] == 0 and s["gain_median"] is None

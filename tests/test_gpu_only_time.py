import pytest

from scripts.gpu_only_time import summarize


def test_summarize_window_and_reasons():
    samples = [
        (0.0, 2520, 300.0, 0x0),
        (1.0, 2100, 350.0, 0x4),
        (2.0, 1800, 349.0, 0x0),
        (3.0, 2520, 200.0, 0x0),
    ]
    s = summarize(samples, 0.5, 2.5)
    assert s["sm_mhz_mean"] == pytest.approx(1950)
    assert s["sm_mhz_min"] == 1800
    assert s["power_w_mean"] == pytest.approx(349.5)
    assert s["power_w_max"] == pytest.approx(350.0)
    assert s["throttle_reasons"] == ["sw_power_cap"]


def test_summarize_idle_bit_ignored_and_reasons_sorted():
    samples = [(0.0, 2000, 100.0, 0x1 | 0x40), (0.1, 2000, 100.0, 0x8)]
    s = summarize(samples, 0.0, 1.0)
    assert s["throttle_reasons"] == ["hw_slowdown", "hw_thermal_slowdown"]


def test_summarize_empty_window():
    s = summarize([(0.0, 2520, 300.0, 0)], 1.0, 2.0)
    assert all(v is None for v in s.values())
    assert set(s) == {
        "sm_mhz_mean",
        "sm_mhz_min",
        "power_w_mean",
        "power_w_max",
        "throttle_reasons",
    }


def test_sampler_start_stop_with_fake_nvml(monkeypatch):
    # Smoke job 73647: Thread.join() called the shadowed _stop attribute ("'Event' object is not callable").
    import sys
    import types

    fake = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: "h",
        nvmlDeviceGetCurrentClocksEventReasons=lambda h: 0x4,
        NVML_CLOCK_SM=0,
        nvmlDeviceGetClockInfo=lambda h, c: 2520,
        nvmlDeviceGetPowerUsage=lambda h: 300000,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    from scripts.gpu_only_time import NvmlSampler

    s = NvmlSampler(interval_s=0.001)
    s.start()
    s.stop()
    assert not s.is_alive()
    assert s.samples and s.samples[0][1:] == (2520, 300.0, 0x4)

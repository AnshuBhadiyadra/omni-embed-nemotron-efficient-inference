"""NVML energy measurement.

Primary: `nvmlDeviceGetTotalEnergyConsumption` (millijoules since driver load), differenced around the
timed region, per GPU. Fallback: sampled power (`nvmlDeviceGetPowerUsage`) integrated in a background
thread. `method` records which was used.
"""

from __future__ import annotations

import contextlib
import threading
import time

try:  # pynvml is a project dependency, but keep the harness importable without it
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None


class EnergyMeter:
    def __init__(self, device_ids: list[int], sample_interval_s: float = 0.05):
        self.device_ids = list(device_ids)
        self.sample_interval_s = sample_interval_s
        self.method = "unavailable"
        self._handles: dict[int, object] = {}
        self._start_mj: dict[int, int] = {}
        self._energy_j: dict[int, float] = {}
        self._samples_j: dict[int, float] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._elapsed = 0.0
        self._init()

    def _init(self) -> None:
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._handles = {i: pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.device_ids}
        except Exception:  # noqa: BLE001
            self._handles = {}
            return
        try:
            for h in self._handles.values():
                pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            self.method = "nvml_total_energy"
        except Exception:  # noqa: BLE001
            try:
                for h in self._handles.values():
                    pynvml.nvmlDeviceGetPowerUsage(h)
                self.method = "sampled_power"
            except Exception:  # noqa: BLE001
                self.method = "unavailable"

    def start(self) -> None:
        self._t0 = time.perf_counter()
        if self.method == "nvml_total_energy":
            self._start_mj = {i: pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for i, h in self._handles.items()}
        elif self.method == "sampled_power":
            self._samples_j = {i: 0.0 for i in self._handles}
            self._stop.clear()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def _sample(self) -> None:
        last = time.perf_counter()
        while not self._stop.wait(self.sample_interval_s):
            now = time.perf_counter()
            for i, h in self._handles.items():
                mw = pynvml.nvmlDeviceGetPowerUsage(h)
                self._samples_j[i] += mw / 1000.0 * (now - last)
            last = now

    def stop(self) -> dict:
        self._elapsed = time.perf_counter() - self._t0
        if self.method == "nvml_total_energy":
            self._energy_j = {
                i: (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - self._start_mj[i]) / 1000.0
                for i, h in self._handles.items()
            }
        elif self.method == "sampled_power" and self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._energy_j = dict(self._samples_j)
        else:
            self._energy_j = {}
        return self.result()

    def result(self) -> dict:
        return {
            "method": self.method,
            "per_gpu_j": {str(i): v for i, v in self._energy_j.items()},
            "total_j": sum(self._energy_j.values()) if self._energy_j else None,
            "elapsed_s": self._elapsed,
        }

    def clocks_and_power(self) -> dict:
        out: dict = {}
        if not self._handles:
            return out
        for i, h in self._handles.items():
            d: dict = {}
            for key, fn in (
                ("sm_clock_mhz", lambda h=h: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
                ("mem_clock_mhz", lambda h=h: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)),
                ("power_limit_w", lambda h=h: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0),
                ("power_draw_w", lambda h=h: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0),
            ):
                try:
                    d[key] = fn()
                except Exception:  # noqa: BLE001
                    d[key] = None
            out[str(i)] = d
        return out

    def close(self) -> None:
        if pynvml is not None and self._handles:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()

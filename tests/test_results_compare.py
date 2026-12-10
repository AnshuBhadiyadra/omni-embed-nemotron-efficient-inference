import datetime as dt

import pytest

from benchmark.compare import compare_runs
from benchmark.harness.results import SCHEMA_VERSION, RunWriter, load_run, make_run_id
from benchmark.harness.timing import summarize


def _metrics(run_id, pipeline="baseline", median=2.0, energy=100.0, cos=None, ndcg=0.5, plumbing=False):
    return {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "pipeline": pipeline, "suite": "s",
        "timing": {"e2e_s": {"median": median, "n": 3}},
        "throughput": {"videos_per_sec": 4 / median, "tokens_per_sec": 100 / median},
        "memory": {}, "energy": {"total_j": energy, "joules_per_video": energy / 4, "method": "nvml_total_energy"},
        "quality": {"cosine_vs_ref": cos, "retrieval": {"ndcg@10": ndcg, "recall@1": 0.4}},
        "tokens": {}, "workload": {"manifest_hash": "h", "modality": "video"},
        "flags": {"plumbing_only": plumbing},
    }


def test_run_id_unique_sortable():
    a = make_run_id("p", "s", "abc", dt.datetime(2026, 1, 1, 0, 0, 1, tzinfo=dt.UTC))
    b = make_run_id("p", "s", "abc", dt.datetime(2026, 1, 1, 0, 0, 2, tzinfo=dt.UTC))
    assert a < b and a != b


def test_writer_roundtrip_and_validation(tmp_path):
    w = RunWriter(tmp_path, "r1")
    w.write_config({"a": 1})
    w.write_env({"hostname": "h"})
    w.write_stages([(0, "llm", 0.5)])
    with pytest.raises(ValueError):
        w.write_metrics({"schema_version": SCHEMA_VERSION})  # missing keys
    w.write_metrics(_metrics("r1"))
    w.close()
    assert {p.name for p in (tmp_path / "r1").iterdir()} == {"config.yaml", "env.json", "metrics.json", "stages.csv", "log.txt"}
    assert load_run(tmp_path / "r1")["_env"]["hostname"] == "h"
    with pytest.raises(FileExistsError):
        RunWriter(tmp_path, "r1")


def test_compare_speedup_energy_and_quality_delta():
    base = _metrics("b", median=4.0, energy=200.0, ndcg=0.5)
    var = _metrics("v", pipeline="opt", median=2.0, energy=100.0, cos={"mean": 0.99}, ndcg=0.48)
    r = compare_runs(base, var)
    assert r["speedup_e2e"] == pytest.approx(2.0)
    assert r["energy_ratio_variant_over_baseline"] == pytest.approx(0.5)
    assert r["quality_delta"]["ndcg@10"] == pytest.approx(-0.02)
    assert not r["warnings"]


def test_compare_warns_without_correctness_gate_and_on_mismatch():
    base = _metrics("b")
    var = _metrics("v", pipeline="opt", plumbing=True)
    var["workload"]["manifest_hash"] = "other"
    w = " ".join(compare_runs(base, var)["warnings"])
    assert "NOT comparable" in w and "correctness-gate" in w and "plumbing-only" in w


def test_summarize_median_spread():
    s = summarize([1.0, 3.0, 2.0])
    assert s["n"] == 3 and s["median"] == 2.0 and s["min"] == 1.0 and s["max"] == 3.0
    assert summarize([5.0])["stdev"] == 0.0
    with pytest.raises(ValueError):
        summarize([])

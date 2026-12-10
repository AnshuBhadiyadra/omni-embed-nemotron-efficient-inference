import json
import sqlite3
import subprocess
import sys

import pytest

from scripts.nsys_breakdown import (
    Kernel,
    Launch,
    Range,
    attribute,
    classify,
    idle_gaps,
    load_sqlite,
)


def test_classify():
    assert classify("ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_tn") == "gemm"
    assert classify("void flash_fwd_kernel<Flash_fwd_kernel_traits<...>>") == "attention"
    assert classify("triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0") == "triton_fused"
    assert (
        classify(
            "void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda...>"
        )
        == "copy"
    )
    assert classify("void at::native::(anonymous namespace)::CatArrayBatchedCopy<...>") == "copy"
    assert (
        classify(
            "void at::native::vectorized_elementwise_kernel<4, at::native::MulFunctor<float>...>"
        )
        == "elementwise"
    )
    assert classify("void at::native::reduce_kernel<512, 1, ...>") == "reduce"
    assert classify("some_unknown_kernel") == "other"


def test_attribute_innermost_stage_and_unmatched():
    ranges = [Range("pass", 0, 1000, 1), Range("vit", 100, 400, 1), Range("llm", 500, 900, 1)]
    launches = [Launch(1, 150, 1), Launch(2, 600, 1), Launch(3, 950, 1)]
    kernels = [
        Kernel(1, 200, 260, "gemm_a"),
        Kernel(2, 700, 800, "flash_fwd_x"),
        Kernel(3, 990, 995, "k"),
    ]
    out = attribute(ranges, launches, kernels)
    assert out[("vit", "gemm")] == pytest.approx(60e-9)
    assert out[("llm", "attention")] == pytest.approx(100e-9)
    assert out[("(none)", "other")] == pytest.approx(5e-9)  # "pass" is not a shared stage name
    assert sum(out.values()) == pytest.approx(165e-9)  # nothing dropped


def test_attribute_nested_stages_and_other_thread():
    # preprocess nested inside vit on thread 1; a launch on thread 2 at the same time is not in vit
    ranges = [Range("vit", 0, 1000, 1), Range("preprocess", 100, 200, 1)]
    launches = [Launch(1, 150, 1), Launch(2, 150, 2), Launch(3, 500, 1)]
    kernels = [Kernel(1, 300, 310, "a"), Kernel(2, 300, 320, "b"), Kernel(3, 600, 640, "c")]
    out = attribute(ranges, launches, kernels)
    assert out[("preprocess", "other")] == pytest.approx(10e-9)
    assert out[("(none)", "other")] == pytest.approx(20e-9)
    assert out[("vit", "other")] == pytest.approx(40e-9)


def test_idle_gaps_union_not_sum():
    ks = [Kernel(1, 0, 10, "a"), Kernel(2, 5, 15, "b"), Kernel(3, 30, 40, "c")]  # overlap + gap
    g = idle_gaps({"vit": [ks]})["vit"]
    assert (g["span_s"], g["busy_s"], g["gap_s"]) == pytest.approx((40e-9, 25e-9, 15e-9))


def test_idle_gaps_per_instance():
    # two vit instances 1000 ns apart (an llm range between them): the gap between them is not counted
    g = idle_gaps({"vit": [[Kernel(1, 0, 10, "a")], [Kernel(2, 1000, 1010, "b")]]})["vit"]
    assert (g["span_s"], g["gap_s"]) == pytest.approx((20e-9, 0.0))


def _make_db(
    path, kernel_cols="start INTEGER, end INTEGER, correlationId INTEGER, demangledName INTEGER"
):
    con = sqlite3.connect(path)
    con.executescript(
        f"""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER,
                                  globalTid INTEGER, eventType INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER,
                                                  correlationId INTEGER, globalTid INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ({kernel_cols});
        INSERT INTO StringIds VALUES (1, 'vit'), (2, 'gemm_a');
        INSERT INTO NVTX_EVENTS VALUES (100, 400, NULL, 1, 7, 59);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (150, 160, 42, 7);
        """
    )
    if "demangledName" in kernel_cols:
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (200, 260, 42, 2)")
    con.commit()
    con.close()


def test_load_sqlite_roundtrip(tmp_path):
    db = tmp_path / "r.sqlite"
    _make_db(db)
    ranges, launches, kernels = load_sqlite(db)
    assert ranges[0].name == "vit" and kernels[0].name == "gemm_a"
    assert (ranges[0].start, ranges[0].end, ranges[0].tid) == (100, 400, 7)
    assert launches == [Launch(42, 150, 7)]
    assert (kernels[0].corr, kernels[0].start, kernels[0].end) == (42, 200, 260)


def test_load_sqlite_missing_column_exits_2(tmp_path, capsys):
    db = tmp_path / "r.sqlite"
    _make_db(db, kernel_cols="start INTEGER, end INTEGER, correlationId INTEGER, shortName INTEGER")
    with pytest.raises(SystemExit) as e:
        load_sqlite(db)
    assert e.value.code == 2
    assert "shortName" in capsys.readouterr().err  # prints the table's actual columns


def test_cli_writes_json(tmp_path):
    db = tmp_path / "r.sqlite"
    _make_db(db)
    out = tmp_path / "o.json"
    subprocess.run(
        [sys.executable, "scripts/nsys_breakdown.py", str(db), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    d = json.loads(out.read_text())
    vit = d["per_stage"]["vit"]
    assert vit["total_s"] == pytest.approx(60e-9)
    assert vit["by_class"]["gemm"] == pytest.approx(60e-9)
    assert vit["span_s"] == pytest.approx(60e-9) and vit["gap_s"] == pytest.approx(0.0)
    assert d["top_kernels"]["vit"][0][0] == "gemm_a"

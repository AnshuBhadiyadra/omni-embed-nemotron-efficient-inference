import json

import numpy as np
import pytest

from benchmark.harness.quality import (
    cosine_stats,
    paired_ci,
    per_query_ndcg10,
    ref_cache_key,
    retrieval_metrics,
)
from benchmark.run import save_embeddings


def test_cosine_identical_and_orthogonal():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    s = cosine_stats(a, a)
    assert s["mean"] == pytest.approx(1.0) and s["min"] == pytest.approx(1.0)
    s = cosine_stats(a, a[::-1])
    assert s["mean"] == pytest.approx(0.0, abs=1e-12)


def test_cosine_shape_mismatch_raises():
    with pytest.raises(ValueError):
        cosine_stats(np.ones((2, 3)), np.ones((3, 3)))


def test_retrieval_rank_and_ndcg():
    docs = np.eye(4)
    # query 0 -> exact doc 0 (rank 1); query 1 prefers doc 3 over its relevant doc 1 (rank 2)
    q = np.array([[1.0, 0, 0, 0], [0, 0.5, 0, 1.0]])
    m = retrieval_metrics(q, docs, [0, 1], ks=(1, 5))
    assert m["recall@1"] == 0.5 and m["recall@5"] == 1.0
    assert m["ndcg@10"] == pytest.approx((1.0 + 1 / np.log2(3)) / 2)


def test_retrieval_miss_beyond_10_scores_zero_ndcg():
    n = 12
    docs = np.eye(n)
    q = np.zeros((1, n))
    q[0, :n - 1] = np.linspace(1, 0.5, n - 1)  # relevant doc (last) has the lowest score
    m = retrieval_metrics(q, docs, [n - 1], ks=(10,))
    assert m["recall@10"] == 0.0 and m["ndcg@10"] == 0.0


def test_ref_cache_key_depends_on_all_inputs():
    k = ref_cache_key("h", {"fps": 2}, "video")
    assert k == ref_cache_key("h", {"fps": 2}, "video")
    assert k != ref_cache_key("h2", {"fps": 2}, "video")
    assert k != ref_cache_key("h", {"fps": 1}, "video")
    assert k != ref_cache_key("h", {"fps": 2}, "audio")


def _fixture(n_docs=30, per_doc=3, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    docs = rng.normal(size=(n_docs, dim))
    rel = np.repeat(np.arange(n_docs), per_doc)
    q = docs[rel] + rng.normal(scale=1.5, size=(len(rel), dim))
    return q, docs, rel


def test_per_query_ndcg10_mean_matches_retrieval_metrics():
    q, docs, rel = _fixture()
    per_q = per_query_ndcg10(q, docs, rel.tolist())
    assert per_q.shape == (len(rel),)
    assert per_q.mean() == retrieval_metrics(q, docs, rel.tolist())["ndcg@10"]


def test_paired_ci_identical_is_zero():
    a = np.random.default_rng(1).random(40)
    groups = np.repeat(np.arange(8), 5)
    assert paired_ci(a, a, groups, n=200, seed=0) == (0.0, 0.0, 0.0)


def test_paired_ci_constant_shift():
    a = np.random.default_rng(1).random(40)
    groups = np.repeat(np.arange(8), 5)
    mean, lo, hi = paired_ci(a + 0.1, a, groups, n=200, seed=0)
    assert (mean, lo, hi) == pytest.approx((0.1, 0.1, 0.1))


def test_cluster_bootstrap_wider():
    rng = np.random.default_rng(2)
    n_docs = 60
    base1 = rng.random(n_docs)
    delta1 = rng.normal(scale=0.2, size=n_docs)  # one query per doc
    g1 = np.arange(n_docs)
    # duplicate each query 5x inside its document
    base5, delta5 = np.repeat(base1, 5), np.repeat(delta1, 5)
    g5 = np.repeat(g1, 5)
    _, lo1, hi1 = paired_ci(base5 + delta5, base5, g5, n=2000, seed=0)
    _, lo0, hi0 = paired_ci(base1 + delta1, base1, g1, n=2000, seed=0)
    assert (lo1, hi1) == pytest.approx((lo0, hi0))  # document-level CI unchanged
    # a per-query bootstrap (every query its own cluster) would be ~sqrt(5) narrower
    _, lq, hq = paired_ci(base5 + delta5, base5, np.arange(len(g5)), n=2000, seed=0)
    assert (hq - lq) < 0.7 * (hi1 - lo1)


def test_query_embeddings_saved(tmp_path):
    ids = ["a", "b", "c"]
    emb = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    qemb = np.random.default_rng(1).normal(size=(7, 4))
    save_embeddings(tmp_path, ids, emb, qemb)
    z = np.load(tmp_path / "embeddings.npz")
    assert [str(i) for i in z["ids"]] == ids and z["emb"].shape == (3, 4)
    qz = np.load(tmp_path / "query_embeddings.npz")
    assert qz["emb"].shape == (7, 4) and qz["emb"].dtype == np.float32
    other = tmp_path / "o"
    other.mkdir()
    save_embeddings(other, ids, emb)
    assert not (other / "query_embeddings.npz").exists()


def _make_run(d, ids, emb, qemb, video_tokens, harness_ndcg=None, drop_video=None):
    d.mkdir(parents=True)
    save_embeddings(d, ids, emb, qemb)
    per_video = [
        {"video_id": i, "text": 0, "audio": 0, "video": t} for i, t in zip(ids, video_tokens) if i != drop_video
    ]
    metrics = {"tokens": {"per_video": per_video}}
    if harness_ndcg is not None:
        metrics["quality"] = {"retrieval": {"ndcg@10": harness_ndcg}}
    (d / "metrics.json").write_text(json.dumps(metrics))


def _make_manifest(path, ids, rel_per_doc):
    rows = [{"video_id": i, "file": f"{i}.mp4", "duration_s": 1.0, "queries": [f"q{k}" for k in range(rel_per_doc)]} for i in ids]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_paired_bootstrap_cli_and_equal_tokens(tmp_path):
    from scripts.paired_bootstrap import main

    q, docs, _ = _fixture(n_docs=12, per_doc=3, dim=8)
    ids = [f"v{i}" for i in range(12)]
    manifest = tmp_path / "m.jsonl"
    _make_manifest(manifest, ids, 3)
    noisy = docs + np.random.default_rng(5).normal(scale=0.3, size=docs.shape)
    _make_run(tmp_path / "base", ids, docs.astype(np.float32), q, [100] * 12)
    _make_run(tmp_path / "same", ids, noisy.astype(np.float32), q, [100] * 12)
    _make_run(tmp_path / "pruned", ids, noisy.astype(np.float32), q, [50] * 12)
    out = tmp_path / "out.json"
    args = ["--base", str(tmp_path / "base"), "--manifest", str(manifest), "--n", "300", "--out", str(out)]
    assert main(args + ["--run", str(tmp_path / "same"), "--run", str(tmp_path / "pruned")]) == 0
    res = json.loads(out.read_text())
    r_same, r_pruned = res["runs"]
    assert r_same["video_token_ratio"] == 1.0 and r_pruned["video_token_ratio"] == 0.5
    assert r_same["ci"][0] <= r_same["delta_ndcg10"] <= r_same["ci"][1]
    assert {"mean", "p01", "min"} <= set(r_same["doc_cosine"])
    assert r_same["n_resamples"] == 300 and r_same["alpha"] == 0.05 and r_same["seed"] == 0
    # --equal-tokens: matching arm passes, pruned arm exits 1 listing the mismatching videos
    assert main(args + ["--run", str(tmp_path / "same"), "--equal-tokens"]) == 0
    assert main(args + ["--run", str(tmp_path / "pruned"), "--equal-tokens"]) == 1


def _cli_fixture(tmp_path, base_ndcg=None, run_ndcg=None, drop_video=None, run_has_queries=True):
    from scripts.paired_bootstrap import main

    q, docs, _ = _fixture(n_docs=12, per_doc=3, dim=8)
    ids = [f"v{i}" for i in range(12)]
    manifest = tmp_path / "m.jsonl"
    _make_manifest(manifest, ids, 3)
    noisy = (docs + np.random.default_rng(5).normal(scale=0.3, size=docs.shape)).astype(np.float32)
    rel = np.repeat(np.arange(12), 3).tolist()
    true_base = per_query_ndcg10(q.astype(np.float32), docs.astype(np.float32), rel).mean()
    true_run = per_query_ndcg10(q.astype(np.float32), noisy, rel).mean()
    _make_run(tmp_path / "base", ids, docs.astype(np.float32), q, [100] * 12, true_base if base_ndcg is None else base_ndcg)
    _make_run(
        tmp_path / "run",
        ids,
        noisy,
        q if run_has_queries else None,
        [100] * 12,
        true_run if run_ndcg is None else run_ndcg,
        drop_video=drop_video,
    )
    out = tmp_path / "out.json"
    args = ["--base", str(tmp_path / "base"), "--run", str(tmp_path / "run")]
    args += ["--manifest", str(manifest), "--n", "200", "--out", str(out)]
    return main, args, out, (true_base, true_run)


def test_bootstrap_reports_matching_harness_ndcg(tmp_path):
    main, args, out, (tb, tr) = _cli_fixture(tmp_path)
    assert main(args) == 0
    r = json.loads(out.read_text())["runs"][0]
    assert r["ndcg10_base_harness"] == pytest.approx(tb) and r["ndcg10_run_harness"] == pytest.approx(tr)
    assert r["ndcg10_run_own_queries"] == pytest.approx(tr)


def test_bootstrap_base_ndcg_mismatch_exits_1(tmp_path, capsys):
    main, args, out, (tb, _) = _cli_fixture(tmp_path, base_ndcg=0.5)
    assert abs(tb - 0.5) > 1e-4
    assert main(args) == 1
    assert "harness value 0.500000" in capsys.readouterr().err and not out.exists()


def test_bootstrap_run_ndcg_mismatch_exits_1(tmp_path, capsys):
    main, args, _out, _ = _cli_fixture(tmp_path, run_ndcg=0.123)
    assert main(args) == 1
    assert "differs from the harness value" in capsys.readouterr().err


def test_bootstrap_missing_video_in_tokens_exits_1(tmp_path, capsys):
    main, args, _out, _ = _cli_fixture(tmp_path, drop_video="v7")
    assert main(args + ["--equal-tokens"]) == 1
    assert "video v7 missing" in capsys.readouterr().err


def test_equal_tokens_lists_all_mismatches(tmp_path, capsys):
    from scripts.paired_bootstrap import main

    n = 25
    q, docs, _ = _fixture(n_docs=n, per_doc=2, dim=8)
    ids = [f"v{i}" for i in range(n)]
    manifest = tmp_path / "m.jsonl"
    _make_manifest(manifest, ids, 2)
    _make_run(tmp_path / "base", ids, docs.astype(np.float32), q, [100] * n)
    _make_run(tmp_path / "run", ids, docs.astype(np.float32), q, [100] * 2 + [99] * (n - 2))
    args = ["--base", str(tmp_path / "base"), "--run", str(tmp_path / "run"), "--manifest", str(manifest)]
    assert main(args + ["--n", "50", "--out", str(tmp_path / "o.json"), "--equal-tokens"]) == 1
    err = capsys.readouterr().err
    assert "23 videos" in err
    shown = [f"v{i} " for i in range(2, 22)]
    assert all(s in err for s in shown) and "v22 " not in err and "v1 " not in err


def _query_fixture(tmp_path, run_q_noise, run_has_queries=True):
    from scripts.paired_bootstrap import main

    q, docs, _ = _fixture(n_docs=12, per_doc=3, dim=8)
    ids = [f"v{i}" for i in range(12)]
    manifest = tmp_path / "m.jsonl"
    _make_manifest(manifest, ids, 3)
    rq = (q + np.random.default_rng(7).normal(scale=run_q_noise, size=q.shape)).astype(np.float32)
    _make_run(tmp_path / "base", ids, docs.astype(np.float32), q.astype(np.float32), [100] * 12)
    _make_run(tmp_path / "run", ids, docs.astype(np.float32), rq if run_has_queries else None, [100] * 12)
    out = tmp_path / "out.json"
    args = ["--base", str(tmp_path / "base"), "--run", str(tmp_path / "run"), "--manifest", str(manifest)]
    args += ["--n", "200", "--out", str(out)]
    return main, args, out, q.astype(np.float32), rq, docs.astype(np.float32)


def test_query_tol_default_rejects_and_records_measured_diff(tmp_path, capsys):
    main, args, out, q, rq, _ = _query_fixture(tmp_path, run_q_noise=0.01)
    diff = float(np.abs(rq.astype(np.float64) - q.astype(np.float64)).max())
    assert 1e-3 < diff < 0.1
    assert main(args) == 1
    assert "--query-tol" in capsys.readouterr().err and not out.exists()
    assert main(args + ["--query-tol", "0.1"]) == 0
    res = json.loads(out.read_text())
    assert res["query_tol"] == 0.1 and res["queries"] == "base"
    r = res["runs"][0]
    assert r["query_max_abs_diff"] == pytest.approx(diff) and r["queries"] == "base"
    # docs identical and scored with the BASE queries: zero delta
    assert r["delta_ndcg10"] == 0.0


def test_own_queries_scores_each_arm_with_its_own_queries(tmp_path):
    main, args, out, q, rq, docs = _query_fixture(tmp_path, run_q_noise=1.0)
    assert main(args) == 1  # far beyond the default tolerance
    assert main(args + ["--own-queries"]) == 0
    res = json.loads(out.read_text())
    r = res["runs"][0]
    assert res["queries"] == "own" and r["queries"] == "own" and r["query_max_abs_diff"] > 0.1
    rel = np.repeat(np.arange(12), 3).tolist()
    expect = per_query_ndcg10(rq, docs, rel).mean() - per_query_ndcg10(q, docs, rel).mean()
    assert r["delta_ndcg10"] == pytest.approx(expect, abs=1e-9)
    assert r["ndcg10_run"] == pytest.approx(per_query_ndcg10(rq, docs, rel).mean())


def test_own_queries_needs_run_query_embeddings(tmp_path, capsys):
    main, args, out, *_ = _query_fixture(tmp_path, run_q_noise=0.0, run_has_queries=False)
    assert main(args + ["--own-queries"]) == 1
    assert "--own-queries" in capsys.readouterr().err and not out.exists()

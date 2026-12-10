import json

import pytest

from benchmark.workloads import build_workload


def _manifest(tmp_path, rows):
    p = tmp_path / "m.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


ROWS = [
    {"video_id": "a", "duration_s": 30, "category": "x", "has_audio": True, "queries": ["qa1", "qa2"]},
    {"video_id": "b", "duration_s": 100, "category": "y", "has_audio": False, "queries": ["qb"]},
    {"video_id": "c", "duration_s": 700, "category": "x", "has_audio": True, "queries": []},
]


def test_duration_bucket_and_limit(tmp_path):
    m = _manifest(tmp_path, ROWS)
    wl = build_workload({"manifest": str(m), "duration_buckets": ["short", "xlong"]}, root=tmp_path)
    assert [r["video_id"] for r in wl.rows] == ["a", "c"]
    wl = build_workload({"manifest": str(m), "limit": 1}, root=tmp_path)
    assert len(wl.rows) == 1


def test_audio_modalities_drop_videos_without_audio(tmp_path):
    m = _manifest(tmp_path, ROWS)
    wl = build_workload({"manifest": str(m), "modality": "audio_video_separate"}, root=tmp_path)
    assert [r["video_id"] for r in wl.rows] == ["a", "c"]
    wl = build_workload({"manifest": str(m), "modality": "video"}, root=tmp_path)
    assert len(wl.rows) == 3


def test_batches_and_queries_map_to_rows(tmp_path):
    m = _manifest(tmp_path, ROWS)
    wl = build_workload({"manifest": str(m), "batch_size": 2}, root=tmp_path)
    assert [len(b) for b in wl.batches()] == [2, 1]
    qs, rel = wl.queries()
    assert qs == ["qa1", "qa2", "qb"] and rel == [0, 0, 1]


def test_hash_changes_with_manifest_and_empty_is_error(tmp_path):
    m = _manifest(tmp_path, ROWS)
    h1 = build_workload({"manifest": str(m)}, root=tmp_path).manifest_hash
    m.write_text(m.read_text() + json.dumps({"video_id": "d", "duration_s": 5}) + "\n")
    assert build_workload({"manifest": str(m)}, root=tmp_path).manifest_hash != h1
    with pytest.raises(ValueError):
        build_workload({"manifest": str(m), "categories": ["nope"]}, root=tmp_path)


def test_duplicate_ids_rejected(tmp_path):
    m = _manifest(tmp_path, [ROWS[0], ROWS[0]])
    with pytest.raises(ValueError):
        build_workload({"manifest": str(m)}, root=tmp_path)


def test_batch_size_all_means_one_batch(tmp_path):
    m = _manifest(tmp_path, ROWS)
    wl = build_workload({"manifest": str(m), "batch_size": "all"}, root=tmp_path)
    assert wl.batch_size == 3 and len(wl.batches()) == 1
    wl = build_workload({"manifest": str(m), "batch_size": 2}, root=tmp_path)
    assert [len(b) for b in wl.batches()] == [2, 1]

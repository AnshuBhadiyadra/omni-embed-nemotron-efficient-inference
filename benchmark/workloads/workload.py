"""Workloads derived from committed manifests (data_manifests/*.jsonl).

Manifest row (one JSON per line): video_id, file, category, duration_s, resolution, shard/row ref,
queries (list[str]), size_bytes, sha256, has_audio. See scripts/download_dataset.py.
Dataset files are read-only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from omni_embed_fastpath.pipelines.base import MediaItem, Modality

ROOT = Path(__file__).resolve().parents[2]
DURATION_BUCKETS = {  # seconds, [lo, hi)
    "short": (0.0, 60.0),
    "medium": (60.0, 300.0),
    "long": (300.0, 600.0),
    "xlong": (600.0, float("inf")),
}


def manifest_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate video_id in manifest")
    return rows


def _bucket_range(b) -> tuple[float, float]:
    if isinstance(b, str):
        return DURATION_BUCKETS[b]
    lo, hi = b
    return float(lo), float(hi)


@dataclass
class Workload:
    modality: Modality
    rows: list[dict]
    batch_size: int
    dataset_dir: Path
    manifest_hash: str

    def items(self) -> list[MediaItem]:
        return [
            MediaItem(
                video_id=r["video_id"],
                video_path=str(self.dataset_dir / r.get("file", f"{r['video_id']}.mp4")),
                duration_s=r.get("duration_s"),
            )
            for r in self.rows
        ]

    def batches(self) -> list[list[MediaItem]]:
        items = self.items()
        return [items[i : i + self.batch_size] for i in range(0, len(items), self.batch_size)]

    def queries(self) -> tuple[list[str], list[int]]:
        """Flattened (query text, index of relevant row in self.rows)."""
        qs: list[str] = []
        rel: list[int] = []
        for i, r in enumerate(self.rows):
            for q in r.get("queries", []):
                qs.append(q)
                rel.append(i)
        return qs, rel


def build_workload(cfg: dict, root: Path = ROOT) -> Workload:
    """cfg keys: manifest, modality, duration_buckets, categories, limit, batch_size, dataset_dir, sort."""
    mpath = Path(cfg["manifest"])
    mpath = mpath if mpath.is_absolute() else root / mpath
    rows = load_manifest(mpath)
    modality = Modality(cfg.get("modality", "video"))
    if cfg.get("duration_buckets"):
        ranges = [_bucket_range(b) for b in cfg["duration_buckets"]]
        rows = [r for r in rows if any(lo <= r["duration_s"] < hi for lo, hi in ranges)]
    if cfg.get("categories"):
        rows = [r for r in rows if r.get("category") in set(cfg["categories"])]
    if modality in (Modality.AUDIO, Modality.AUDIO_VIDEO_SEPARATE):
        rows = [r for r in rows if r.get("has_audio", True)]
    if cfg.get("sort") == "duration":
        rows = sorted(rows, key=lambda r: r["duration_s"])
    limit = cfg.get("limit")
    if limit:
        rows = rows[: int(limit)]
    if not rows:
        raise ValueError("workload is empty after filtering")
    ds = Path(cfg.get("dataset_dir", "dataset/dev"))
    ds = ds if ds.is_absolute() else root / ds
    bs = cfg.get("batch_size", 1)
    bs = len(rows) if bs in (None, 0, "all") else int(bs)  # "all": one encode_videos call per pass (overlap variants)
    return Workload(modality, rows, bs, ds, manifest_hash(mpath))

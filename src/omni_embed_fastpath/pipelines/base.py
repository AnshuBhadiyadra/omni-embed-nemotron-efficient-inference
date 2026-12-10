"""Pipeline interface + registry. Benchmarks depend only on this module.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from omni_embed_fastpath.instrument import SEARCH, StageRecorder


class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"  # visual stream only
    AUDIO_VIDEO_SEPARATE = "audio_video_separate"  # two streams, embedded separately


@dataclass
class MediaItem:
    """One document. Paths are absolute; data is read-only."""

    video_id: str
    video_path: str | None = None
    text: str | None = None
    duration_s: float | None = None


@dataclass
class EncodeOutput:
    """embeddings: torch.Tensor [B, D] float32, L2-normalized, rows in input order.

    For AUDIO_VIDEO_SEPARATE, `embeddings` is the stream-combined embedding (rule defined by the
    pipeline) and `stream_embeddings` holds the per-stream tensors.
    token_counts: one dict per item, e.g. {"text": n, "audio": n, "video": n} (tokens fed to the LLM).
    """

    embeddings: Any
    token_counts: list[dict[str, int]]
    stream_embeddings: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchOutput:
    scores: Any  # [Q, k]
    indices: Any  # [Q, k] positions into the indexed ids
    ids: list[list[str]]


class Pipeline(ABC):
    name: ClassVar[str]

    def __init__(self, config: dict, stages: StageRecorder):
        self.config = config
        self.stages = stages
        self._index = None
        self._index_ids: list[str] = []

    @abstractmethod
    def load(self) -> None:
        """Load model/weights (cold start; timed separately by the harness)."""

    @abstractmethod
    def encode_texts(self, texts: Sequence[str]) -> EncodeOutput: ...

    @abstractmethod
    def encode_videos(self, items: Sequence[MediaItem], modality: Modality) -> EncodeOutput: ...

    def build_index(self, embeddings, ids: Sequence[str]) -> None:
        """Default: exact brute-force index (a tensor). Variants may override (e.g. quantized)."""
        self._index = embeddings
        self._index_ids = list(ids)

    def search(self, queries, k: int) -> SearchOutput:
        import torch

        with self.stages.range(SEARCH):
            idx = self._index.to(queries.device) if self._index.device != queries.device else self._index
            scores = queries @ idx.T
            k = min(k, scores.shape[1])
            top = torch.topk(scores, k, dim=1)
        ids = [[self._index_ids[j] for j in row.tolist()] for row in top.indices]
        return SearchOutput(top.values, top.indices, ids)

    def run_stats(self) -> dict:
        """Extra facts about the run for metrics.json `pipeline_stats` (read before shutdown); {} = none."""
        return {}

    def shutdown(self) -> None:
        """Release resources."""

    @property
    def device_ids(self) -> list[int]:
        return list(self.config.get("gpus", {}).get("ids", [0]))

    @property
    def world_size(self) -> int:
        return len(self.device_ids)


_REGISTRY: dict[str, type[Pipeline]] = {}


def register(name: str) -> Callable[[type[Pipeline]], type[Pipeline]]:
    def deco(cls: type[Pipeline]) -> type[Pipeline]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"pipeline {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_pipeline(name: str) -> type[Pipeline]:
    import omni_embed_fastpath.pipelines  # noqa: F401  (triggers registration imports)

    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown pipeline {name!r}; registered: {sorted(_REGISTRY)}") from None


def list_pipelines() -> list[str]:
    import omni_embed_fastpath.pipelines  # noqa: F401

    return sorted(_REGISTRY)

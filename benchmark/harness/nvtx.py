"""Shared NVTX names; re-exported from omni_embed_fastpath.instrument so there is one source of truth."""

from omni_embed_fastpath.instrument import (  # noqa: F401
    AUDIO_ENC,
    DECODE,
    LLM,
    POOL,
    PREPROCESS,
    SEARCH,
    STAGE_NAMES,
    TRANSFER,
    VIT,
    StageRecorder,
)

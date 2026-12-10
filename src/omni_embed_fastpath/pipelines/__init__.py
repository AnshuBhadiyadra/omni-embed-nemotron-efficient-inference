"""Importing this package registers all pipeline variants. Add new variants below."""

from omni_embed_fastpath.pipelines import (
    baseline,  # noqa: F401
    budget,  # noqa: F401
    optimized_fast,  # noqa: F401
)
from omni_embed_fastpath.pipelines.base import (  # noqa: F401
    EncodeOutput,
    MediaItem,
    Modality,
    Pipeline,
    SearchOutput,
    get_pipeline,
    list_pipelines,
    register,
)

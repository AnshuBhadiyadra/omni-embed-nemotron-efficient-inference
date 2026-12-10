"""`budget`: baseline model + per-video token budgeting via video sampling/resolution overrides.

Pipeline args (`pipeline_args.budget`): any of `fps`, `min_pixels`, `max_pixels` replace the corresponding
`video` settings used by the baseline. Everything else is inherited unchanged. The benchmark config's own
`video:` section stays equal to the baseline's so the correctness gate compares against the baseline
reference embeddings (quality cost of the lower token count shows up as cosine / Recall / NDCG deltas).
"""

from __future__ import annotations

from omni_embed_fastpath.pipelines.base import register
from omni_embed_fastpath.pipelines.baseline import BaselinePipeline


@register("budget")
class BudgetPipeline(BaselinePipeline):
    def load(self) -> None:
        video = dict(self.config.get("video", {}))
        video.update(self.config.get("budget", {}))
        self.config["video"] = video
        super().load()

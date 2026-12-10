"""`baseline`: single-GPU reference pipeline, following the model card's Transformers recipe.

FROZEN as `baseline-v1`: bug fixes only, so every speedup is measured against the same reference.

Stage ranges (shared NVTX names): decode (qwen_omni_utils.process_mm_info), preprocess (processor),
transfer (H2D), vit / audio_enc / llm (forward hooks on the Thinker sub-modules), pool.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path

from omni_embed_fastpath.instrument import AUDIO_ENC, DECODE, LLM, POOL, PREPROCESS, TRANSFER, VIT
from omni_embed_fastpath.pipelines.base import EncodeOutput, MediaItem, Modality, Pipeline, register

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = ROOT / "omni-embed-nemotron-3b"
IMAGE_TOKEN, AUDIO_TOKEN, VIDEO_TOKEN = 151655, 151646, 151656  # config.json *_token_index
AUDIO_SR = 16000


def _decode_audio(path: str):
    """Decode the audio track to mono float32 @16 kHz with ffmpeg (deterministic; avoids librosa/soundfile
    not reading mp4 containers). Raises if the file has no audio."""
    import subprocess

    import numpy as np

    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", str(AUDIO_SR), "-"],
                       capture_output=True, check=False)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"no decodable audio in {path}: {r.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


QUERY_PREFIX = "query: "  # config_sentence_transformers.json prompts
DOC_PREFIX = "passage: "


@register("baseline")
class BaselinePipeline(Pipeline):
    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        a = self.config
        model_dir = str(a.get("model_dir", DEFAULT_MODEL_DIR))
        self.device = torch.device(f"cuda:{self.device_ids[0]}")
        dtype = getattr(torch, a.get("dtype", "bfloat16"))
        self.model = AutoModel.from_pretrained(
            model_dir, torch_dtype=dtype, attn_implementation=a.get("attn_implementation", "sdpa"), trust_remote_code=True
        ).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        self._install_stage_hooks()

    # -- stage hooks: wrap sub-module forwards in shared NVTX/timing ranges
    def _install_stage_hooks(self) -> None:
        stacks: dict[str, list] = {}

        def pre(name):
            def f(_m, _args, *_kw):
                cm = self.stages.range(name)
                cm.__enter__()
                stacks.setdefault(name, []).append(cm)
            return f

        def post(name):
            def f(_m, _args, *_rest):
                stacks[name].pop().__exit__(None, None, None)
            return f

        m = self.model
        for attr, name in (("visual", VIT), ("audio_tower", AUDIO_ENC), ("model", LLM)):
            mod = getattr(m, attr, None)
            if mod is None:
                continue
            mod.register_forward_pre_hook(pre(name))
            mod.register_forward_hook(post(name))

    def _vopts(self) -> dict:
        v = self.config.get("video", {})
        return {
            "min_pixels": v.get("min_pixels", 32 * 14 * 14),
            "max_pixels": v.get("max_pixels", 64 * 28 * 28),
            "use_audio_in_video": False,
        }

    def _embed_docs(self, docs: list[dict]):
        import torch
        import torch.nn.functional as F
        from qwen_omni_utils import process_mm_info

        docs = [[d] for d in docs]  # one conversation per document (a flat list would be ONE multi-message conversation)
        with self.stages.range(DECODE):
            texts = self.processor.apply_chat_template(docs, add_generation_prompt=False, tokenize=False)
            audio, images, videos = process_mm_info(docs, use_audio_in_video=False)
        with self.stages.range(PREPROCESS):
            batch = self.processor(
                text=texts, images=images, videos=videos, audio=audio, return_tensors="pt",
                text_kwargs={"truncation": True, "padding": True, "max_length": 204800},
                videos_kwargs=self._vopts(),
                audio_kwargs={"max_length": self.config.get("audio", {}).get("max_length", 2048000)},
            )
        with self.stages.range(TRANSFER):
            batch = {k: v.to(self.device) for k, v in batch.items()}
        ids, mask = batch["input_ids"], batch["attention_mask"]
        counts = []
        for i in range(ids.shape[0]):
            row = ids[i][mask[i].bool()]
            v, a, im = (int((row == t).sum()) for t in (VIDEO_TOKEN, AUDIO_TOKEN, IMAGE_TOKEN))
            counts.append({"text": int(row.numel()) - v - a - im, "audio": a, "video": v + im})
        with torch.inference_mode():
            hs = self.model(**batch, output_hidden_states=True).hidden_states[-1]
            with self.stages.range(POOL):
                m = mask[..., None].bool()
                emb = hs.masked_fill(~m, 0.0).sum(dim=1) / mask.sum(dim=1)[..., None]
                emb = F.normalize(emb.float(), dim=-1)
        return emb, counts

    def encode_texts(self, texts: Sequence[str]) -> EncodeOutput:
        docs = [{"role": "user", "content": [{"type": "text", "text": QUERY_PREFIX + t}]} for t in texts]
        emb, counts = self._embed_docs(docs)
        return EncodeOutput(emb, counts)

    def _media_docs(self, items: Sequence[MediaItem], kind: str) -> list[dict]:
        fps = self.config.get("video", {}).get("fps")
        out = []
        for it in items:
            if kind == "audio":
                with self.stages.range(DECODE):
                    src = _decode_audio(it.video_path)
            else:
                src = it.video_path
            el = {"type": kind, kind: src}
            if kind == "video" and fps:
                el["fps"] = fps
            content = [el]
            if it.text:
                content.insert(0, {"type": "text", "text": DOC_PREFIX + it.text})
            out.append({"role": "user", "content": content})
        return out

    def encode_videos(self, items: Sequence[MediaItem], modality: Modality) -> EncodeOutput:
        import torch.nn.functional as F

        if modality == Modality.TEXT:
            return self.encode_texts([i.text or "" for i in items])
        if modality == Modality.VIDEO:
            emb, counts = self._embed_docs(self._media_docs(items, "video"))
            return EncodeOutput(emb, counts)
        if modality == Modality.AUDIO:
            emb, counts = self._embed_docs(self._media_docs(items, "audio"))
            return EncodeOutput(emb, counts)
        # audio+video "separately": two independent streams; combined = normalize(mean) (equivalent to
        # averaging the two cosine scores before renormalization). Combination rule: UNVERIFIED vs paper.
        ve, vc = self._embed_docs(self._media_docs(items, "video"))
        ae, ac = self._embed_docs(self._media_docs(items, "audio"))
        comb = F.normalize(ve + ae, dim=-1)
        counts = [{"text": v["text"] + a["text"], "audio": a["audio"], "video": v["video"]} for v, a in zip(vc, ac)]
        return EncodeOutput(comb, counts, {"video": ve, "audio": ae})

    def shutdown(self) -> None:
        import torch

        with contextlib.suppress(AttributeError):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

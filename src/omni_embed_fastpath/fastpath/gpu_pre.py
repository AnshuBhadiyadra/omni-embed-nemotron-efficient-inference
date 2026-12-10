"""GPU video preprocessing for the `fast` pipeline (`fast.gpu_preprocess: true`).

Baseline path (CPU): torchcodec decodes the sampled frames to uint8 (T, 3, H0, W0); qwen_omni_utils resizes them
with torchvision bicubic+antialias to its own default pixel bounds and converts to float32; the HF video
processor resizes again to `min_pixels/max_pixels` (bicubic+antialias on float), rescales/normalizes and
patchifies into `pixel_values_videos`. Together ~50 % of the baseline's stage time, all on CPU.

Here the workers only decode (uint8 frames) and build the text side; the main process ships the uint8 frames to
the GPU and runs the same two resizes, the same HF `rescale_and_normalize` and the same HF `patchify` there.
Differences from the baseline are floating-point-level only (torchvision's uint8 CPU resize kernel is fixed
point; here the first resize is computed in float and rounded to uint8 levels to mimic it).

Text side: `video_grid_thw` is computed from the frame count and the two target sizes, and the processor's own
`replace_multimodal_special_tokens` + tokenizer build `input_ids` / `attention_mask`; `tests/test_gpu_pre.py`
and `scripts/check_gpu_pre.py` compare every batch key against the HF processor.

Keep top-level imports light: `worker_prepare` runs in spawned workers.
"""

from __future__ import annotations

import time

_CHUNK = 64  # frames per GPU resize chunk (bounds the float32 intermediate)
_SECONDS_PER_CHUNK = 2.0  # Qwen2_5OmniProcessorKwargs defaults (unused with use_audio_in_video=False)
_POSITION_ID_PER_SECONDS = 25


def first_resize_hw(nframes: int, height: int, width: int) -> tuple[int, int]:
    """Target size of qwen_omni_utils.fetch_video's own resize for an element without min/max pixels."""
    from qwen_omni_utils.v2_5 import vision_process as vp

    factor = 14 * vp.SPATIAL_MERGE_SIZE
    min_pixels = vp.VIDEO_MIN_TOKEN_NUM * factor * factor
    max_frame = vp.VIDEO_MAX_TOKEN_NUM * factor * factor
    total_pixels = vp.MODEL_SEQ_LEN * factor * factor * 0.9
    max_pixels = max(min(max_frame, total_pixels / nframes * vp.FRAME_FACTOR), int(min_pixels * 1.05))
    return vp.smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)


def second_resize_hw(height: int, width: int, vopts: dict, factor: int = 28) -> tuple[int, int]:
    """Target size of the HF video processor's resize (cap_pixels_per_frame off, as in the baseline)."""
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import smart_resize

    return smart_resize(
        height,
        width,
        factor=factor,
        min_pixels=vopts["min_pixels"],
        max_pixels=vopts["max_pixels"],
    )


def video_meta(path: str) -> tuple[float, int, int, int]:
    """(average fps, frame count, height, width) from container metadata (torchcodec, one open)."""
    from torchcodec.decoders import VideoDecoder

    m = VideoDecoder(path, num_ffmpeg_threads=1).metadata
    return m.average_fps, m.num_frames, m.height, m.width


def sample_indices(path: str, fps: float = 2.0) -> list[int]:
    """Frame indices the benchmark samples (qwen_omni_utils: smart_nframes + linspace), from container metadata."""
    vfps, total, _h, _w = video_meta(path)
    return indices_from_meta(path, vfps, total, fps)


def indices_from_meta(path: str, vfps: float, total: int, fps: float) -> list[int]:
    """`sample_indices` given the container's average fps and frame count (qwen_omni_utils torchcodec reader)."""
    import torch
    from qwen_omni_utils.v2_5 import vision_process as vp

    ele = {"video": path, "fps": fps}
    start, end, total = vp.calculate_video_frame_range(ele, total, vfps)
    n = vp.smart_nframes(ele, total_frames=total, video_fps=vfps)
    return torch.linspace(start, end, n).round().long().tolist()


def read_frames_nvdec(spec: dict, device):
    """NVDEC decode (needs the CUDA build of torchcodec): sampled frames as uint8 (T, 3, H0, W0) ON `device`.

    Lossy vs `read_frames` (colour conversion ~0.6 levels).
    """
    import torch
    from torchcodec.decoders import VideoDecoder

    idx = sample_indices(spec["video_path"], spec.get("fps") or 2.0)
    dec = VideoDecoder(spec["video_path"], device=device)
    frames = dec.get_frames_at(indices=idx).data
    torch.cuda.current_stream(device).synchronize()
    return frames


def read_frames(spec: dict, nvdec_device=None):
    """Worker `decode` stage: sampled frames as uint8 (T, 3, H0, W0), same sampling as qwen_omni_utils.

    nvdec_device: decode on that CUDA device with NVDEC instead (lossy, frames returned on the device).
    """
    if nvdec_device is not None:
        return read_frames_nvdec(spec, nvdec_device)
    from qwen_omni_utils.v2_5 import vision_process as vp

    ele = {"type": "video", "video": spec["video_path"]}
    if spec.get("fps"):
        ele["fps"] = spec["fps"]
    try:
        video, _meta, _fps = vp.VIDEO_READER_BACKENDS[vp.get_video_reader_backend()](ele)
    except Exception:  # noqa: BLE001  fetch_video falls back to torchvision on any reader error
        video, _meta, _fps = vp.VIDEO_READER_BACKENDS["torchvision"](ele)
    return video


def text_inputs(nframes: int, height0: int, width0: int, spec: dict, proc) -> tuple[dict, list[dict]]:
    """Worker `preprocess` stage: chat template, token expansion from the grid, tokenizer; token counts."""
    import torch

    from omni_embed_fastpath.fastpath.prefetch import build_doc
    from omni_embed_fastpath.pipelines.baseline import AUDIO_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN

    h1, w1 = first_resize_hw(nframes, height0, width0)
    h2, w2 = second_resize_hw(h1, w1, spec["vopts"])
    vproc = proc.video_processor
    tps = vproc.temporal_patch_size
    grid = torch.tensor([[-(-nframes // tps), h2 // vproc.patch_size, w2 // vproc.patch_size]])
    texts = proc.apply_chat_template([[build_doc(spec)]], add_generation_prompt=False, tokenize=False)
    texts = proc.replace_multimodal_special_tokens(
        texts,
        iter([]),
        iter([]),
        iter(grid),
        video_second_per_grid=iter([tps / 2.0]),  # processor default fps = 2.0
        use_audio_in_video=False,
        position_id_per_seconds=_POSITION_ID_PER_SECONDS,
        seconds_per_chunk=_SECONDS_PER_CHUNK,
    )
    enc = proc.tokenizer(texts, truncation=True, padding=True, max_length=204800, return_tensors="pt")
    batch = {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "video_grid_thw": grid,
        "video_second_per_grid": torch.tensor([tps / 2.0]),
    }
    ids, mask = batch["input_ids"], batch["attention_mask"]
    counts = []
    for i in range(ids.shape[0]):
        row = ids[i][mask[i].bool()]
        v, a, im = (int((row == t).sum()) for t in (VIDEO_TOKEN, AUDIO_TOKEN, IMAGE_TOKEN))
        counts.append({"text": int(row.numel()) - v - a - im, "audio": a, "video": v + im})
    return batch, counts


def worker_prepare(spec: dict, proc) -> dict:
    """decode (uint8 frames) + text side for one video spec. Pixels are produced later by `gpu_pixels`."""
    t0 = time.perf_counter()
    frames = read_frames(spec, spec.get("nvdec_device"))
    t1 = time.perf_counter()
    batch, counts = text_inputs(frames.shape[0], frames.shape[2], frames.shape[3], spec, proc)
    batch["frames_u8"] = frames
    t2 = time.perf_counter()
    return {"batch": batch, "counts": counts, "decode_s": t1 - t0, "preprocess_s": t2 - t1}


def gpu_pixels(frames_u8, video_processor, vopts: dict):
    """uint8 (T, 3, H0, W0) on the target device -> `pixel_values_videos` (seq, patch_dim) float32.

    Mirrors qwen_omni_utils (resize 1, round to uint8 levels, float) then the HF processor (resize 2 on float,
    fused rescale+normalize, patchify) with the HF processor's own `rescale_and_normalize` / `patchify`.
    """
    import torch
    import torch.nn.functional as F

    nframes, _, h0, w0 = frames_u8.shape
    h1, w1 = first_resize_hw(nframes, h0, w0)
    h2, w2 = second_resize_hw(h1, w1, vopts)
    out = []
    for s in range(0, nframes, _CHUNK):
        x = frames_u8[s : s + _CHUNK].float()
        x = F.interpolate(x, size=(h1, w1), mode="bicubic", align_corners=False, antialias=True)
        x = x.round_().clamp_(0, 255)
        if (h2, w2) != (h1, w1):
            x = F.interpolate(x, size=(h2, w2), mode="bicubic", align_corners=False, antialias=True)
        out.append(x)
    video = torch.cat(out)[None]  # (1, T, 3, h2, w2)
    del out
    vp = video_processor
    video = vp.rescale_and_normalize(video, True, vp.rescale_factor, True, vp.image_mean, vp.image_std)
    patches, _gt, _gh, _gw = vp.patchify(
        video,
        patch_size=vp.patch_size,
        merge_size=vp.merge_size,
        temporal_patch_size=vp.temporal_patch_size,
    )
    return patches[0]

# Making video retrieval 4x faster without changing the answers

Video embedding models turn hours of footage into vectors you can search. The cost is compute: encoding 916 videos with [`nvidia/omni-embed-nemotron-3b`](https://huggingface.co/nvidia/omni-embed-nemotron-3b) takes 98 minutes on a single NVIDIA L40S using the model card recipe. We rearranged how the same math runs (overlapping CPU decode with GPU work, moving preprocessing to the GPU, fusing kernels, packing projections) and brought that down to 24 minutes. The embeddings are the same: per-video cosine similarity to the card recipe's embeddings averages 0.9998, with a minimum of 0.9987. Retrieval quality, measured by NDCG@10 over 4567 text queries, does not change.

The code, configs and every result file are in [the repository]({{repo_url}}). This is independent work; NVIDIA was not involved.

## The model and the setup

omni-embed-nemotron-3b is an omni-modal embedding model. A vision transformer (ViT) encodes video frames into tokens; a 36-layer language model (LLM) turns those tokens into one embedding by mean pooling. Text queries go through the same LLM. Retrieval is cosine similarity between the query embedding and the video embeddings.

We benchmarked on a 916-video subset of [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) with 4567 text queries, video only, sampled at the model card's 2 frames per second: 12.4 million video tokens in total. The baseline is the model card recipe: Hugging Face Transformers with FlashAttention-2 and the card's settings. Each pipeline gets one warm-up pass and three timed passes over all videos; we report the median. Energy is total GPU energy from NVML over the timed passes.

## Results

We built two pipelines. The *exact final* must reproduce the card recipe's embeddings within a gate we fixed before measuring: per-video cosine with a mean and 1st percentile of at least 0.999, and a minimum of at least 0.998. The *lossy final* changes the arithmetic itself and is judged on retrieval quality instead.

| Pipeline | Videos/s | Speedup | Peak GPU memory | Energy per video | NDCG@10 |
|---|---|---|---|---|---|
| Model card recipe | 0.156 | 1.00x | 27.3 GiB | 1192 J | 0.5740 |
| Exact final | 0.625 | 4.01x | 11.5 GiB | 530 J | 0.5750 |
| Lossy final | 0.766 | 4.92x | 13.9 GiB | 426 J | 0.5750 |

A full pass over the 916 videos takes 5881 s with the card recipe, 1465 s with the exact final and 1195 s with the lossy final. The card recipe's pass time varied by 186 s between runs (3.2%). The exact final uses 0.45x the energy per video; the lossy final uses 0.36x. Raw numbers: [card recipe]({{repo_url}}/blob/main/results/20261127-074614-baseline-single_gpu_baseline-c5a2254/metrics.json), [exact final]({{repo_url}}/blob/main/results/20261127-141006-fast-single_gpu_baseline-c5a2254/metrics.json), [lossy final]({{repo_url}}/blob/main/results/20261127-155003-fast-single_gpu_baseline-c5a2254/metrics.json).

{{figure:speed}}

*Videos per second for the three pipelines on the full 916-video set, with each pipeline's speedup over the model card recipe.*

The exact final passes the gate: cosine mean 0.9998, 1st percentile 0.9991, minimum 0.9987. Its NDCG@10 is +0.0010 above the card recipe, with a 95% paired-bootstrap interval of [+0.0001, +0.0018] (50,000 resamples of videos with their queries). By our pre-registered rule that counts as "beats", but the gain is too small to matter. The honest reading is that it gives the same answers. The lossy final's cosine is 0.9980 on average and 0.9924 at worst, so it fails the exact gate by design; its NDCG@10 change is +0.0010 [-0.0007, +0.0027], which meets our "no worse" rule. The bootstrap outputs are in [`results/_diag`]({{repo_url}}/tree/main/results/_diag).

{{figure:quality}}

*Change in NDCG@10 against the model card recipe for the exact and lossy finals, with 95% paired-bootstrap intervals.*

## Where the time went

The largest speedup came from removing CPU decode from the GPU's critical path.

We measured each stage in a separate pass over a 146-video dev set, with a CUDA synchronize around every stage.

| Seconds per video | Decode (CPU) | Preprocess | ViT | LLM | Transfer + pool | Sum |
|---|---|---|---|---|---|---|
| Model card recipe | 4.38 | 0.42 | 1.21 | 0.88 | 0.05 | 6.94 |
| Exact final | off the critical path | 0.04 (GPU) | 0.63 | 0.82 | 0.08 | 1.57 |
| Lossy final | off the critical path | 0.04 (GPU) | 0.57 | 0.60 | 0.08 | 1.28 |

In the card recipe, CPU video decoding is 63% of the time per video. The GPU sits idle while the CPU extracts frames.

{{figure:time}}

*Seconds per video by stage on the 146-video dev set. In the two finals, decode runs in four CPU worker processes alongside the GPU; the hatched bar shows that work.*

**Hiding CPU decode.** Four CPU worker processes decode the next videos while the GPU processes the current one. Each video takes about 3.16 CPU-seconds to decode; spread over four workers, that is roughly 0.8 seconds of wall time per video, less than the GPU's 1.57 seconds. Decode drops off the critical path.

**GPU preprocessing.** The workers now only decode frames. Resize, normalize and patchify run on the GPU, and their cost on the critical path falls from 0.42 to 0.04 seconds per video. The model's inputs match the Hugging Face processor's, apart from pixel differences below one uint8 level.

**A faster ViT.** The ViT's time per video halves, from 1.21 to 0.63 seconds. Two changes contribute: fused elementwise kernels for RMSNorm, SwiGLU and the vision rotary embedding, compiled with `torch.compile`; and packed projections, which compute q/k/v in one GEMM instead of three and gate/up in one instead of two.

**The LLM.** In the exact final the LLM barely changes (0.88 to 0.82 seconds). The lossy final cuts it to 0.60 seconds with SageAttention2 (INT8 QK, FP8 PV) on the 36 LLM attention layers and FP8 (e4m3) MLP gate/up projections, with the quantization fused into the preceding RMSNorm. Measured one step at a time on the dev set, packed projections gave 1.013x, SageAttention2 on top gave 1.090x, and FP8 on top of that gave 1.101x.

**A lean forward pass.** We removed vocabulary logits, the KV cache and stored hidden states; mean pooling needs none of them. Peak GPU memory dropped from 27.3 to 11.5 GiB.

The two recipes are plain config files: [exact final]({{repo_url}}/blob/main/configs/bench/fast_gpupre_fused_packed_full.yaml) and [lossy final]({{repo_url}}/blob/main/configs/bench/fast_gpupre_fused_packed_sage_fp8_full.yaml).

## What we tried that did not help

We expected the ViT's per-window attention loop to be launch-bound. A profile said otherwise: the ViT was GPU-busy, not stalled, and grouping the windows into one call per window length gave 1.00x on its own.

GPU video decode with NVDEC was 9% slower end to end than CPU decode, so we kept CPU decode with torchcodec. Dropping LLM layers is not viable: using layer 35 instead of 36 cuts dev-set NDCG@10 from 0.687 to 0.619. Exact frame deduplication could save at most about 1% of GPU time (1.81% of frame pairs on the dev set are exact duplicates), so we did not build it.

## Going further: fewer video tokens

None of the following is in the final recipe. The headline numbers keep the model card's 2 fps so they stay comparable to the card recipe, but we wanted to know whether the model can take fewer video tokens without losing retrieval quality.

We tested lower frame rates and content-aware token pruning, before and after the ViT, at several token budgets. The base is the lossy final at 2 fps. Quality is measured on the full 916-video set, one pass per variant, with 95% paired-bootstrap intervals.

| Variant | Tokens vs base | NDCG@10 | Δ vs base [95% CI] |
|---|---|---|---|
| Base: lossy final, 2 fps | 100% | 0.5750 | — |
| 1 fps | 59% | 0.5802 | +0.0052 [+0.0015, +0.0089] |
| 0.5 fps | 29% | 0.5814 | +0.0064 [+0.0009, +0.0119] |
| 0.25 fps | 15% | 0.5615 | -0.0135 [-0.0215, -0.0056] |
| Prune before ViT, pixel change | 59% | 0.5746 | -0.0004 [-0.0051, +0.0043] |
| Prune before ViT, motion vectors | 59% | 0.5733 | -0.0017 [-0.0069, +0.0032] |
| Prune before ViT, random | 59% | 0.5626 | -0.0124 [-0.0172, -0.0076] |
| Prune before ViT, pixel change, length-aware | 59% | 0.5850 | +0.0100 [+0.0056, +0.0144] |
| Prune after ViT, pixel change | 59% | 0.5824 | +0.0074 [+0.0031, +0.0117] |
| Prune after ViT, embedding similarity | 59% | 0.5899 | +0.0149 [+0.0104, +0.0194] |
| 1 fps + pixel pruning | 29% | 0.5778 | +0.0028 [-0.0033, +0.0089] |
| 0.5 fps + pixel pruning | 15% | 0.5685 | -0.0065 [-0.0147, +0.0016] |

{{figure:pruning}}

*Change in NDCG@10 against the lossy final at 2 fps for the 11 variants, grouped by the share of video tokens kept.*

Content-aware signals beat random pruning. Pruning after the ViT beats pruning before it, and the embedding-similarity signal (as in vLLM's EVS) works best. Pruning before the ViT did not beat simply lowering the frame rate at the same token count.

One result surprised us: lowering the frame rate to 1 or 0.5 fps scored slightly *higher* than 2 fps on this corpus. We have not tested why. One candidate is that at 2 fps the model's 768-frame cap cuts off the end of long videos.

On the dev set, the speed gains over the lossy final were: 1 fps 1.70x, 0.5 fps 2.78x, pixel pruning before the ViT 1.40x, embedding similarity after the ViT 1.15x, 1 fps plus pixel pruning 2.29x. Pruning before the ViT is slower than the token-matched frame rate because it still decodes and scores every 2 fps frame. The full-set pruning runs were single cold passes, so we do not quote their speed.

## Reproduce it

Setup is in the repository [README]({{repo_url}}): `bash scripts/setup.sh`, then the model and dataset download. Then:

```bash
N3="--set warmup=1 --set repeats=3 --set stage_repeats=0"
OV="--set pipeline_args.fast.overlap.workers=4 --set pipeline_args.fast.overlap.torchcodec_threads=4 --set pipeline_args.fast.overlap.depth=16"
uv run python -m benchmark.run --config configs/bench/baseline_full.yaml --set pipeline_args.attn_implementation=flash_attention_2 $N3
uv run python -m benchmark.run --config configs/bench/fast_gpupre_fused_packed_full.yaml $OV $N3
uv run python -m benchmark.run --config configs/bench/fast_gpupre_fused_packed_sage_fp8_full.yaml $OV $N3
```

The full evaluation is one Slurm job, [`scripts/slurm/final_all.sbatch`]({{repo_url}}/blob/main/scripts/slurm/final_all.sbatch). Set `DRY_RUN=1` to print every command without running it.

## Slides

The three course presentations behind this post: [Evaluation 1](slides/evaluation-1.pdf) (the baseline profile, token budgets and decode overlap), [Evaluation 2](slides/evaluation-2.pdf) (the lean forward pass and fused kernels) and the [final evaluation](slides/final-evaluation.pdf).

## Limits

One GPU model (L40S), one 916-video FineVideo subset, video-only retrieval, one video per forward pass, three timed passes per pipeline. CPU decode speed depends on the host CPU, so the speedup will differ on other machines. The lossy methods are judged by retrieval quality, not by matching embeddings.

This was a project for the course Programming AI Accelerators at IIIT Hyderabad.

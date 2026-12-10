# Omni-Embed-Nemotron: efficient inference on one GPU

A faster way to compute video embeddings with
[`nvidia/omni-embed-nemotron-3b`](https://huggingface.co/nvidia/omni-embed-nemotron-3b) on a single GPU,
with retrieval quality unchanged.

Write-up with figures: [anshubhadiyadra.github.io/omni-embed-nemotron-efficient-inference](https://anshubhadiyadra.github.io/omni-embed-nemotron-efficient-inference/).
Course presentations: [`docs/slides/`](docs/slides/).

On one NVIDIA L40S, over 916 FineVideo videos and 4567 text queries:

| Pipeline | Videos/s | Speedup | Peak memory | Energy per video | NDCG@10 |
|---|---|---|---|---|---|
| Model card recipe (Transformers + FlashAttention-2) | 0.156 | 1.00x | 27.3 GiB | 1192 J | 0.5740 |
| **Exact final** (same outputs, reordered maths) | 0.625 | **4.01x** | 11.5 GiB | 530 J | 0.5750 |
| Lossy final (adds 8-bit attention and FP8 MLP) | 0.766 | 4.92x | 13.9 GiB | 426 J | 0.5750 |

"Exact" means each video's embedding matches the model card's within floating-point reordering:
cosine similarity of at least 0.999 on average and at least 0.998 for every video
(measured: mean 0.9998, worst 0.9987).
A paired bootstrap over videos (50,000 resamples) gives ΔNDCG@10 = +0.0010, 95% CI [+0.0001, +0.0018],
for the exact final, and +0.0010 [−0.0007, +0.0027] for the lossy final.

Every number above is read from the run files in [`results/`](results/) (see "Results" below).

## What changed

The model is unchanged. Only the way it runs changes.

Exact (embedding-preserving):

- **Lean forward**: no vocabulary logits, no KV cache, no stored hidden states. Peak memory drops by more than half.
- **Decode overlap**: CPU worker processes decode the next videos while the GPU works on the current one.
- **GPU preprocessing**: workers only decode frames; resize, normalise and patchify run on the GPU.
- **Fused elementwise ops**: RMSNorm, SwiGLU and the vision rotary embedding compiled into fused kernels with `torch.compile`.
- **Packed projections**: one GEMM in place of three for ViT q/k/v, ViT gate/up and LLM q/k/v.
- **Grouped ViT window attention**: one attention call per distinct window length.

Lossy (on top of the exact final, gated by cosine and NDCG checks):

- **SageAttention2** (INT8 QK, FP8 PV) on the 36 LLM attention layers for long document calls.
- **FP8 (e4m3) MLP gate/up projections** in the LLM and the ViT, with the quantisation fused into the preceding RMSNorm.

We also measured 11 token-pruning and frame-rate variants as a speed/quality frontier; none is in the final recipe.

## Quickstart

Linux, one CUDA GPU, Python 3.12, [`uv`](https://docs.astral.sh/uv/).

```bash
export UV_HTTP_TIMEOUT=300
bash scripts/setup.sh                       # uv sync --frozen + environment checks
uv run hf auth login                        # then accept the FineVideo terms on Hugging Face
uv run hf download nvidia/omni-embed-nemotron-3b --local-dir omni-embed-nemotron-3b
uv run python scripts/download_dataset.py --tier dev     # 146 videos, about 2 GB
uv run python scripts/smoke_test.py
```

FlashAttention-2 comes from a prebuilt wheel (`uv sync --group fa2`, x86_64 + CUDA 12.6 + torch 2.14).
SageAttention2 (lossy final only) is built from source; see "Reproduce the headline".

## Reproduce the headline

Run the reference first: it writes the reference embeddings that every variant is checked against.

These are the exact commands of the recorded runs (1 warm-up pass, 3 timed passes):

```bash
N3="--set warmup=1 --set repeats=3 --set stage_repeats=0"
OV="--set pipeline_args.fast.overlap.workers=4 --set pipeline_args.fast.overlap.torchcodec_threads=4 --set pipeline_args.fast.overlap.depth=16"

# card recipe
uv run python -m benchmark.run --config configs/bench/baseline_full.yaml \
  --set pipeline_args.attn_implementation=flash_attention_2 $N3
# exact final
uv run python -m benchmark.run --config configs/bench/fast_gpupre_fused_packed_full.yaml $OV $N3
# lossy final
uv run python -m benchmark.run --config configs/bench/fast_gpupre_fused_packed_sage_fp8_full.yaml $OV $N3

uv run python -m benchmark.compare results/<card_run> results/<final_run>
uv run python scripts/paired_bootstrap.py --help
```

The full evaluation (gates, the three pipelines, the pruning study, the dev tier and the bootstrap) is one
Slurm job: [`scripts/slurm/final_all.sbatch`](scripts/slurm/final_all.sbatch).
`DRY_RUN=1 bash scripts/slurm/final_all.sbatch` prints every command without running anything.
Before submitting: set the partition and account lines for your cluster, and run `mkdir -p logs`
(Slurm writes its log there). Results are also copied to `$BACKUP_DIR` (default `~/fastpath-backup`).
The lossy final needs SageAttention built from
[thu-ml/SageAttention](https://github.com/thu-ml/SageAttention) at commit `d1a57a5`, cloned into
`$BACKUP_DIR/ext/SageAttention`; `scripts/slurm/sage_check.sbatch` builds and checks it.

## Repository map

| Path | What |
|---|---|
| `src/omni_embed_fastpath/pipelines/` | `baseline` (the model card recipe, frozen) and `fast` (all optimisations, each behind a config flag) |
| `src/omni_embed_fastpath/fastpath/` | the optimisations: packed linear, fused ops, GPU preprocessing, SageAttention routing, FP8 MLP, pruning |
| `benchmark/` | the harness: timing, energy (NVML), memory, retrieval quality, run comparison ([`benchmark/README.md`](benchmark/README.md)) |
| `configs/bench/` | one YAML per measured variant |
| `scripts/` | setup, dataset tooling, correctness checks, diagnostics, paired bootstrap; `slurm/` holds the job scripts |
| `data_manifests/` | the dev (146 videos) and full (916 videos) FineVideo subsets, pinned by hash |
| `results/` | raw run files behind the numbers above |
| `tests/` | 184 CPU unit tests (`uv run pytest`) |

## Results

Each run directory holds `config.yaml`, `env.json` (versions, GPU, driver), `log.txt`, `metrics.json` and `stages.csv`.
`results/_diag/` holds the run index of each job (`<job>-runs.tsv`), bootstrap outputs and diagnostics.

| Run | Directory |
|---|---|
| Card recipe, full tier | `results/20261127-074614-baseline-single_gpu_baseline-c5a2254` |
| Exact final, full tier | `results/20261127-141006-fast-single_gpu_baseline-c5a2254` |
| Lossy final, full tier | `results/20261127-155003-fast-single_gpu_baseline-c5a2254` |
| Pruning and frame-rate arms | listed in `results/_diag/75801-runs.tsv` |
| Dev tier and audio+video runs | listed in `results/_diag/75453-runs.tsv` |

Scope and limits: one L40S, video-only retrieval for the headline, one FineVideo subset, three timed passes per
pipeline on the full tier. Host names and paths in the run files are redacted.

## Licences

The code in this repository is under the [MIT licence](LICENSE).
The model weights are not included and are under NVIDIA's own licence (see the
[model card](https://huggingface.co/nvidia/omni-embed-nemotron-3b)).
FineVideo is not included; its videos are CC-BY and use is subject to the
[FineVideo terms](https://huggingface.co/datasets/HuggingFaceFV/finevideo).
SageAttention is Apache-2.0.

This is an independent project, not affiliated with or endorsed by NVIDIA.
It was built as a course project on programming AI accelerators at IIIT Hyderabad.

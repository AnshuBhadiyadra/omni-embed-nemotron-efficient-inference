# benchmark/

Shared, long-lived benchmark harness. Never report numbers from ad-hoc scripts.

## Layout
| Path | Role |
|---|---|
| `harness/timing.py` | CUDA-synced timing, warm-up/repeat, median + spread |
| `harness/nvtx.py` | shared NVTX names (re-export of `omni_embed_fastpath.instrument`) |
| `harness/energy.py` | NVML total-energy counter (fallback: sampled power), clocks/power limits |
| `harness/env.py` | `env.json` capture (git SHA/dirty, versions, GPUs, topology) |
| `harness/results.py` | run-id + result writer (`results/<run_id>/…`), schema version |
| `harness/quality.py` | cosine vs baseline reference, Recall@K / NDCG@10, reference cache |
| `workloads/` | manifest → workload (duration buckets, modality, limit, batch size) |
| `suites/` | suites: `single_gpu_baseline` (pipeline-agnostic); add sweeps later |
| `run.py` | CLI |
| `compare.py` | compare two runs (speedup, energy ratio, quality delta) |

## Run
```bash
uv run python -m benchmark.run --config configs/bench/example_baseline.yaml
uv run python -m benchmark.run --config configs/bench/example_baseline.yaml --set repeats=5 --set workload.limit=8
uv run python -m benchmark.run --config ... --plumbing-only    # marks results as not-a-result-of-record
uv run python -m benchmark.run --config ... --profile          # adds NVTX ranges for nsys/ncu
uv run python -m benchmark.compare results/<baseline_run> results/<variant_run>
```
Run the **baseline first** on a manifest: it writes the reference embeddings (`results/_cache/…`, gitignored) that variants are checked against.

## Add a pipeline variant (no benchmark edits)
1. `src/omni_embed_fastpath/pipelines/optimized_<name>.py`: subclass `Pipeline`, decorate `@register("<name>")`, wrap stages in `self.stages.range(<shared name>)`.
2. Import it in `src/omni_embed_fastpath/pipelines/__init__.py`.
3. `cp configs/bench/example_baseline.yaml configs/bench/<name>.yaml`; set `pipeline: <name>`.
4. Run + compare as above.

## Add a benchmark (suite)
Create `benchmark/suites/<name>.py` with `@suite("<name>")` function `(cfg, ctx) -> dict` returning the metrics sections (`timing`, `throughput`, `memory`, `energy`, `quality`, `tokens`, …); register the import in `suites/__init__.get_suite`. Set `suite: <name>` in the config.

## Tests
`uv run pytest` — GPU-free unit tests (schema, workload, quality, compare, stats).

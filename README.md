# Streaming & CopyNE ASR Benchmark

Precision benchmark evaluating **CopyNE** (`conf/copyne-conformer.yaml` + `avg.model`, full & growing-chunk delayed replay) against self-hosted native streaming ASR models (**Zipformer**, **Paraformer**) on AISHELL (`test-ne.json` / `test_addne.json`).

## Architecture (Go + Isolated `uv` ML Runtimes)

- **Single static Go binary (`bin/bench-asr`, `CGO_ENABLED=0` Linux x86_64, zero external Go deps)**:
  - `bench-asr run`: Master orchestrator dispatching the 3 isolated `uv` ML runners and running evaluation natively in-process across `baseline`, `delayed`, and `ablation` suites.
  - `bench-asr eval`: Parallel goroutine Levenshtein DP (`NE-CER | NE-WER`, `U-CER | U-WER`, `NE-S/D/I/N | U-S/D/I/N`, `NE-Recall`), commit-lag diagnostics (`Algo-Lag`, `E2E-Lag`), embedded pure-Go Jieba DAG segmenter (349k words), Mandarin numeral TN, and Markdown/CSV/JSON summary aggregator.
  - `bench-asr change-wav-path` / `bench-asr json-to-text`: Fast native dataset utilities.
- **3 isolated `uv` environments** (zero dependency clashes): `copyne`, `zipformer`, `paraformer`.

### 1. Baseline Suite (`--suite baseline`, 4 configs)

| Run ID | Model Row | Runtime | Notes |
| --- | --- | --- | --- |
| `copyne_wo_hotword` | CopyNE (pre-trained w/o hotword) | `envs/copyne` | Full-utterance, empty NE dict (pure null context $e_0=\varnothing$), beam=10 |
| `copyne_w_hotword` | CopyNE (pre-trained w/ hotword) | `envs/copyne` | Full-utterance, full `test_ne.vocab` (1,186 NEs), `copy_threshold=0.9`, beam=10 |
| `zipformer_online_online_mode` | Zipformer-online-transducer (online pre-trained) | `envs/zipformer` | `sherpa-onnx-streaming-zipformer-zh-xlarge-fp16-2025-06-30` (CUDA FP16; auto-falls back to `int8` on CPU), simulated 160ms chunk streaming |
| `paraformer_online_online_mode` | Paraformer-online-transducer (online pre-trained) | `envs/paraformer` | `csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en` (CUDA FP32), simulated 160ms chunk streaming |

### 2. Generalized Delayed Suite (`--suite delayed`, 4 configs @ `S=2, H=3, 2000ms`)

| Run ID | Model Row | Runtime | Notes |
| --- | --- | --- | --- |
| `copyne_wo_hotword_delayed` | CopyNE (w/o hotword, S2+H3 @ 2000ms) | `envs/copyne` | Prefix-forced growing-chunk replay + Stability S=2 / Holdback H=3 |
| `copyne_w_hotword_delayed` | CopyNE (w/ hotword, S2+H3 @ 2000ms) | `envs/copyne` | Prefix-forced growing-chunk replay + atomic copy boundary guard |
| `zipformer_online_delayed` | Zipformer-online-transducer (S2+H3 @ 2000ms) | `envs/zipformer` | Native incremental streaming + Stability S=2 / Holdback H=3 |
| `paraformer_online_delayed` | Paraformer-online-transducer (S2+H3 @ 2000ms) | `envs/paraformer` | Native incremental streaming + Stability S=2 / Holdback H=3 |

### 3. Unified Stride Ablation Suite (`--suite ablation`, 16 configs: `160ms`, `500ms`, `2000ms`, `full`)

| Model Family | Run IDs | Strides | Notes |
| --- | --- | --- | --- |
| CopyNE (`w/o` hotword) | `copyne_wo_hotword_{160ms,500ms,2000ms,full}` | `160ms`, `500ms`, `2000ms`, `full` | Growing-chunk replay (`S2+H3`) or disjoint no-delay chunks (`--copyne-delay-policy immediate`) + single-flush `full` trace |
| CopyNE (`w/` hotword) | `copyne_w_hotword_{160ms,500ms,2000ms,full}` | `160ms`, `500ms`, `2000ms`, `full` | Growing-chunk replay (`S2+H3` + copy guard) or disjoint no-delay chunks (`--copyne-delay-policy immediate`) + single-flush `full` trace |
| Zipformer-online-transducer | `zipformer_online_{160ms,500ms,2000ms,full}` | `160ms`, `500ms`, `2000ms`, `full` | Native incremental streaming (`S2+H3`) + single-flush `full` trace |
| Paraformer-online-transducer | `paraformer_online_{160ms,500ms,2000ms,full}` | `160ms`, `500ms`, `2000ms`, `full` | Native incremental streaming (`S2+H3`) + single-flush `full` trace |

> **Streaming CopyNE without delaying (`immediate`)**: pass `--copyne-delay-policy immediate` to `bench-asr run` (or `--delay-policy immediate` directly to `runners/run_copyne.py`, or set `COPYNE_DELAY_POLICY = 'immediate'` in `kaggle_benchmark.ipynb`) to decode non-overlapping `chunk_ms` windows independently and commit immediately with zero holdback/stability delay (`H=0, S=1`). Works across `baseline`, `delayed`, and `ablation` (`full` stride remains full-utterance).

## Metric Definitions

- **Alignment**: Exact port of `CopyNE/tools/compute-wer.py` (`Calculator`: `cor=0, sub=1, del=1, ins=1`, tie-break `del < ins < cor/sub`) and `CopyNE/build_file_for_ne_cer.py` span projection.
- **NE-CER / NE-S / NE-D / NE-I / NE-N**: Character-level error rate & edit counts strictly over annotated NE spans (`ne_lst`).
- **U-CER / U-S / U-D / U-I / U-N**: Unbiased character-level error rate & edit counts strictly over the complementary non-NE alignment columns (`NE-N + U-N == Total-N`, `NE-Err + U-Err == Total-Err`).
- **NE-WER / U-WER**: Word-level error rates (whitespace split for English; NE-preserving pure-Go Jieba DAG segmentation for Chinese).
- **NE-Recall**: Position-aware exact-match entity recall (`pred_ne == gold_ne` under minimum edit distance alignment).
- **Text Normalization**: Punctuation/whitespace stripping + fullwidth-to-halfwidth ASCII normalization + Mandarin Arabic-to-Chinese numeral normalization (strict no-TN metrics are also logged inside every `metrics.json`).
- **Delay (ms)**:
  - Full-utterance CopyNE: Mean end-of-utterance processing latency (`proc_sec * 1000`).
  - Streaming / delayed models: Algorithmic lookahead delay (`chunk_ms`) + discrete-event real-time compute/tail latency (`max(0, t_final - T_audio) * 1000`).
  - **Algo-Lag / E2E-Lag**: Character-level commit lag against shared forced-aligned reference character end-times (`data_to_upload/aishell_dataset/test-ne.char_timestamps.json`).
- **RTF**: `total_processing_time_sec / total_audio_duration_sec`.
- **`.asr dir`**: Output directory `results/<split>/<run_id>` containing `pred.asr` (`<key> <text>\n`), `timing.json`, `metrics.json`, and `utterance_timings.jsonl`.

## Quick Start

### Kaggle Notebook (2× T4 Tuned)
- [`kaggle_benchmark.ipynb`](kaggle_benchmark.ipynb): Unified Kaggle runner covering all 3 suites via `SUITE = 'ablation' | 'baseline' | 'delayed'` (defaults to 16-config stride ablation across `160ms`, `500ms`, `2000ms`, `full`) with:
  - Full T4 GPU acceleration across all 3 families: CopyNE (`torch.float16` autocast + SDPA), Zipformer (`fp16` ONNX Runtime CUDA 12 + cuDNN 9), Paraformer (`fp32` ONNX Runtime CUDA 12 + cuDNN 9)
  - Single-pass multi-stride coalescing for Zipformer & Paraformer (`160ms`/`500ms`/`2000ms`/`full` derived from 1 causal pass, 4× wall-clock cut)
  - 2× T4 independent 1-GPU parallelism (Zipformer GPU 0 + Paraformer GPU 1 concurrently, CopyNE pairs across GPU 0 & GPU 1, `OMP_NUM_THREADS=2` / `--sherpa-threads 2`, zero PCIe sync)
  - Hot-data preload (`/kaggle/input` → `/tmp/aishell_hot`) + shared `/tmp/copyne_fbank_cache`
  - 20-utt pre-flight smoke test (CUDA/FP16 active check, VRAM/util, `data_load_pct`, `< 11.5h` wall-time & `< 20 GB` disk projections)
  - 11.5h hard-exit (`--deadline-epoch` / `BENCH_DEADLINE_EPOCH`, exit code `75`) + `RESUME_FROM` multi-session resume.

### CLI Examples

```bash
bash scripts/setup_envs.sh

# List all configs per suite
./bin/bench-asr list-models --suite baseline
./bin/bench-asr list-models --suite delayed
./bin/bench-asr list-models --suite ablation

# Run full 16-config stride ablation (CopyNE / Zipformer / Paraformer x 160ms, 500ms, 2000ms, full)
./bin/bench-asr run --suite ablation \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --ne-vocab data_to_upload/aishell_vocab/test_ne.vocab \
    --wav-root /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell \
    --results-root results_stride_ablation

# Run all 4 strides for one model family (e.g. zipformer, paraformer, or copyne)
./bin/bench-asr run --suite ablation --model zipformer --results-root results_stride_ablation --max-samples 10
./bin/bench-asr run --suite ablation --model paraformer --results-root results_stride_ablation --max-samples 10

# Or compare all 3 model families at one specific stride (e.g. 160ms or 500ms)
./bin/bench-asr run --suite ablation --stride 160ms --results-root results_stride_ablation --max-samples 10

# Run streaming CopyNE without delaying (disjoint fixed-window chunks, immediate commit)
./bin/bench-asr run --suite ablation --model copyne --copyne-delay-policy immediate --results-root results_copyne_immediate --max-samples 10
```

### Rebuild & Test Go Core

```bash
bash scripts/build_go.sh
(cd go && go test -v ./...)
```

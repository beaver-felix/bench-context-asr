# Contextual & Streaming ASR Benchmark

Precision benchmark comparing **CopyNE** (`conf/copyne-conformer.yaml` + `avg.model`) against modern contextual and streaming ASR models on AISHELL (`test-ne.json` / `test_addne.json`) across **12 configurations**.

## Architecture (Go + Isolated `uv` ML Runtimes)

- **Single static Go binary (`bin/bench-asr`, `CGO_ENABLED=0` Linux x86_64, zero external Go deps)**:
  - `bench-asr run`: Master orchestrator dispatching the 5 isolated `uv` ML runners + running Doubao-ASR and evaluation natively in-process.
  - `bench-asr eval`: Parallel goroutine Levenshtein DP (`NE-CER | NE-WER`, `U-CER | U-WER`, `NE-S/D/I/N | U-S/D/I/N`, `NE-Recall`), embedded pure-Go Jieba DAG segmenter (349k words), Mandarin numeral TN, and Markdown/CSV/JSON summary aggregator.
  - `bench-asr doubao`: Native Volcengine Seed-ASR 2.0 HTTP + TOS V4 HMAC-SHA256 signer + goroutine worker pool + checkpoint/resume (eliminates Python HTTP venv).
  - `bench-asr change-wav-path` / `bench-asr json-to-text`: Fast native dataset utilities.
- **5 isolated `uv` environments** (zero dependency clashes, kept in Python only where PyTorch/Transformers/ONNX Runtime wheels require it):

| Run ID | Model Row | Runtime | Notes |
| --- | --- | --- | --- |
| `copyne_wo_hotword` | CopyNE (pre-trained w/o hotword) | `envs/copyne` | Empty NE dict (pure null context $e_0=\varnothing$), beam=10 |
| `copyne_w_hotword` | CopyNE (pre-trained w/ hotword) | `envs/copyne` | Full `test_ne.vocab` (1,186 NEs), `copy_threshold=0.9`, beam=10 |
| `qwen3_asr_1_7b_wo_hotword` | Qwen3-ASR-1.7B (pre-trained w/o hotword) | `envs/qwen3_asr` | `Qwen/Qwen3-ASR-1.7B-hf`, `language="Chinese"` |
| `qwen3_asr_1_7b_w_hotword` | Qwen3-ASR-1.7B (pre-trained w/ hotword) | `envs/qwen3_asr` | Full `test_ne.vocab` via `prompt` |
| `zipformer_online_offline_mode` | Zipformer-online-transducer (offline pre-trained) | `envs/zipformer` | `sherpa-onnx-streaming-zipformer-zh-xlarge-int8-2025-06-30`, full-utt decode |
| `zipformer_online_online_mode` | Zipformer-online-transducer (online pre-trained) | `envs/zipformer` | Simulated 160ms real-time chunk streaming |
| `paraformer_online_offline_mode` | Paraformer-online-transducer (offline pre-trained) | `envs/paraformer` | `csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en`, full-utt decode |
| `paraformer_online_online_mode` | Paraformer-online-transducer (online pre-trained) | `envs/paraformer` | Simulated 160ms real-time chunk streaming |
| `voxtral_mini_4b_offline_mode` | Voxtral-Mini-4B-Realtime (offline pre-trained) | `envs/voxtral` | `mistralai/Voxtral-Mini-4B-Realtime-2602`, `is_streaming=False` |
| `voxtral_mini_4b_online_mode` | Voxtral-Mini-4B-Realtime (online pre-trained) | `envs/voxtral` | Native Transformers chunk streaming (`num_delay_tokens * 80 ms` = 480ms algo delay) |
| `doubao_asr_wo_hotword` | Doubao-ASR (w/o hotword) | `bin/bench-asr` (Go) | Volcengine Seed-ASR 2.0 (`express` flash / `standard`) |
| `doubao_asr_w_hotword` | Doubao-ASR (w/ hotword) | `bin/bench-asr` (Go) | Full `test_ne.vocab` in `request.corpus.context` (or `boosting_table_id`) |

## Metric Definitions

- **Alignment**: Exact port of `CopyNE/tools/compute-wer.py` (`Calculator`: `cor=0, sub=1, del=1, ins=1`, tie-break `del < ins < cor/sub`) and `CopyNE/build_file_for_ne_cer.py` span projection.
- **NE-CER / NE-S / NE-D / NE-I / NE-N**: Character-level error rate & edit counts strictly over annotated NE spans (`ne_lst`).
- **U-CER / U-S / U-D / U-I / U-N**: Unbiased character-level error rate & edit counts strictly over the complementary non-NE alignment columns (`NE-N + U-N == Total-N`, `NE-Err + U-Err == Total-Err`).
- **NE-WER / U-WER**: Word-level error rates (whitespace split for English; NE-preserving pure-Go Jieba DAG segmentation for Chinese).
- **NE-Recall**: Position-aware exact-match entity recall (`pred_ne == gold_ne` under minimum edit distance alignment).
- **Text Normalization**: Punctuation/whitespace stripping + fullwidth-to-halfwidth ASCII normalization + Mandarin Arabic-to-Chinese numeral normalization (strict no-TN metrics are also logged inside every `metrics.json`).
- **Delay (ms)**:
  - Offline models: Mean end-of-utterance processing latency (`proc_sec * 1000`).
  - Online models: Algorithmic lookahead delay (`chunk_ms` or Voxtral `num_delay_tokens * 80 ms`) + discrete-event real-time compute/tail latency (`max(0, t_final - T_audio) * 1000`).
- **RTF**: `total_processing_time_sec / total_audio_duration_sec`.
- **`.asr dir`**: Output directory `results/<split>/<run_id>` containing `pred.asr` (`<key> <text>\n`), `timing.json`, `metrics.json`, and `utterance_timings.jsonl`.

## Quick Start

### Kaggle
Run [`kaggle_benchmark.ipynb`](kaggle_benchmark.ipynb) or execute directly (no Go install needed — `bin/bench-asr` is statically linked for Linux x86_64):

```bash
bash scripts/setup_envs.sh
./bin/bench-asr run \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --ne-vocab data_to_upload/aishell_vocab/test_ne.vocab \
    --wav-root /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell \
    --continue-on-error
```

### Run Specific Model + Option

```bash
# Single model + option
./bin/bench-asr run --model qwen3_asr --option w_hotword \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --wav-root /home/felix/steam/datasets/aishell

# Both options of one model family, or all streaming online models
./bin/bench-asr run --model copyne --max-samples 10
./bin/bench-asr run --option online --max-samples 10

# Or exact run_ids (see `./bin/bench-asr list-models`)
./bin/bench-asr run \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --wav-root /home/felix/steam/datasets/aishell \
    --models copyne_wo_hotword,zipformer_online_online_mode \
    --max-samples 10
```

### Generalized Delayed Benchmark (`Stability S=2 + Holdback H=3 @ 2000ms`)

Run [`kaggle_delay_bench.ipynb`](kaggle_delay_bench.ipynb) or invoke `--suite delayed` directly (evaluates both **Algorithmic Commit Lag** and **End-to-End Commit Lag** against shared forced-aligned reference character timestamps in `data_to_upload/aishell_dataset/test-ne.char_timestamps.json`):

```bash
./bin/bench-asr list-models --suite delayed

./bin/bench-asr run --suite delayed \
    --model copyne --option w_hotword \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --wav-root /home/felix/steam/datasets/aishell \
    --results-root results_delayed
```

### Rebuild & Test Go Core

```bash
bash scripts/build_go.sh
(cd go && go test -v ./...)
```

#!/usr/bin/env python3
"""Inference runner for Qwen/Qwen3-ASR-1.7B-hf (Transformers native >= 5.13.0).

Runs in isolated `envs/qwen3_asr` uv environment.
Supports:
  --mode wo_hotword : Standard forced-language transcription without context prompt
  --mode w_hotword  : Context-biased transcription passing full `test_ne.vocab` via `prompt`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    append_checkpoint_jsonl,
    get_wav_duration,
    load_checkpoint_jsonl,
    load_jsonl,
    load_ne_vocab,
    resolve_wav_path,
    summarize_and_save_run,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"


def select_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "fp32":
        return torch.float32
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def build_hotword_prompt(hotwords: list[str], prefix: str, separator: str, max_hotwords: int | None) -> str:
    chosen = hotwords[:max_hotwords] if max_hotwords is not None else hotwords
    return f"{prefix}{separator.join(chosen)}."


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3-ASR-1.7B-hf inference (w/o or w/ hotwords).")
    parser.add_argument("--mode", choices=["wo_hotword", "w_hotword"], required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ne-vocab", type=Path, default=ROOT / "data_to_upload/aishell_vocab/test_ne.vocab")
    parser.add_argument("--wav-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--language", type=str, default="Chinese", help="Forced language hint (empty = auto-detect)")
    parser.add_argument("--hotword-prefix", type=str, default="Vocabulary: ")
    parser.add_argument("--hotword-sep", type=str, default=", ")
    parser.add_argument("--max-hotwords", type=int, default=None, help="Optional cap on hotwords (default: all)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (1 = exact per-utt latency)")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--use-kernels", action="store_true", help="Enable Transformers Hub kernels (default: disabled for reproducibility)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dtype = select_dtype(args.dtype)
    print(f"[qwen3_asr] Loading {args.model_id} (dtype={dtype}, mode={args.mode}, use_kernels={args.use_kernels}) ...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        device_map="auto",
        use_kernels=args.use_kernels,
    )
    model.eval()

    hotword_prompt: str | None = None
    n_hotwords = 0
    if args.mode == "w_hotword":
        hw_list = load_ne_vocab(args.ne_vocab)
        if args.max_hotwords is not None:
            hw_list = hw_list[: args.max_hotwords]
        n_hotwords = len(hw_list)
        hotword_prompt = build_hotword_prompt(hw_list, args.hotword_prefix, args.hotword_sep, None)
        print(f"[qwen3_asr] Hotword prompt built: {n_hotwords} entities, {len(hotword_prompt)} chars")

    items = load_jsonl(args.dataset)
    if args.max_samples is not None:
        items = items[: args.max_samples]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_jsonl = args.out_dir / "utterance_timings.jsonl"
    if args.no_resume and ckpt_jsonl.is_file():
        ckpt_jsonl.unlink()
    done_records = load_checkpoint_jsonl(ckpt_jsonl)
    pending = [it for it in items if str(it["key"]) not in done_records]

    lang_hint = args.language if args.language.strip() else None

    def _infer_batch(wav_paths: list[str]) -> list[str]:
        req_kwargs: dict[str, Any] = {}
        if len(wav_paths) == 1:
            req_kwargs["audio"] = wav_paths[0]
            if lang_hint is not None:
                req_kwargs["language"] = lang_hint
            if hotword_prompt is not None:
                req_kwargs["prompt"] = hotword_prompt
        else:
            req_kwargs["audio"] = wav_paths
            if lang_hint is not None:
                req_kwargs["language"] = [lang_hint] * len(wav_paths)
            if hotword_prompt is not None:
                req_kwargs["prompt"] = [hotword_prompt] * len(wav_paths)

        inputs = processor.apply_transcription_request(**req_kwargs)
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        decoded = processor.decode(generated_ids, return_format="transcription_only")
        if isinstance(decoded, str):
            return [decoded]
        return [str(t) for t in decoded]

    # Warmup pass excluded from benchmark timing
    if pending and torch.cuda.is_available():
        first_wav = resolve_wav_path(pending[0]["wav"], args.wav_root)
        if not first_wav.is_file():
            raise FileNotFoundError(f"Audio file not found: {first_wav}")
        _ = _infer_batch([str(first_wav)])
        torch.cuda.synchronize()

    bs = max(1, args.batch_size)
    pbar = tqdm(range(0, len(pending), bs), desc=f"Qwen3-ASR-1.7B ({args.mode})", unit="batch")
    for start_idx in pbar:
        batch_items = pending[start_idx : start_idx + bs]
        wav_paths: list[str] = []
        durations: list[float] = []
        keys: list[str] = []
        for it in batch_items:
            wp = resolve_wav_path(it["wav"], args.wav_root)
            if not wp.is_file():
                raise FileNotFoundError(f"Audio file not found: {wp}")
            wav_paths.append(str(wp))
            durations.append(get_wav_duration(wp))
            keys.append(str(it["key"]))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        texts = _infer_batch(wav_paths)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        elapsed = t1 - t0
        per_utt_proc = elapsed / len(batch_items)
        per_utt_delay_ms = per_utt_proc * 1000.0

        for key, dur, txt in zip(keys, durations, texts):
            rec = {
                "key": key,
                "text": txt.strip(),
                "audio_sec": round(dur, 6),
                "proc_sec": round(per_utt_proc, 6),
                "delay_ms": round(per_utt_delay_ms, 3),
                "algo_delay_ms": 0.0,
                "compute_tail_delay_ms": round(per_utt_delay_ms, 3),
                "first_token_delay_ms": round(per_utt_delay_ms, 3),
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            done_records[key] = rec

    run_meta = {
        "model": f"Qwen3-ASR-1.7B (pre-trained {'w/' if args.mode == 'w_hotword' else 'w/o'} hotword)",
        "model_id": args.model_id,
        "mode": args.mode,
        "language": lang_hint,
        "n_hotwords": n_hotwords,
        "batch_size": bs,
        "dtype": str(dtype),
        "device": str(model.device),
    }
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    print(
        f"[qwen3_asr] Finished ({args.mode}): utts={timing['num_utterances']}, "
        f"proc={timing['processing_time_sec']:.2f}s, audio={timing['total_audio_sec']:.2f}s, "
        f"RTF={timing['rtf']:.4f}, delay={timing['delay_ms']:.1f}ms"
    )


if __name__ == "__main__":
    main()

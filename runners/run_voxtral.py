#!/usr/bin/env python3
"""Inference runner for mistralai/Voxtral-Mini-4B-Realtime-2602 (Transformers >= 5.2.0).

Runs in isolated `envs/voxtral` uv environment.
Supports:
  --mode offline : Full-audio non-streaming transcription (`is_streaming=False`)
  --mode online  : Native incremental chunk streaming (`is_streaming=True` + generator +
                   `TextIteratorStreamer`), measuring algorithmic delay (`num_delay_tokens * 80 ms`)
                   plus real-time compute lag / TTFT.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    TextIteratorStreamer,
    VoxtralRealtimeForConditionalGeneration,
)
from transformers.generation.streamers import BaseStreamer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    append_checkpoint_jsonl,
    load_checkpoint_jsonl,
    load_jsonl,
    read_audio_float32_16k,
    resolve_wav_path,
    summarize_and_save_run,
)
from bench_asr.delay_policy import (
    StabilityHoldbackController,
    append_trace_jsonl,
    chunk_endpoints_samples,
    reconcile_monotonic_prefix,
)

DEFAULT_MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"


def select_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "fp32":
        return torch.float32
    if torch.cuda.is_available():
        # PyTorch's is_bf16_supported() defaults to including_emulation=True and returns True on
        # Turing GPUs (e.g., Kaggle T4 sm_75), which lack BF16 Tensor Cores (~10x slower than FP16).
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def infer_offline_batch(
    model: VoxtralRealtimeForConditionalGeneration,
    processor: Any,
    audios: list[np.ndarray],
) -> list[str]:
    inputs = processor(audios if len(audios) > 1 else audios[0], sampling_rate=16000, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.no_grad():
        outputs = model.generate(**inputs)
    decoded = processor.batch_decode(outputs, skip_special_tokens=True)
    return [str(t).strip() for t in decoded]


def infer_online_single(
    model: VoxtralRealtimeForConditionalGeneration,
    processor: Any,
    audio: np.ndarray,
    sr: int,
) -> tuple[str, dict[str, Any]]:
    """Run Transformers native chunk-by-chunk Voxtral Realtime streaming."""
    audio_sec = len(audio) / float(sr)

    # Pad right context + ensure audio length covers at least first chunk + full final chunk stride.
    right_pad_samples = int(processor.num_right_pad_tokens * processor.raw_audio_length_per_tok)
    step_samples = int(processor.audio_length_per_tok * processor.feature_extractor.hop_length)
    min_required = int(processor.num_samples_first_audio_chunk) + int(processor.num_samples_per_audio_chunk)
    padded_audio = np.pad(audio, (0, right_pad_samples + step_samples), mode="constant")
    if padded_audio.shape[0] < min_required:
        padded_audio = np.pad(padded_audio, (0, min_required - padded_audio.shape[0]), mode="constant")

    algo_delay_ms = float(processor.num_delay_tokens) * 80.0
    first_chunk_sec = float(processor.num_samples_first_audio_chunk) / float(sr)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    first_chunk_inputs = processor(
        padded_audio[: processor.num_samples_first_audio_chunk],
        is_streaming=True,
        is_first_audio_chunk=True,
        return_tensors="pt",
    )
    first_chunk_inputs = first_chunk_inputs.to(model.device, dtype=model.dtype)

    hop_length = processor.feature_extractor.hop_length
    win_length = processor.feature_extractor.win_length

    def input_features_generator():
        yield first_chunk_inputs.input_features
        mel_frame_idx = processor.num_mel_frames_first_audio_chunk
        start_idx = mel_frame_idx * hop_length - win_length // 2
        while (end_idx := start_idx + processor.num_samples_per_audio_chunk) <= padded_audio.shape[0]:
            chunk_inputs = processor(
                padded_audio[start_idx:end_idx],
                is_streaming=True,
                is_first_audio_chunk=False,
                return_tensors="pt",
            )
            chunk_inputs = chunk_inputs.to(model.device, dtype=model.dtype)
            yield chunk_inputs.input_features
            mel_frame_idx += processor.audio_length_per_tok
            start_idx = mel_frame_idx * hop_length - win_length // 2

    streamer = TextIteratorStreamer(
        processor.tokenizer,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
        timeout=120.0,
    )
    gen_error: list[BaseException] = []

    def _run_generate() -> None:
        try:
            with torch.no_grad():
                model.generate(
                    input_ids=first_chunk_inputs.input_ids,
                    input_features=input_features_generator(),
                    num_delay_tokens=first_chunk_inputs.num_delay_tokens,
                    streamer=streamer,
                )
        except BaseException as exc:
            gen_error.append(exc)
            streamer.end()

    thread = Thread(target=_run_generate, daemon=True)
    thread.start()

    pieces: list[str] = []
    first_token_elapsed_sec: float | None = None
    try:
        for text_chunk in streamer:
            if text_chunk:
                if first_token_elapsed_sec is None and text_chunk.strip():
                    first_token_elapsed_sec = time.perf_counter() - t_start
                pieces.append(text_chunk)
    except queue.Empty:
        thread.join(timeout=5.0)
        if gen_error:
            raise gen_error[0]
        raise TimeoutError("Voxtral streaming generation timed out waiting for tokens")

    thread.join()
    if gen_error:
        raise gen_error[0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    proc_sec = time.perf_counter() - t_start

    # Compute tail/queueing latency beyond the 80ms frame rate & algorithmic delay:
    # - If RTF <= 1.0: each 80ms frame finishes in `80 * RTF` ms (no queue buildup).
    # - If RTF > 1.0 : compute falls behind real time by `(proc_sec - audio_sec) * 1000` ms.
    utt_rtf = (proc_sec / audio_sec) if audio_sec > 0 else 0.0
    compute_tail_ms = max(80.0 * utt_rtf, (proc_sec - audio_sec) * 1000.0)
    total_delay_ms = algo_delay_ms + compute_tail_ms
    ttft_ms = (
        (first_chunk_sec + first_token_elapsed_sec) * 1000.0
        if first_token_elapsed_sec is not None
        else total_delay_ms
    )

    text = "".join(pieces).strip()
    return text, {
        "proc_sec": round(proc_sec, 6),
        "delay_ms": round(total_delay_ms, 3),
        "algo_delay_ms": round(algo_delay_ms, 3),
        "compute_tail_delay_ms": round(compute_tail_ms, 3),
        "first_token_delay_ms": round(ttft_ms, 3),
    }


class _TokenBufferStreamer(BaseStreamer):
    """Synchronous streamer buffering generated token IDs for exact chunk-boundary snapshots."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self._prompt_seen = False

    def put(self, value: torch.Tensor) -> None:
        if not self._prompt_seen:
            self._prompt_seen = True
            return
        if value.ndim > 1:
            value = value[0]
        self.token_ids.extend(int(x) for x in value.detach().cpu().tolist())

    def end(self) -> None:
        return

    def current_text(self) -> str:
        if not self.token_ids:
            return ""
        return str(self.tokenizer.decode(self.token_ids, skip_special_tokens=True)).strip()


def infer_delayed_single(
    model: VoxtralRealtimeForConditionalGeneration,
    processor: Any,
    audio: np.ndarray,
    sr: int,
    chunk_ms: float,
    hold_tokens: int,
    stable_updates: int,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run native Voxtral Realtime streaming synchronized to `chunk_ms` Stability+Holdback commits."""
    audio_sec = len(audio) / float(sr)
    endpoints = chunk_endpoints_samples(len(audio), sample_rate=sr, chunk_ms=chunk_ms)
    ctrl = StabilityHoldbackController(
        audio_duration_sec=audio_sec,
        hold_tokens=hold_tokens,
        stable_updates=stable_updates,
        chunk_ms=chunk_ms,
    )

    right_pad_samples = int(processor.num_right_pad_tokens * processor.raw_audio_length_per_tok)
    step_samples = int(processor.audio_length_per_tok * processor.feature_extractor.hop_length)
    min_required = int(processor.num_samples_first_audio_chunk) + int(processor.num_samples_per_audio_chunk)
    padded_audio = np.pad(audio, (0, right_pad_samples + step_samples), mode="constant")
    if padded_audio.shape[0] < min_required:
        padded_audio = np.pad(padded_audio, (0, min_required - padded_audio.shape[0]), mode="constant")

    streamer = _TokenBufferStreamer(processor.tokenizer)
    hop_length = processor.feature_extractor.hop_length
    win_length = processor.feature_extractor.win_length

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    chunk_t0 = [time.perf_counter()]
    chunk_idx = [0]

    first_chunk_inputs = processor(
        padded_audio[: processor.num_samples_first_audio_chunk],
        is_streaming=True,
        is_first_audio_chunk=True,
        return_tensors="pt",
    )
    first_chunk_inputs = first_chunk_inputs.to(model.device, dtype=model.dtype)

    def _flush_boundary(boundary_idx: int, is_final: bool) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        compute_s = now - chunk_t0[0]
        chunk_t0[0] = now
        received_s = audio_sec if is_final else (endpoints[boundary_idx] / float(sr))
        cur_text = streamer.current_text()
        safe_text = reconcile_monotonic_prefix("".join(ctrl.committed), cur_text)
        units = list(safe_text)
        ctrl.update(
            current_units=units,
            received_s=received_s,
            compute_s=compute_s,
            is_final=is_final,
            unit_texts=units,
        )

    def input_features_generator():
        yield first_chunk_inputs.input_features
        mel_frame_idx = processor.num_mel_frames_first_audio_chunk
        start_idx = mel_frame_idx * hop_length - win_length // 2
        while (end_idx := start_idx + processor.num_samples_per_audio_chunk) <= padded_audio.shape[0]:
            # Before yielding frames past non-final chunk boundary `k`, record chunk `k` commit snapshot.
            while chunk_idx[0] < len(endpoints) - 1 and end_idx > endpoints[chunk_idx[0]]:
                _flush_boundary(chunk_idx[0], is_final=False)
                chunk_idx[0] += 1
            chunk_inputs = processor(
                padded_audio[start_idx:end_idx],
                is_streaming=True,
                is_first_audio_chunk=False,
                return_tensors="pt",
            )
            chunk_inputs = chunk_inputs.to(model.device, dtype=model.dtype)
            yield chunk_inputs.input_features
            mel_frame_idx += processor.audio_length_per_tok
            start_idx = mel_frame_idx * hop_length - win_length // 2

    with torch.no_grad():
        model.generate(
            input_ids=first_chunk_inputs.input_ids,
            input_features=input_features_generator(),
            num_delay_tokens=first_chunk_inputs.num_delay_tokens,
            streamer=streamer,
        )

    while chunk_idx[0] < len(endpoints) - 1:
        _flush_boundary(chunk_idx[0], is_final=False)
        chunk_idx[0] += 1
    _flush_boundary(len(endpoints) - 1, is_final=True)

    final_text = "".join(ctrl.committed).strip()
    return final_text, ctrl.timing_stats(), ctrl.trace_record("", final_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Voxtral-Mini-4B-Realtime-2602 inference (offline or online).")
    parser.add_argument("--mode", choices=["offline", "online"], required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for offline mode (online/delayed is 1)")
    parser.add_argument("--delay-policy", choices=["none", "stability_holdback"], default="none")
    parser.add_argument("--chunk-ms", type=float, default=2000.0, help="Commit chunk cadence in ms when --delay-policy != none")
    parser.add_argument("--hold-tokens", type=int, default=3, help="Trailing holdback H for stability_holdback")
    parser.add_argument("--stable-updates", type=int, default=2, help="Consecutive stable updates S for stability_holdback")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--use-kernels", action="store_true", help="Enable Transformers Hub kernels (default: disabled for reproducibility)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dtype = select_dtype(args.dtype)
    if torch.cuda.is_available():
        dev_idx = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(dev_idx)
        gpu_name = torch.cuda.get_device_name(dev_idx)
        device_map: Any = {"": dev_idx}
        print(f"[voxtral] GPU cuda:{dev_idx} ({gpu_name}, cc={major}.{minor}) -> dtype={dtype}")
    else:
        device_map = "cpu"
    print(f"[voxtral] Loading {args.model_id} (dtype={dtype}, mode={args.mode}, use_kernels={args.use_kernels}) ...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_map,
        "use_kernels": args.use_kernels,
        "attn_implementation": "sdpa",
    }
    try:
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)
    except (ValueError, NotImplementedError) as exc:
        print(f"[voxtral] WARNING: attn_implementation='sdpa' unsupported ({exc}); using default attention.")
        load_kwargs.pop("attn_implementation", None)
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)
    model.eval()

    items = load_jsonl(args.dataset)
    if args.max_samples is not None:
        items = items[: args.max_samples]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_jsonl = args.out_dir / "utterance_timings.jsonl"
    trace_jsonl = args.out_dir / "commit_trace.jsonl"
    if args.no_resume:
        if ckpt_jsonl.is_file():
            ckpt_jsonl.unlink()
        if trace_jsonl.is_file():
            trace_jsonl.unlink()
    done_records = load_checkpoint_jsonl(ckpt_jsonl)
    pending = [it for it in items if str(it["key"]) not in done_records]

    # Warmup pass excluded from timing
    if pending and torch.cuda.is_available():
        wp0 = resolve_wav_path(pending[0]["wav"], args.wav_root)
        s0, sr0 = read_audio_float32_16k(wp0)
        if args.delay_policy != "none":
            _ = infer_delayed_single(model, processor, s0, sr0, args.chunk_ms, args.hold_tokens, args.stable_updates)
        elif args.mode == "offline":
            _ = infer_offline_batch(model, processor, [s0])
        else:
            _ = infer_online_single(model, processor, s0, sr0)
        torch.cuda.synchronize()

    if args.delay_policy != "none":
        pbar = tqdm(pending, desc=f"Voxtral-Mini-4B ({args.delay_policy})", unit="utt")
        for it in pbar:
            key = str(it["key"])
            wp = resolve_wav_path(it["wav"], args.wav_root)
            if not wp.is_file():
                raise FileNotFoundError(f"Audio file not found: {wp}")
            arr, sr = read_audio_float32_16k(wp)
            audio_sec = len(arr) / float(sr)
            text, stats, trace = infer_delayed_single(
                model, processor, arr, sr, args.chunk_ms, args.hold_tokens, args.stable_updates
            )
            trace["key"] = key
            rec = {
                "key": key,
                "text": text,
                "audio_sec": round(audio_sec, 6),
                **stats,
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            append_trace_jsonl(trace_jsonl, trace)
            done_records[key] = rec
    elif args.mode == "offline":
        bs = max(1, args.batch_size)
        pbar = tqdm(range(0, len(pending), bs), desc="Voxtral-Mini-4B (offline)", unit="batch")
        for start_idx in pbar:
            batch_items = pending[start_idx : start_idx + bs]
            audios: list[np.ndarray] = []
            durations: list[float] = []
            keys: list[str] = []
            for it in batch_items:
                wp = resolve_wav_path(it["wav"], args.wav_root)
                if not wp.is_file():
                    raise FileNotFoundError(f"Audio file not found: {wp}")
                arr, sr = read_audio_float32_16k(wp)
                audios.append(arr)
                durations.append(len(arr) / float(sr))
                keys.append(str(it["key"]))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            texts = infer_offline_batch(model, processor, audios)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            per_utt_proc = (t1 - t0) / len(batch_items)
            per_utt_delay_ms = per_utt_proc * 1000.0
            for key, dur, txt in zip(keys, durations, texts):
                rec = {
                    "key": key,
                    "text": txt,
                    "audio_sec": round(dur, 6),
                    "proc_sec": round(per_utt_proc, 6),
                    "delay_ms": round(per_utt_delay_ms, 3),
                    "algo_delay_ms": 0.0,
                    "compute_tail_delay_ms": round(per_utt_delay_ms, 3),
                    "first_token_delay_ms": round(per_utt_delay_ms, 3),
                }
                append_checkpoint_jsonl(ckpt_jsonl, rec)
                done_records[key] = rec
    else:
        pbar = tqdm(pending, desc="Voxtral-Mini-4B (online)", unit="utt")
        for it in pbar:
            key = str(it["key"])
            wp = resolve_wav_path(it["wav"], args.wav_root)
            if not wp.is_file():
                raise FileNotFoundError(f"Audio file not found: {wp}")
            arr, sr = read_audio_float32_16k(wp)
            audio_sec = len(arr) / float(sr)
            text, stats = infer_online_single(model, processor, arr, sr)
            rec = {
                "key": key,
                "text": text,
                "audio_sec": round(audio_sec, 6),
                **stats,
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            done_records[key] = rec

    model_label = f"Voxtral-Mini-4B-Realtime ({args.mode} pre-trained)"
    if args.delay_policy != "none":
        model_label = (
            f"Voxtral-Mini-4B-Realtime (S{args.stable_updates}+H{args.hold_tokens} @ {int(args.chunk_ms)}ms)"
        )
    run_meta = {
        "model": model_label,
        "model_id": args.model_id,
        "mode": args.mode,
        "delay_policy": args.delay_policy,
        "chunk_ms": args.chunk_ms if args.delay_policy != "none" else None,
        "hold_tokens": args.hold_tokens if args.delay_policy != "none" else None,
        "stable_updates": args.stable_updates if args.delay_policy != "none" else None,
        "num_delay_tokens": int(getattr(processor, "num_delay_tokens", 6)),
        "configured_delay_ms": float(getattr(processor, "num_delay_tokens", 6)) * 80.0,
        "batch_size": args.batch_size if (args.mode == "offline" and args.delay_policy == "none") else 1,
        "dtype": str(dtype),
        "device": str(model.device),
    }
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    print(
        f"[voxtral] Finished ({args.mode}): utts={timing['num_utterances']}, "
        f"proc={timing['processing_time_sec']:.2f}s, audio={timing['total_audio_sec']:.2f}s, "
        f"RTF={timing['rtf']:.4f}, delay={timing['delay_ms']:.1f}ms"
    )


if __name__ == "__main__":
    main()

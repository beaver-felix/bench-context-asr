#!/usr/bin/env python3
"""Inference runner for csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en.

Runs in isolated `envs/paraformer` uv environment.
Supports:
  --mode online : Simulated real-time chunk-by-chunk streaming with discrete-event Delay (ms)
                  (and optional `--delay-policy stability_holdback` commit control)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    DEADLINE_EXIT_CODE,
    StreamingDelayTracker,
    append_checkpoint_jsonl,
    deadline_reached,
    iter_progress,
    load_checkpoint_jsonl,
    load_jsonl,
    read_audio_float32_16k,
    resolve_deadline_epoch,
    resolve_sherpa_provider,
    resolve_wav_path,
    summarize_and_save_run,
)
from bench_asr.delay_policy import (
    StabilityHoldbackController,
    append_trace_jsonl,
    build_full_utterance_trace,
    chunk_endpoints_samples,
    decode_online_multi_stride,
    parse_multi_stride_specs,
    reconcile_monotonic_prefix,
)

MODEL_NAME = "sherpa-onnx-streaming-paraformer-bilingual-zh-en"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL_NAME}.tar.bz2"


def ensure_model(cache_dir: Path) -> Path:
    model_dir = cache_dir / MODEL_NAME
    ok_marker = model_dir / ".extracted.ok"
    if ok_marker.is_file() and (model_dir / "tokens.txt").is_file() and (model_dir / "encoder.onnx").is_file():
        return model_dir

    # Clean any partial/truncated directory from a previous failed extraction (e.g. disk full)
    if model_dir.exists() and not ok_marker.is_file():
        print(f"[paraformer] Removing incomplete model dir {model_dir} ...")
        shutil.rmtree(model_dir, ignore_errors=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f"{MODEL_NAME}.tar.bz2"
    tmp_archive = cache_dir / f"{MODEL_NAME}.tar.bz2.part"
    if not archive.is_file():
        print(f"[paraformer] Downloading {MODEL_URL} ...")
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp_archive)
            tmp_archive.replace(archive)
        except BaseException:
            tmp_archive.unlink(missing_ok=True)
            raise
    print(f"[paraformer] Extracting {archive} ...")
    try:
        if shutil.which("tar") is not None:
            bz2_prog = shutil.which("lbzip2") or shutil.which("pbzip2")
            tar_cmd = ["tar", "-I", bz2_prog, "-xf", str(archive), "-C", str(cache_dir)] if bz2_prog else ["tar", "-xjf", str(archive), "-C", str(cache_dir)]
            subprocess.run(tar_cmd, check=True)
        else:
            with tarfile.open(archive, "r:bz2") as tf:
                try:
                    tf.extractall(cache_dir, filter="data")
                except TypeError:
                    tf.extractall(cache_dir)
    except BaseException:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise
    archive.unlink(missing_ok=True)
    if not (model_dir / "tokens.txt").is_file() or not (model_dir / "encoder.onnx").is_file():
        shutil.rmtree(model_dir, ignore_errors=True)
        raise FileNotFoundError(f"Expected model files missing in {model_dir}")
    ok_marker.write_text("ok\n", encoding="utf-8")
    return model_dir


def decode_online(
    recognizer: sherpa_onnx.OnlineRecognizer,
    samples: np.ndarray,
    sr: int,
    chunk_ms: float,
    tail_pad_sec: float,
) -> tuple[str, dict[str, Any]]:
    audio_sec = len(samples) / float(sr)
    chunk_samples = max(1, int(round(sr * (chunk_ms / 1000.0))))
    tail = np.zeros(int(tail_pad_sec * sr), dtype=np.float32)

    tracker = StreamingDelayTracker(audio_duration_sec=audio_sec, algo_delay_ms=chunk_ms)
    stream = recognizer.create_stream()
    prev_text = ""

    for start in range(0, len(samples), chunk_samples):
        chunk = samples[start : start + chunk_samples]
        if len(chunk) == 0:
            break
        chunk_sec = len(chunk) / float(sr)
        t0 = time.perf_counter()
        stream.accept_waveform(sr, chunk)
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        cur_text = str(recognizer.get_result(stream)).strip()
        t1 = time.perf_counter()
        has_new = bool(cur_text) and cur_text != prev_text
        if has_new:
            prev_text = cur_text
        tracker.on_chunk(chunk_audio_sec=chunk_sec, compute_sec=(t1 - t0), has_new_text=has_new)

    t0 = time.perf_counter()
    if len(tail) > 0:
        stream.accept_waveform(sr, tail)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    final_text = str(recognizer.get_result(stream)).strip()
    t1 = time.perf_counter()
    tracker.on_finalize(compute_sec=(t1 - t0), has_new_text=(bool(final_text) and final_text != prev_text))

    return final_text, tracker.summary()


def decode_delayed(
    recognizer: sherpa_onnx.OnlineRecognizer,
    samples: np.ndarray,
    sr: int,
    chunk_ms: float,
    tail_pad_sec: float,
    hold_tokens: int,
    stable_updates: int,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Native incremental Paraformer streaming with Stability + Holdback commit policy."""
    audio_sec = len(samples) / float(sr)
    endpoints = chunk_endpoints_samples(len(samples), sample_rate=sr, chunk_ms=chunk_ms)
    tail = np.zeros(int(tail_pad_sec * sr), dtype=np.float32)

    ctrl = StabilityHoldbackController(
        audio_duration_sec=audio_sec,
        hold_tokens=hold_tokens,
        stable_updates=stable_updates,
        chunk_ms=chunk_ms,
    )
    stream = recognizer.create_stream()
    prev_end = 0
    for end in endpoints:
        is_final = end == len(samples)
        received_s = end / float(sr)
        chunk = samples[prev_end:end]
        t0 = time.perf_counter()
        if len(chunk) > 0:
            stream.accept_waveform(sr, chunk)
        if is_final:
            if len(tail) > 0:
                stream.accept_waveform(sr, tail)
            stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        cur_text = str(recognizer.get_result(stream)).strip()
        compute_s = time.perf_counter() - t0

        safe_text = reconcile_monotonic_prefix("".join(ctrl.committed), cur_text)
        units = list(safe_text)
        ctrl.update(
            current_units=units,
            received_s=received_s,
            compute_s=compute_s,
            is_final=is_final,
            unit_texts=units,
        )
        prev_end = end

    final_text = "".join(ctrl.committed).strip()
    return final_text, ctrl.timing_stats(), ctrl.trace_record("", final_text)


def decode_full(
    recognizer: sherpa_onnx.OnlineRecognizer,
    samples: np.ndarray,
    sr: int,
    tail_pad_sec: float,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Single full-utterance pass + final-flush commit trace for `full` stride ablation."""
    audio_sec = len(samples) / float(sr)
    tail = np.zeros(int(tail_pad_sec * sr), dtype=np.float32)
    t0 = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, samples)
    if len(tail) > 0:
        stream.accept_waveform(sr, tail)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = str(recognizer.get_result(stream)).strip()
    proc_sec = time.perf_counter() - t0
    delay_ms = proc_sec * 1000.0
    stats = {
        "proc_sec": round(proc_sec, 6),
        "delay_ms": round(delay_ms, 3),
        "algo_delay_ms": 0.0,
        "compute_tail_delay_ms": round(delay_ms, 3),
        "first_token_delay_ms": round(delay_ms, 3),
        "n_chunks": 1,
        "revised_tokens": 0,
    }
    return text, stats, build_full_utterance_trace("", text, audio_sec, proc_sec)


def _build_run_meta(
    quant: str,
    mode: str,
    delay_policy: str,
    chunk_ms: float | None,
    hold_tokens: int,
    stable_updates: int,
    tail_pad_sec: float,
    num_threads: int,
    provider: str,
    stopped_early: bool,
) -> dict[str, Any]:
    model_label = f"Paraformer-online-transducer ({mode} pre-trained)"
    if delay_policy == "stability_holdback" and chunk_ms is not None:
        model_label = f"Paraformer-online-transducer (S{stable_updates}+H{hold_tokens} @ {int(chunk_ms)}ms)"
    elif delay_policy == "full":
        model_label = "Paraformer-online-transducer (full)"
    return {
        "model": model_label,
        "model_name": MODEL_NAME,
        "quant": quant,
        "precision": f"{quant}-{provider}",
        "mode": mode,
        "delay_policy": delay_policy,
        "chunk_ms": None if delay_policy == "full" else chunk_ms,
        "hold_tokens": hold_tokens if delay_policy == "stability_holdback" else None,
        "stable_updates": stable_updates if delay_policy == "stability_holdback" else None,
        "tail_pad_sec": tail_pad_sec,
        "num_threads": num_threads,
        "provider": provider,
        "stopped_early_deadline": stopped_early,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sherpa-onnx streaming Paraformer bilingual inference.")
    parser.add_argument("--mode", choices=["online"], default="online")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--multi-stride-out",
        action="append",
        default=[],
        help="Single-pass multi-stride output spec STRIDE=OUT_DIR (repeatable, e.g. full=/a 2000ms=/b 500ms=/c 160ms=/d)",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models_cache/paraformer")
    parser.add_argument("--quant", choices=["auto", "fp32", "int8"], default="auto", help="ONNX precision: auto (fp32) | fp32 | int8")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--chunk-ms", type=float, default=160.0, help="Streaming feed chunk duration in ms (online/delayed)")
    parser.add_argument("--delay-policy", choices=["none", "stability_holdback", "full"], default="none")
    parser.add_argument("--hold-tokens", type=int, default=3, help="Trailing holdback H for stability_holdback")
    parser.add_argument("--stable-updates", type=int, default=2, help="Consecutive stable updates S for stability_holdback")
    parser.add_argument("--tail-pad-sec", type=float, default=0.66, help="Trailing silence padding for final CIF flush")
    parser.add_argument("--deadline-epoch", type=float, default=None, help="Unix timestamp hard-exit deadline (or BENCH_DEADLINE_EPOCH env)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    deadline_epoch = resolve_deadline_epoch(args.deadline_epoch)

    multi_strides = parse_multi_stride_specs(args.multi_stride_out)
    if not multi_strides and args.out_dir is None:
        parser.error("Provide either --out-dir or one or more --multi-stride-out STRIDE=OUT_DIR")

    provider = resolve_sherpa_provider(args.provider, sherpa_onnx)
    quant = "fp32" if args.quant == "auto" else args.quant
    if provider == "cuda" and quant == "int8":
        print(
            "[paraformer] WARNING: encoder.int8.onnx uses dynamic int8 ops that fall back to CPU under CUDA. "
            "Use --quant fp32 for native T4 GPU acceleration.",
            flush=True,
        )

    model_dir = ensure_model(args.cache_dir)
    enc_file = "encoder.int8.onnx" if quant == "int8" else "encoder.onnx"
    dec_file = "decoder.int8.onnx" if quant == "int8" else "decoder.onnx"
    print(
        f"[paraformer] Loading {model_dir} (quant={quant}, mode={args.mode}, "
        f"threads={args.num_threads}, provider={provider}) ...",
        flush=True,
    )
    recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=str(model_dir / "tokens.txt"),
        encoder=str(model_dir / enc_file),
        decoder=str(model_dir / dec_file),
        num_threads=args.num_threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=False,
        provider=provider,
    )

    items = load_jsonl(args.dataset)
    if args.max_samples is not None:
        items = items[: args.max_samples]

    if multi_strides:
        done_by_stride: dict[str, dict[str, dict[str, Any]]] = {}
        ckpt_paths: dict[str, Path] = {}
        trace_paths: dict[str, Path] = {}
        for st_name, _cms, out_dir in multi_strides:
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_p = out_dir / "utterance_timings.jsonl"
            trace_p = out_dir / "commit_trace.jsonl"
            if args.no_resume:
                if ckpt_p.is_file():
                    ckpt_p.unlink()
                if trace_p.is_file():
                    trace_p.unlink()
            ckpt_paths[st_name] = ckpt_p
            trace_paths[st_name] = trace_p
            done_by_stride[st_name] = load_checkpoint_jsonl(ckpt_p)

        pending = [
            it
            for it in items
            if any(str(it["key"]) not in done_by_stride[st_name] for st_name, _, _ in multi_strides)
        ]

        # Warmup ONNX Runtime / CUDA kernels once (excluded from benchmark timing)
        if pending:
            wp0 = resolve_wav_path(pending[0]["wav"], args.wav_root)
            s0, sr0 = read_audio_float32_16k(wp0)
            _ = decode_full(recognizer, s0[: min(len(s0), sr0)], sr0, args.tail_pad_sec)

        stride_tag = "+".join(st_name for st_name, _, _ in multi_strides)
        desc = f"Paraformer ({args.mode}, {stride_tag}, {quant}/{provider})"
        stopped_early = False
        for it in iter_progress(pending, desc=desc, unit="utt"):
            if deadline_reached(deadline_epoch):
                stopped_early = True
                min_done = min(len(done_by_stride[st_name]) for st_name, _, _ in multi_strides)
                print(
                    f"[paraformer] Deadline reached ({min_done}/{len(items)} utts done across {stride_tag}); "
                    "flushing resumable state and exiting cleanly.",
                    flush=True,
                )
                break
            key = str(it["key"])
            wav_path = resolve_wav_path(it["wav"], args.wav_root)
            if not wav_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {wav_path}")
            t_load0 = time.perf_counter()
            samples, sr = read_audio_float32_16k(wav_path)
            data_load_sec = time.perf_counter() - t_load0
            audio_sec = len(samples) / float(sr)

            needed = [(st_name, cms) for st_name, cms, _ in multi_strides if key not in done_by_stride[st_name]]
            decoded = decode_online_multi_stride(
                recognizer,
                samples,
                sr,
                args.tail_pad_sec,
                needed,
                args.hold_tokens,
                args.stable_updates,
            )
            for st_name, _cms in needed:
                text, stats, trace = decoded[st_name]
                trace["key"] = key
                append_trace_jsonl(trace_paths[st_name], trace)
                rec = {
                    "key": key,
                    "text": text,
                    "audio_sec": round(audio_sec, 6),
                    "data_load_sec": round(data_load_sec, 6),
                    **stats,
                }
                append_checkpoint_jsonl(ckpt_paths[st_name], rec)
                done_by_stride[st_name][key] = rec

        for st_name, cms, out_dir in multi_strides:
            dpol = "full" if cms is None else "stability_holdback"
            run_meta = _build_run_meta(
                quant=quant,
                mode=args.mode,
                delay_policy=dpol,
                chunk_ms=cms,
                hold_tokens=args.hold_tokens,
                stable_updates=args.stable_updates,
                tail_pad_sec=args.tail_pad_sec,
                num_threads=args.num_threads,
                provider=provider,
                stopped_early=stopped_early,
            )
            timing = summarize_and_save_run(out_dir, run_meta, items, done_by_stride[st_name])
            delay_str = f"{timing['delay_ms']:.1f}ms" if timing["delay_ms"] is not None else "n/a"
            print(
                f"[paraformer] Finished ({args.mode}, {st_name}, {quant}/{provider}): "
                f"utts={timing['num_utterances']}/{len(items)}, "
                f"proc={timing['processing_time_sec']:.2f}s, load_pct={timing['data_load_pct']}%, "
                f"audio={timing['total_audio_sec']:.2f}s, RTF={timing['rtf']:.4f}, delay={delay_str}",
                flush=True,
            )
        if stopped_early:
            sys.exit(DEADLINE_EXIT_CODE)
        return

    assert args.out_dir is not None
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

    if pending:
        wp0 = resolve_wav_path(pending[0]["wav"], args.wav_root)
        s0, sr0 = read_audio_float32_16k(wp0)
        _ = decode_online(recognizer, s0[: min(len(s0), sr0)], sr0, args.chunk_ms, args.tail_pad_sec)

    desc = (
        f"Paraformer ({args.mode}, {args.delay_policy}, {quant}/{provider})"
        if args.delay_policy != "none"
        else f"Paraformer ({args.mode}, {quant}/{provider})"
    )
    stopped_early = False
    pbar = iter_progress(pending, desc=desc, unit="utt")
    for it in pbar:
        if deadline_reached(deadline_epoch):
            stopped_early = True
            print(
                f"[paraformer] Deadline reached ({len(done_records)}/{len(items)} utts done); "
                "flushing resumable state and exiting cleanly.",
                flush=True,
            )
            break
        key = str(it["key"])
        wav_path = resolve_wav_path(it["wav"], args.wav_root)
        if not wav_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        t_load0 = time.perf_counter()
        samples, sr = read_audio_float32_16k(wav_path)
        data_load_sec = time.perf_counter() - t_load0
        audio_sec = len(samples) / float(sr)

        if args.delay_policy == "stability_holdback":
            text, stats, trace = decode_delayed(
                recognizer, samples, sr, args.chunk_ms, args.tail_pad_sec, args.hold_tokens, args.stable_updates
            )
            trace["key"] = key
            append_trace_jsonl(trace_jsonl, trace)
        elif args.delay_policy == "full":
            text, stats, trace = decode_full(recognizer, samples, sr, args.tail_pad_sec)
            trace["key"] = key
            append_trace_jsonl(trace_jsonl, trace)
        else:
            text, stats = decode_online(recognizer, samples, sr, args.chunk_ms, args.tail_pad_sec)

        rec = {
            "key": key,
            "text": text,
            "audio_sec": round(audio_sec, 6),
            "data_load_sec": round(data_load_sec, 6),
            **stats,
        }
        append_checkpoint_jsonl(ckpt_jsonl, rec)
        done_records[key] = rec

    run_meta = _build_run_meta(
        quant=quant,
        mode=args.mode,
        delay_policy=args.delay_policy,
        chunk_ms=args.chunk_ms,
        hold_tokens=args.hold_tokens,
        stable_updates=args.stable_updates,
        tail_pad_sec=args.tail_pad_sec,
        num_threads=args.num_threads,
        provider=provider,
        stopped_early=stopped_early,
    )
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    delay_str = f"{timing['delay_ms']:.1f}ms" if timing["delay_ms"] is not None else "n/a"
    print(
        f"[paraformer] Finished ({args.mode}, {quant}/{provider}): utts={timing['num_utterances']}/{len(items)}, "
        f"proc={timing['processing_time_sec']:.2f}s, load_pct={timing['data_load_pct']}%, "
        f"audio={timing['total_audio_sec']:.2f}s, RTF={timing['rtf']:.4f}, delay={delay_str}",
        flush=True,
    )
    if stopped_early:
        sys.exit(DEADLINE_EXIT_CODE)


if __name__ == "__main__":
    main()

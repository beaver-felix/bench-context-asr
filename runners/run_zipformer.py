#!/usr/bin/env python3
"""Inference runner for sherpa-onnx-streaming-zipformer-zh-xlarge-int8-2025-06-30.

Runs in isolated `envs/zipformer` uv environment.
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

MODEL_VARIANTS: dict[str, str] = {
    "fp16": "sherpa-onnx-streaming-zipformer-zh-xlarge-fp16-2025-06-30",
    "int8": "sherpa-onnx-streaming-zipformer-zh-xlarge-int8-2025-06-30",
}


def _first_existing(model_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        cand = model_dir / name
        if cand.is_file():
            return cand
    return None


def resolve_model_files(model_dir: Path, quant: str) -> tuple[Path, Path, Path, Path] | None:
    tokens = model_dir / "tokens.txt"
    if quant == "fp16":
        enc = _first_existing(model_dir, ("encoder.amp.onnx", "encoder.fp16.onnx", "encoder.onnx"))
        dec = _first_existing(model_dir, ("decoder.amp.onnx", "decoder.fp16.onnx", "decoder.onnx"))
        joi = _first_existing(model_dir, ("joiner.amp.onnx", "joiner.fp16.onnx", "joiner.onnx"))
    else:
        enc = _first_existing(model_dir, ("encoder.int8.onnx", "encoder.onnx"))
        dec = _first_existing(model_dir, ("decoder.onnx", "decoder.int8.onnx"))
        joi = _first_existing(model_dir, ("joiner.int8.onnx", "joiner.onnx"))
    if tokens.is_file() and enc is not None and dec is not None and joi is not None:
        return tokens, enc, dec, joi
    return None


def _patch_onnx_fp16_to_amp(src_path: Path, dst_path: Path, keep_gemm_conv_fp16: bool = True) -> None:
    """Convert raw FP16 Zipformer ONNX to AMP (FP16 MatMul/Conv weights + FP32 BasicNorm/Swoosh/Softmax).

    Upstream `sherpa-onnx-streaming-zipformer-zh-xlarge-fp16-2025-06-30` casts Pow/Exp/ReduceMean to
    FP16, which overflows FP16 (>65504 -> Inf -> NaN) on CUDA EP and corrupts streaming transcripts.
    Keeping 2D+ MatMul/Conv weights in FP16 preserves native T4 Tensor Cores & 1.4 GB footprint while
    running all norms, activations, attention scores, and caches safely in FP32.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    t0 = time.perf_counter()
    model = onnx.load(str(src_path))
    graph = model.graph

    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    keep_fp16_inits: set[str] = set()
    if keep_gemm_conv_fp16:
        for init in graph.initializer:
            if init.data_type != TensorProto.FLOAT16 or len(init.dims) < 2:
                continue
            users = consumers.get(init.name, [])
            if users and all(
                (u.op_type == "MatMul") or (u.op_type == "Conv" and len(u.input) > 1 and u.input[1] == init.name)
                for u in users
            ):
                keep_fp16_inits.add(init.name)

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT16 and init.name not in keep_fp16_inits:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))

    for node in graph.node:
        if node.op_type in ("Constant", "ConstantOfShape"):
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT

    if keep_fp16_inits:
        new_nodes = []
        for idx, node in enumerate(graph.node):
            if node.op_type in ("MatMul", "Conv") and any(inp in keep_fp16_inits for inp in node.input):
                new_inps = []
                for j, inp in enumerate(node.input):
                    if not inp or inp in keep_fp16_inits:
                        new_inps.append(inp)
                    else:
                        cast_in = f"__amp_in_{idx}_{j}"
                        new_nodes.append(helper.make_node("Cast", [inp], [cast_in], to=TensorProto.FLOAT16))
                        new_inps.append(cast_in)
                orig_out = node.output[0]
                fp16_out = f"__amp_out_{idx}"
                node.input[:] = new_inps
                node.output[0] = fp16_out
                new_nodes.append(node)
                new_nodes.append(helper.make_node("Cast", [fp16_out], [orig_out], to=TensorProto.FLOAT))
            else:
                new_nodes.append(node)
        del graph.node[:]
        graph.node.extend(new_nodes)

    del graph.value_info[:]
    tmp_path = dst_path.with_suffix(".onnx.part")
    try:
        onnx.save(model, str(tmp_path))
        tmp_path.replace(dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    print(
        f"[zipformer] AMP-patched {src_path.name} -> {dst_path.name} "
        f"(fp16_weights={len(keep_fp16_inits)}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def ensure_fp16_amp_safe(model_dir: Path) -> None:
    amp_marker = model_dir / ".amp.ok"
    if (
        amp_marker.is_file()
        and (model_dir / "encoder.amp.onnx").is_file()
        and (model_dir / "decoder.amp.onnx").is_file()
        and (model_dir / "joiner.amp.onnx").is_file()
    ):
        return
    enc_src = model_dir / "encoder.fp16.onnx"
    dec_src = model_dir / "decoder.fp16.onnx"
    joi_src = model_dir / "joiner.fp16.onnx"
    if enc_src.is_file() and not (model_dir / "encoder.amp.onnx").is_file():
        _patch_onnx_fp16_to_amp(enc_src, model_dir / "encoder.amp.onnx", keep_gemm_conv_fp16=True)
    if dec_src.is_file() and not (model_dir / "decoder.amp.onnx").is_file():
        _patch_onnx_fp16_to_amp(dec_src, model_dir / "decoder.amp.onnx", keep_gemm_conv_fp16=False)
    if joi_src.is_file() and not (model_dir / "joiner.amp.onnx").is_file():
        _patch_onnx_fp16_to_amp(joi_src, model_dir / "joiner.amp.onnx", keep_gemm_conv_fp16=False)
    if (
        (model_dir / "encoder.amp.onnx").is_file()
        and (model_dir / "decoder.amp.onnx").is_file()
        and (model_dir / "joiner.amp.onnx").is_file()
    ):
        amp_marker.write_text("ok\n", encoding="utf-8")
        # Reclaim ~1.5 GB disk once AMP-patched graphs are verified on disk.
        for raw_fp16 in (enc_src, dec_src, joi_src):
            raw_fp16.unlink(missing_ok=True)


def ensure_model(cache_dir: Path, quant: str) -> tuple[Path, str, tuple[Path, Path, Path, Path]]:
    model_name = MODEL_VARIANTS[quant]
    model_url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{model_name}.tar.bz2"
    model_dir = cache_dir / model_name
    ok_marker = model_dir / ".extracted.ok"
    existing = resolve_model_files(model_dir, quant)
    if ok_marker.is_file() and existing is not None:
        if quant == "fp16":
            ensure_fp16_amp_safe(model_dir)
            existing = resolve_model_files(model_dir, quant)
            assert existing is not None
        return model_dir, model_name, existing

    if model_dir.exists() and not ok_marker.is_file():
        print(f"[zipformer] Removing incomplete model dir {model_dir} ...")
        shutil.rmtree(model_dir, ignore_errors=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f"{model_name}.tar.bz2"
    tmp_archive = cache_dir / f"{model_name}.tar.bz2.part"
    if not archive.is_file():
        print(f"[zipformer] Downloading {model_url} ...")
        try:
            urllib.request.urlretrieve(model_url, tmp_archive)
            tmp_archive.replace(archive)
        except BaseException:
            tmp_archive.unlink(missing_ok=True)
            raise
    print(f"[zipformer] Extracting {archive} ...")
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
    if quant == "fp16":
        ensure_fp16_amp_safe(model_dir)
    resolved = resolve_model_files(model_dir, quant)
    if resolved is None:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise FileNotFoundError(f"Expected model files missing in {model_dir} (quant={quant})")
    ok_marker.write_text("ok\n", encoding="utf-8")
    return model_dir, model_name, resolved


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

    # Flush tail padding & end-of-stream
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
    """Native incremental streaming with Stability + Holdback commit policy at `chunk_ms` cadence."""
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
    model_name: str,
    quant: str,
    mode: str,
    delay_policy: str,
    chunk_ms: float | None,
    hold_tokens: int,
    stable_updates: int,
    tail_pad_sec: float,
    decoding_method: str,
    num_threads: int,
    provider: str,
    stopped_early: bool,
) -> dict[str, Any]:
    model_label = f"Zipformer-online-transducer ({mode} pre-trained)"
    if delay_policy == "stability_holdback" and chunk_ms is not None:
        model_label = f"Zipformer-online-transducer (S{stable_updates}+H{hold_tokens} @ {int(chunk_ms)}ms)"
    elif delay_policy == "full":
        model_label = "Zipformer-online-transducer (full)"
    return {
        "model": model_label,
        "model_name": model_name,
        "quant": quant,
        "precision": f"{quant}-{provider}",
        "mode": mode,
        "delay_policy": delay_policy,
        "chunk_ms": None if delay_policy == "full" else chunk_ms,
        "hold_tokens": hold_tokens if delay_policy == "stability_holdback" else None,
        "stable_updates": stable_updates if delay_policy == "stability_holdback" else None,
        "tail_pad_sec": tail_pad_sec,
        "decoding_method": decoding_method,
        "num_threads": num_threads,
        "provider": provider,
        "stopped_early_deadline": stopped_early,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sherpa-onnx streaming Zipformer inference.")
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
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models_cache/zipformer")
    parser.add_argument("--quant", choices=["auto", "fp16", "int8"], default="auto", help="Model precision: auto (fp16 on cuda, int8 on cpu) | fp16 | int8")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--decoding-method", type=str, default="greedy_search", choices=["greedy_search", "modified_beam_search"])
    parser.add_argument("--chunk-ms", type=float, default=160.0, help="Streaming chunk duration in ms (online/delayed)")
    parser.add_argument("--delay-policy", choices=["none", "stability_holdback", "full"], default="none")
    parser.add_argument("--hold-tokens", type=int, default=3, help="Trailing holdback H for stability_holdback")
    parser.add_argument("--stable-updates", type=int, default=2, help="Consecutive stable updates S for stability_holdback")
    parser.add_argument("--tail-pad-sec", type=float, default=0.66, help="Trailing silence padding for final flush")
    parser.add_argument("--deadline-epoch", type=float, default=None, help="Unix timestamp hard-exit deadline (or BENCH_DEADLINE_EPOCH env)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    deadline_epoch = resolve_deadline_epoch(args.deadline_epoch)

    multi_strides = parse_multi_stride_specs(args.multi_stride_out)
    if not multi_strides and args.out_dir is None:
        parser.error("Provide either --out-dir or one or more --multi-stride-out STRIDE=OUT_DIR")

    provider = resolve_sherpa_provider(args.provider, sherpa_onnx)
    quant = ("fp16" if provider == "cuda" else "int8") if args.quant == "auto" else args.quant
    if provider == "cuda" and quant == "int8":
        print(
            "[zipformer] WARNING: encoder.int8.onnx uses CPU-only DynamicQuantizeLinear/MatMulInteger ops "
            "and falls back to CPU under CUDA. Use --quant fp16 for native T4 GPU acceleration.",
            flush=True,
        )

    model_dir, model_name, (tokens_path, encoder_path, decoder_path, joiner_path) = ensure_model(args.cache_dir, quant)
    print(
        f"[zipformer] Loading {model_dir} (quant={quant}, mode={args.mode}, "
        f"threads={args.num_threads}, provider={provider}) ...",
        flush=True,
    )
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(tokens_path),
        encoder=str(encoder_path),
        decoder=str(decoder_path),
        joiner=str(joiner_path),
        num_threads=args.num_threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method=args.decoding_method,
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
        out_dirs: dict[str, Path] = {}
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
            out_dirs[st_name] = out_dir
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
        desc = f"Zipformer ({args.mode}, {stride_tag}, {quant}/{provider})"
        stopped_early = False
        for it in iter_progress(pending, desc=desc, unit="utt"):
            if deadline_reached(deadline_epoch):
                stopped_early = True
                min_done = min(len(done_by_stride[st_name]) for st_name, _, _ in multi_strides)
                print(
                    f"[zipformer] Deadline reached ({min_done}/{len(items)} utts done across {stride_tag}); "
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
                model_name=model_name,
                quant=quant,
                mode=args.mode,
                delay_policy=dpol,
                chunk_ms=cms,
                hold_tokens=args.hold_tokens,
                stable_updates=args.stable_updates,
                tail_pad_sec=args.tail_pad_sec,
                decoding_method=args.decoding_method,
                num_threads=args.num_threads,
                provider=provider,
                stopped_early=stopped_early,
            )
            timing = summarize_and_save_run(out_dir, run_meta, items, done_by_stride[st_name])
            delay_str = f"{timing['delay_ms']:.1f}ms" if timing["delay_ms"] is not None else "n/a"
            print(
                f"[zipformer] Finished ({args.mode}, {st_name}, {quant}/{provider}): "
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

    # Warmup ONNX Runtime session once (excluded from benchmark timing)
    if pending:
        wp0 = resolve_wav_path(pending[0]["wav"], args.wav_root)
        s0, sr0 = read_audio_float32_16k(wp0)
        _ = decode_online(recognizer, s0[: min(len(s0), sr0)], sr0, args.chunk_ms, args.tail_pad_sec)

    desc = (
        f"Zipformer ({args.mode}, {args.delay_policy}, {quant}/{provider})"
        if args.delay_policy != "none"
        else f"Zipformer ({args.mode}, {quant}/{provider})"
    )
    stopped_early = False
    pbar = iter_progress(pending, desc=desc, unit="utt")
    for it in pbar:
        if deadline_reached(deadline_epoch):
            stopped_early = True
            print(
                f"[zipformer] Deadline reached ({len(done_records)}/{len(items)} utts done); "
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
        model_name=model_name,
        quant=quant,
        mode=args.mode,
        delay_policy=args.delay_policy,
        chunk_ms=args.chunk_ms,
        hold_tokens=args.hold_tokens,
        stable_updates=args.stable_updates,
        tail_pad_sec=args.tail_pad_sec,
        decoding_method=args.decoding_method,
        num_threads=args.num_threads,
        provider=provider,
        stopped_early=stopped_early,
    )
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    delay_str = f"{timing['delay_ms']:.1f}ms" if timing["delay_ms"] is not None else "n/a"
    print(
        f"[zipformer] Finished ({args.mode}, {quant}/{provider}): utts={timing['num_utterances']}/{len(items)}, "
        f"proc={timing['processing_time_sec']:.2f}s, load_pct={timing['data_load_pct']}%, "
        f"audio={timing['total_audio_sec']:.2f}s, RTF={timing['rtf']:.4f}, delay={delay_str}",
        flush=True,
    )
    if stopped_early:
        sys.exit(DEADLINE_EXIT_CODE)


if __name__ == "__main__":
    main()

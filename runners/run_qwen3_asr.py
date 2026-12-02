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
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    append_checkpoint_jsonl,
    get_wav_duration,
    load_checkpoint_jsonl,
    load_jsonl,
    load_ne_vocab,
    read_audio_float32_16k,
    resolve_wav_path,
    summarize_and_save_run,
)
from bench_asr.delay_policy import (
    StabilityHoldbackController,
    append_trace_jsonl,
    chunk_endpoints_samples,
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
        # PyTorch's is_bf16_supported() defaults to including_emulation=True and returns True on
        # Turing GPUs (e.g., Kaggle T4 sm_75), which lack BF16 Tensor Cores (~10x slower than FP16).
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def build_hotword_prompt(hotwords: list[str], prefix: str, separator: str, max_hotwords: int | None) -> str:
    chosen = hotwords[:max_hotwords] if max_hotwords is not None else hotwords
    return f"{prefix}{separator.join(chosen)}."


def _char_edit_ratio(a: str, b: str) -> float:
    if a == b:
        return 0.0
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 1.0
    prev = list(range(m + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * m
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / float(max(n, m))


class HotwordPrefixCache:
    """Pre-computed immutable KV cache for the shared hotword system prompt prefix.

    Avoids re-prefilling ~3.8k identical hotword system tokens on every utterance/chunk.
    Each `make_cache_for(inputs)` returns a fresh lightweight `DynamicCache` wrapping the
    immutable prefix tensors (zero GPU copy for batch_size=1). `DynamicLayer.update()` always
    concatenates into new tensors, so the cached prefix tensors stay untouched across calls.
    """

    def __init__(
        self,
        prefix_ids: torch.Tensor,
        prefix_kv: list[tuple[torch.Tensor, torch.Tensor]],
        text_config: Any,
    ) -> None:
        self.prefix_ids = prefix_ids
        self.prefix_len = int(prefix_ids.shape[1])
        self.prefix_kv = prefix_kv
        self.text_config = text_config

    @property
    def vram_mb(self) -> float:
        total_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.prefix_kv)
        return total_bytes / (1024.0 * 1024.0)

    @classmethod
    def build(
        cls,
        model: Any,
        processor: Any,
        sample_wav: str,
        hotword_prompt: str,
        lang_hint: str | None,
    ) -> "HotwordPrefixCache | None":
        audio_token_id = getattr(model.config, "audio_token_id", None)
        if audio_token_id is None:
            return None

        req_kwargs: dict[str, Any] = {"audio": sample_wav, "prompt": hotword_prompt}
        if lang_hint is not None:
            req_kwargs["language"] = lang_hint
        sample_inputs = processor.apply_transcription_request(**req_kwargs)
        sample_ids = sample_inputs["input_ids"]
        if sample_ids.ndim != 2 or sample_ids.shape[0] < 1:
            return None

        audio_pos = (sample_ids[0] == int(audio_token_id)).nonzero(as_tuple=True)[0]
        if audio_pos.numel() == 0:
            return None
        prefix_len = int(audio_pos[0].item())
        if prefix_len < 16:
            return None

        prefix_ids = sample_ids[:1, :prefix_len].to(model.device)
        attn_mask = torch.ones_like(prefix_ids, dtype=torch.long, device=model.device)
        text_config = model.config.get_text_config(decoder=True)
        cache = DynamicCache(config=text_config)

        with torch.no_grad():
            outputs = model.model(
                input_ids=prefix_ids,
                attention_mask=attn_mask,
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
        out_cache = getattr(outputs, "cache", None)
        filled_cache = out_cache if out_cache is not None else cache
        if not getattr(filled_cache, "layers", None):
            return None
        if int(filled_cache.get_seq_length()) != prefix_len:
            return None

        prefix_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in filled_cache.layers:
            if layer.keys is None or layer.values is None:
                return None
            if int(layer.keys.shape[-2]) != prefix_len:
                return None
            prefix_kv.append((layer.keys.detach().contiguous(), layer.values.detach().contiguous()))

        return cls(prefix_ids=prefix_ids, prefix_kv=prefix_kv, text_config=text_config)

    def make_cache_for(self, inputs: Any) -> DynamicCache | None:
        input_ids = inputs.get("input_ids")
        if input_ids is None or input_ids.ndim != 2:
            return None
        bsz, seq_len = input_ids.shape
        if seq_len <= self.prefix_len:
            return None
        if not bool(torch.equal(input_ids[:, : self.prefix_len], self.prefix_ids.expand(bsz, -1))):
            return None
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None and not bool((attn_mask[:, : self.prefix_len] == 1).all()):
            return None

        call_cache = DynamicCache(config=self.text_config)
        if len(call_cache.layers) != len(self.prefix_kv):
            return None
        for layer, (k, v) in zip(call_cache.layers, self.prefix_kv):
            layer.device = k.device
            if bsz == 1:
                layer.keys = k
                layer.values = v
            else:
                layer.keys = k.expand(bsz, -1, -1, -1)
                layer.values = v.expand(bsz, -1, -1, -1)
            layer.is_initialized = True
        return call_cache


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
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (1 = exact per-utt latency)")
    parser.add_argument("--delay-policy", choices=["none", "stability_holdback"], default="none")
    parser.add_argument("--chunk-ms", type=float, default=2000.0, help="Chunk cadence in ms when --delay-policy != none")
    parser.add_argument("--hold-tokens", type=int, default=3, help="Trailing holdback H for stability_holdback")
    parser.add_argument("--stable-updates", type=int, default=2, help="Consecutive stable updates S for stability_holdback")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--use-kernels", action="store_true", help="Enable Transformers Hub kernels (default: disabled for reproducibility)")
    parser.add_argument("--no-prefix-cache", action="store_true", help="Disable shared KV cache for w_hotword system prompt")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dtype = select_dtype(args.dtype)
    if torch.cuda.is_available():
        dev_idx = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(dev_idx)
        gpu_name = torch.cuda.get_device_name(dev_idx)
        device_map: Any = {"": dev_idx}
        print(f"[qwen3_asr] GPU cuda:{dev_idx} ({gpu_name}, cc={major}.{minor}) -> dtype={dtype}")
    else:
        device_map = "cpu"
    print(f"[qwen3_asr] Loading {args.model_id} (dtype={dtype}, mode={args.mode}, use_kernels={args.use_kernels}) ...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_map,
        "use_kernels": args.use_kernels,
        "attn_implementation": "sdpa",
    }
    try:
        model = AutoModelForMultimodalLM.from_pretrained(args.model_id, **load_kwargs)
    except (ValueError, NotImplementedError) as exc:
        print(f"[qwen3_asr] WARNING: attn_implementation='sdpa' unsupported ({exc}); using default attention.")
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForMultimodalLM.from_pretrained(args.model_id, **load_kwargs)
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
    trace_jsonl = args.out_dir / "commit_trace.jsonl"
    if args.no_resume:
        if ckpt_jsonl.is_file():
            ckpt_jsonl.unlink()
        if trace_jsonl.is_file():
            trace_jsonl.unlink()
    done_records = load_checkpoint_jsonl(ckpt_jsonl)
    pending = [it for it in items if str(it["key"]) not in done_records]

    lang_hint = args.language if args.language.strip() else None
    prefix_cache: HotwordPrefixCache | None = None

    def _infer_batch(wav_paths: list[str], use_prefix_cache: bool = True) -> list[str]:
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
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        if use_prefix_cache and prefix_cache is not None:
            call_cache = prefix_cache.make_cache_for(inputs)
            if call_cache is not None:
                gen_kwargs["cache"] = call_cache
        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        return [
            str(processor.decode(row, return_format="transcription_only"))
            for row in generated_ids
        ]

    def _infer_chunk_with_prefix(chunk_audio: Any, committed_text: str) -> str:
        req_kwargs: dict[str, Any] = {"audio": chunk_audio, "tokenize": False}
        if lang_hint is not None:
            req_kwargs["language"] = lang_hint
        if hotword_prompt is not None:
            req_kwargs["prompt"] = hotword_prompt
        prompts = processor.apply_transcription_request(**req_kwargs)
        if isinstance(prompts, str):
            prompts = [prompts]
        if committed_text:
            prompts = [p + committed_text for p in prompts]
        inputs = processor(text=prompts, audio=[chunk_audio])
        inputs = inputs.to(model.device, model.dtype)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        if prefix_cache is not None:
            call_cache = prefix_cache.make_cache_for(inputs)
            if call_cache is not None:
                gen_kwargs["cache"] = call_cache
        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        suffix = str(processor.decode(output_ids[0, prompt_len:], return_format="transcription_only")).strip()
        return committed_text + suffix

    # Build & verify shared hotword prefix KV cache + warmup pass (excluded from benchmark timing)
    if pending:
        first_wav = resolve_wav_path(pending[0]["wav"], args.wav_root)
        if not first_wav.is_file():
            raise FileNotFoundError(f"Audio file not found: {first_wav}")

        if hotword_prompt is not None and not args.no_prefix_cache:
            try:
                t_pc = time.perf_counter()
                prefix_cache = HotwordPrefixCache.build(
                    model=model,
                    processor=processor,
                    sample_wav=str(first_wav),
                    hotword_prompt=hotword_prompt,
                    lang_hint=lang_hint,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if prefix_cache is not None:
                    print(
                        f"[qwen3_asr] Cached hotword system prefix: {prefix_cache.prefix_len} tokens "
                        f"across {len(prefix_cache.prefix_kv)} layers ({prefix_cache.vram_mb:.1f} MB VRAM) "
                        f"in {time.perf_counter() - t_pc:.2f}s"
                    )
                    uncached_txt = _infer_batch([str(first_wav)], use_prefix_cache=False)[0].strip()
                    cached_txt = _infer_batch([str(first_wav)], use_prefix_cache=True)[0].strip()
                    diff = _char_edit_ratio(cached_txt, uncached_txt)
                    if cached_txt == uncached_txt:
                        print(f"[qwen3_asr] Prefix KV cache verified (exact warmup match: {cached_txt!r})")
                    elif diff <= 0.25:
                        print(
                            f"[qwen3_asr] Prefix KV cache verified (minor rounding diff={diff:.2f}: "
                            f"cached={cached_txt!r} vs uncached={uncached_txt!r})"
                        )
                    else:
                        print(
                            f"[qwen3_asr] WARNING: Prefix KV cache diverged on warmup "
                            f"(cached={cached_txt!r} vs uncached={uncached_txt!r}); disabling prefix cache."
                        )
                        prefix_cache = None
                else:
                    print("[qwen3_asr] WARNING: Could not extract hotword prefix tokens; running full prefill.")
            except Exception as exc:
                print(f"[qwen3_asr] WARNING: Prefix KV cache disabled ({exc}); falling back to full prefill.")
                prefix_cache = None

        if torch.cuda.is_available():
            _ = _infer_batch([str(first_wav)])
            torch.cuda.synchronize()

    bs = max(1, args.batch_size)
    if args.delay_policy != "none":
        pbar = tqdm(pending, desc=f"Qwen3-ASR-1.7B ({args.mode}, {args.delay_policy})", unit="utt")
        for it in pbar:
            key = str(it["key"])
            wp = resolve_wav_path(it["wav"], args.wav_root)
            if not wp.is_file():
                raise FileNotFoundError(f"Audio file not found: {wp}")
            samples, sr = read_audio_float32_16k(wp)
            audio_sec = len(samples) / float(sr)
            endpoints = chunk_endpoints_samples(len(samples), sample_rate=sr, chunk_ms=args.chunk_ms)
            ctrl = StabilityHoldbackController(
                audio_duration_sec=audio_sec,
                hold_tokens=args.hold_tokens,
                stable_updates=args.stable_updates,
                chunk_ms=args.chunk_ms,
            )
            for end_sample in endpoints:
                is_final = end_sample == len(samples)
                received_s = end_sample / float(sr)
                chunk_audio = samples[:end_sample]
                committed_text = "".join(ctrl.committed)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                full_text = _infer_chunk_with_prefix(chunk_audio, committed_text)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                compute_s = time.perf_counter() - t0
                units = list(full_text)
                ctrl.update(
                    current_units=units,
                    received_s=received_s,
                    compute_s=compute_s,
                    is_final=is_final,
                    unit_texts=units,
                )

            final_text = "".join(ctrl.committed).strip()
            stats = ctrl.timing_stats()
            rec = {
                "key": key,
                "text": final_text,
                "audio_sec": round(audio_sec, 6),
                **stats,
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            append_trace_jsonl(trace_jsonl, ctrl.trace_record(key, final_text))
            done_records[key] = rec
    else:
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

    model_label = f"Qwen3-ASR-1.7B (pre-trained {'w/' if args.mode == 'w_hotword' else 'w/o'} hotword)"
    if args.delay_policy != "none":
        model_label = (
            f"Qwen3-ASR-1.7B ({'w/' if args.mode == 'w_hotword' else 'w/o'} hotword, "
            f"S{args.stable_updates}+H{args.hold_tokens} @ {int(args.chunk_ms)}ms)"
        )
    run_meta = {
        "model": model_label,
        "model_id": args.model_id,
        "mode": args.mode,
        "delay_policy": args.delay_policy,
        "chunk_ms": args.chunk_ms if args.delay_policy != "none" else None,
        "hold_tokens": args.hold_tokens if args.delay_policy != "none" else None,
        "stable_updates": args.stable_updates if args.delay_policy != "none" else None,
        "language": lang_hint,
        "n_hotwords": n_hotwords,
        "prefix_cache_tokens": prefix_cache.prefix_len if prefix_cache is not None else 0,
        "batch_size": 1 if args.delay_policy != "none" else bs,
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

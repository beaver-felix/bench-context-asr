#!/usr/bin/env python3
"""Inference runner for CopyNE (conf/copyne-conformer.yaml + pre-trained avg.model).

Runs in isolated `envs/copyne` uv environment.
Supports:
  --mode wo_hotword : Empty NE dict (pure null context `e_0 = empty`, attention beam search)
  --mode w_hotword  : Full `test_ne.vocab` NE dict (`copy_recognize`, copy_threshold=0.9, beam_size=10)
  --delay-policy:
    - none               : Full-utterance offline decoding
    - stability_holdback : Growing-chunk prefix-forced streaming with Stability (S) + Holdback (H)
    - immediate          : Disjoint fixed-window chunk streaming with immediate commit (no delay/holdback)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio as ta
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    DEADLINE_EXIT_CODE,
    append_checkpoint_jsonl,
    deadline_reached,
    iter_progress,
    load_checkpoint_jsonl,
    load_jsonl,
    resolve_deadline_epoch,
    resolve_wav_path,
    summarize_and_save_run,
)
from bench_asr.delay_policy import (
    StabilityHoldbackController,
    append_trace_jsonl,
    build_full_utterance_trace,
    chunk_endpoints_fbank,
    disjoint_chunk_slices_fbank,
)

COPYNE_REPO_URL = "https://github.com/zsLin177/CopyNE.git"
COPYNE_GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1KP6JD7vFNkeo9ZWKba0ToDpQzd4Z1lhT"
SPECIAL_BRACKETS = ("(", ")", "<", ">", "[", "]", "$")
MIN_SUBSAMPLE_FRAMES = 7  # Conv2dSubsampling4 minimum input length (2x Conv2d k=3 s=2)


def ensure_copyne_repo(copyne_dir: Path) -> Path:
    if (copyne_dir / "wenet" / "transformer" / "asr_model.py").is_file():
        return copyne_dir
    copyne_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[copyne] Cloning official CopyNE repo into {copyne_dir} ...")
    subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", COPYNE_REPO_URL, str(copyne_dir)],
        check=True,
    )
    return copyne_dir


def ensure_copyne_checkpoint(weights_dir: Path, explicit_checkpoint: Path | None) -> Path:
    if explicit_checkpoint is not None:
        if not explicit_checkpoint.is_file():
            raise FileNotFoundError(f"Explicit CopyNE checkpoint not found: {explicit_checkpoint}")
        return explicit_checkpoint

    for name in ("avg.model", "best.model"):
        cand = weights_dir / name
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            return cand
        # Also search one level deeper in case gdown created a subfolder
        for nested in weights_dir.glob(f"*/{name}"):
            if nested.is_file() and nested.stat().st_size > 1_000_000:
                return nested

    weights_dir.mkdir(parents=True, exist_ok=True)
    print(f"[copyne] Downloading pre-trained weights from Google Drive into {weights_dir} ...")
    import gdown

    gdown.download_folder(
        url=COPYNE_GDRIVE_FOLDER,
        output=str(weights_dir),
        quiet=True,
        use_cookies=False,
    )

    for name in ("avg.model", "best.model"):
        for cand in weights_dir.rglob(name):
            if cand.is_file() and cand.stat().st_size > 1_000_000:
                return cand
    raise FileNotFoundError(
        f"Could not locate avg.model or best.model under {weights_dir} after download. "
        "Download manually from Google Drive and pass --checkpoint <path>."
    )


def load_checkpoint_state(ckpt_path: Path) -> dict[str, torch.Tensor]:
    try:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except TypeError:
        raw = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise ValueError(f"Unexpected checkpoint object type in {ckpt_path}: {type(raw)}")
    if any(k.startswith("module.") for k in state):
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    return state


def resolve_char_dict(
    state_dict: dict[str, torch.Tensor],
    explicit_char_dict: Path | None,
    copyne_dir: Path,
) -> Path:
    embed_key = "decoder.embed.0.weight"
    ckpt_vocab_size = int(state_dict[embed_key].shape[0]) if embed_key in state_dict else None

    if explicit_char_dict is not None:
        if not explicit_char_dict.is_file():
            raise FileNotFoundError(f"char_dict not found: {explicit_char_dict}")
        return explicit_char_dict

    candidates = [
        ROOT / "data_to_upload" / "multi_char.vocab",
        copyne_dir / "data_to_upload" / "multi_char.vocab",
        ROOT / "data_to_upload" / "aishell_vocab" / "char.vocab",
        copyne_dir / "data_to_upload" / "aishell_vocab" / "char.vocab",
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        with open(cand, "r", encoding="utf-8") as f:
            n_lines = sum(1 for line in f if line.strip())
        if ckpt_vocab_size is None or n_lines == ckpt_vocab_size:
            print(f"[copyne] Matched char_dict={cand} (vocab_size={n_lines})")
            return cand

    raise ValueError(
        f"No char_dict matches checkpoint vocab_size={ckpt_vocab_size}. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def extract_fbank(
    wav_path: Path,
    num_mel_bins: int = 80,
    dither: float = 0.0,
    cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> tuple[torch.Tensor, float]:
    if cache_dir is not None and cache_key:
        cache_file = cache_dir / f"{cache_key}.npz"
        if cache_file.is_file():
            with np.load(cache_file) as data:
                fbank = torch.from_numpy(np.ascontiguousarray(data["fbank"], dtype=np.float32))
                duration_sec = float(data["duration_sec"])
            return fbank, duration_sec

    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float32)
    duration_sec = len(samples) / float(sr)
    waveform = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).unsqueeze(0)
    if sr != 16000:
        waveform = ta.functional.resample(waveform, orig_freq=sr, new_freq=16000)
        sr = 16000
    waveform = waveform * (1 << 15)
    fbank = ta.compliance.kaldi.fbank(
        waveform,
        num_mel_bins=num_mel_bins,
        frame_length=25,
        frame_shift=10,
        dither=dither,
        energy_floor=0.0,
        sample_frequency=sr,
    )
    if cache_dir is not None and cache_key:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{cache_key}.npz"
        tmp_file = cache_dir / f"{cache_key}.{os.getpid()}.tmp.npz"
        np.savez(tmp_file, fbank=fbank.numpy(), duration_sec=np.float64(duration_sec))
        os.replace(tmp_file, cache_file)
    return fbank, duration_sec


def patch_copyne_for_t4(model: Any, enable_sdpa: bool = True) -> dict[str, Any]:
    """Patch CopyNE attention modules for T4 FP16 autocast, inference_mode safety, and SDPA.

    1. Patches `SimpleAttention.forward` so it never creates `requires_grad=True` tensors
       (safe under `@torch.inference_mode()`), preserves FP16/FP32 dtype safety across
       `masked_scatter`, keeps softmax in FP32, and caches `cocoder_w(c_h)` across beam steps.
    2. Patches decoder `MultiHeadedAttention` (exact class, excluding encoder
       `RelPositionMultiHeadedAttention`) to dispatch `F.scaled_dot_product_attention`
       (memory-efficient FP16 kernel on Turing SM 7.5).
    """
    from wenet.transformer.attention import MultiHeadedAttention

    patched_sdpa = 0
    if enable_sdpa and hasattr(F, "scaled_dot_product_attention"):
        def _sdpa_forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: torch.Tensor = torch.ones((0, 0, 0), dtype=torch.bool),
            pos_emb: torch.Tensor = torch.empty(0),
            cache: torch.Tensor = torch.zeros((0, 0, 0, 0)),
        ):
            q, k, v = self.forward_qkv(query, key, value)
            if cache.size(0) > 0:
                key_cache, value_cache = torch.split(cache, cache.size(-1) // 2, dim=-1)
                k = torch.cat([key_cache, k], dim=2)
                v = torch.cat([value_cache, v], dim=2)
            new_cache = torch.cat((k, v), dim=-1)
            attn_mask = mask.unsqueeze(1).bool() if mask.size(2) > 0 else None
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            n_batch = value.size(0)
            x = x.transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
            return self.linear_out(x), new_cache

        for mod in model.modules():
            if type(mod) is MultiHeadedAttention:
                mod.forward = types.MethodType(_sdpa_forward, mod)
                patched_sdpa += 1

    patched_conatt = False
    conatt = getattr(getattr(model, "decoder", None), "conatt", None)
    if conatt is not None and type(conatt).__name__ == "SimpleAttention":
        proj_cache: dict[tuple[int, tuple[int, ...], torch.dtype, bool], torch.Tensor] = {}

        def _fast_simple_att_forward(self, d_h, c_h, need_att_mask, preatt=None):
            batch_size, max_len = d_h.shape[0], d_h.shape[1]
            n_v = c_h.shape[0]
            need_att_d = d_h[need_att_mask]
            projed_d = self.decoder_w(need_att_d)
            cache_key = (c_h.data_ptr(), tuple(c_h.shape), c_h.dtype, torch.is_autocast_enabled())
            projed_c = proj_cache.get(cache_key)
            if projed_c is None:
                projed_c = self.cocoder_w(c_h)
                if len(proj_cache) > 8:
                    proj_cache.clear()
                proj_cache[cache_key] = projed_c
            score = torch.matmul(projed_d, projed_c.transpose(0, 1)) / math.sqrt(self.att_dim)
            all_score = torch.full(
                (batch_size, max_len, n_v),
                -float("inf"),
                dtype=score.dtype,
                device=d_h.device,
            )
            all_score = all_score.masked_scatter(need_att_mask.unsqueeze(-1), score)
            p = torch.softmax(score.float(), dim=-1)
            all_att = torch.zeros(
                (batch_size, max_len, n_v),
                dtype=p.dtype,
                device=d_h.device,
            )
            all_att = all_att.masked_scatter(need_att_mask.unsqueeze(-1), p)
            context_repr = torch.matmul(all_att.to(c_h.dtype), c_h)
            return context_repr, all_att, all_score

        conatt.forward = types.MethodType(_fast_simple_att_forward, conatt)
        patched_conatt = True

    return {"sdpa_layers": patched_sdpa, "conatt_patched": patched_conatt}


def render_token(wid: int, id_to_char: dict[int, str], eos_id: int) -> str:
    if wid == eos_id:
        return ""
    sym = id_to_char.get(wid, "<unk>")
    if sym == "<unk>":
        return "淦"
    if sym in ("<blank>", "<sos/eos>"):
        return ""
    if sym in ("▁", "_"):
        return " "
    for b in SPECIAL_BRACKETS:
        sym = sym.replace(b, "")
    return sym


def decode_ids_to_text(token_ids: list[int], id_to_char: dict[int, str], eos_id: int) -> str:
    chars: list[str] = []
    for wid in token_ids:
        if wid == eos_id:
            break
        chars.append(render_token(wid, id_to_char, eos_id))
    return "".join(chars)


def _trim_ids(raw_ids: list[int], eos_id: int) -> list[int]:
    out: list[int] = []
    for x in raw_ids:
        xi = int(x)
        if xi == eos_id or xi == -1:
            break
        out.append(xi)
    return out


@contextlib.contextmanager
def _prefix_forced_hooks(
    model: Any,
    encoder_out: torch.Tensor,
    encoder_mask: torch.Tensor,
    committed_ids: list[int],
    context_tensor: torch.Tensor,
    use_copy: bool,
    collector: dict[str, Any],
):
    """Reversible runtime hooks enforcing an immutable committed prefix during CopyNE beam search."""
    dec = model.decoder
    old_encoder = model._forward_encoder
    old_step = dec.forward_one_step
    old_build = model.batch_build_hyps
    context_lengths = (
        context_tensor.ne(-1).sum(-1).detach().cpu().tolist()
        if (use_copy and context_tensor.numel() > 0)
        else []
    )
    beam_spans: list[list[tuple[int, int]]] | None = None
    beam_scores: list[float] | None = None
    step_logp_ref: list[torch.Tensor | None] = [None]

    def cached_encoder(self, *args, **kwargs):
        return encoder_out, encoder_mask

    def forced_step(self, memory, memory_mask, tgt, tgt_mask, cache=None, context=None, **kwargs):
        step_idx = tgt.shape[1] - 1
        logp, new_cache = old_step(memory, memory_mask, tgt, tgt_mask, cache, context, **kwargs)
        if step_idx < len(committed_ids):
            logp = torch.full_like(logp, -float("inf"))
            logp[:, committed_ids[step_idx]] = 0.0
        step_logp_ref[0] = logp
        return logp, new_cache

    def tracked_build(self, best_k_pred, best_hyps_index, real_hyps, real_len, step, ctx_tensor, n_c):
        nonlocal beam_spans, beam_scores
        count = real_hyps.shape[0]
        if beam_spans is None:
            beam_spans = [[] for _ in range(count)]
        if beam_scores is None:
            beam_scores = [0.0] + [-float("inf")] * (count - 1)
        last_tokens = real_hyps.gather(1, (real_len - 1).unsqueeze(1)).squeeze(1)
        ancestors, choices, lens, lasts = (
            torch.stack((best_hyps_index, best_k_pred, real_len, last_tokens)).detach().cpu().tolist()
        )
        lp = step_logp_ref[0]
        chosen_costs = (
            lp[best_hyps_index, best_k_pred].detach().float().cpu().tolist()
            if lp is not None
            else [0.0] * count
        )
        new_spans: list[list[tuple[int, int]]] = []
        new_scores: list[float] = []
        for parent, choice, cost_val in zip(ancestors, choices, chosen_costs):
            spans = beam_spans[parent]
            expand = lens[parent] == step
            finished = lasts[parent] == model.eos and lens[parent] > 1
            new_scores.append(beam_scores[parent] + (0.0 if (not expand or finished) else cost_val))
            if expand and not finished and step - 1 >= len(committed_ids) and choice >= n_c:
                copy_idx = choice - n_c
                if 0 <= copy_idx < len(context_lengths):
                    spans = spans + [(step - 1, step - 1 + context_lengths[copy_idx])]
            new_spans.append(spans)
        beam_spans = new_spans
        beam_scores = new_scores
        res = old_build(best_k_pred, best_hyps_index, real_hyps, real_len, step, ctx_tensor, n_c)
        collector["beam_spans"] = beam_spans
        collector["beam_scores"] = beam_scores
        return res

    try:
        model._forward_encoder = types.MethodType(cached_encoder, model)
        dec.forward_one_step = types.MethodType(forced_step, dec)
        if use_copy:
            model.batch_build_hyps = types.MethodType(tracked_build, model)
        yield
    finally:
        model._forward_encoder = old_encoder
        dec.forward_one_step = old_step
        model.batch_build_hyps = old_build


@torch.inference_mode()
def infer_copyne_delayed(
    model: Any,
    wav_path: Path,
    num_mel_bins: int,
    dither: float,
    mode: str,
    beam_size: int,
    copy_threshold: float,
    context_repr: torch.Tensor,
    context_tensor: torch.Tensor,
    id_to_char: dict[int, str],
    eos_id: int,
    device: torch.device,
    chunk_ms: float,
    hold_tokens: int,
    stable_updates: int,
    use_fp16: bool = False,
    fbank_cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> tuple[str, float, dict[str, Any], dict[str, Any]]:
    """Run growing-prefix Stability + Holdback delayed decoding on one utterance."""
    t_feat0 = time.perf_counter()
    fbank, duration_sec = extract_fbank(
        wav_path,
        num_mel_bins=num_mel_bins,
        dither=dither,
        cache_dir=fbank_cache_dir,
        cache_key=cache_key,
    )
    fbank_dev = fbank.to(device, non_blocking=(device.type == "cuda"))
    feat_sec = time.perf_counter() - t_feat0

    total_frames = int(fbank_dev.shape[0])
    endpoints = chunk_endpoints_fbank(total_frames, frame_shift_ms=10.0, frame_length_ms=25.0, chunk_ms=chunk_ms)
    ctrl = StabilityHoldbackController(
        audio_duration_sec=duration_sec,
        hold_tokens=hold_tokens,
        stable_updates=stable_updates,
        chunk_ms=chunk_ms,
    )
    use_copy = mode == "w_hotword"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if (use_fp16 and device.type == "cuda")
        else contextlib.nullcontext()
    )

    for idx, end_frame in enumerate(endpoints):
        is_final = end_frame == total_frames
        received_s = duration_sec if is_final else ((end_frame - 1) * 10.0 + 25.0) / 1000.0
        speech = fbank_dev[:end_frame].unsqueeze(0)
        lengths = torch.tensor([end_frame], dtype=torch.int32, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with amp_ctx:
            enc_out, enc_mask = model._forward_encoder(
                speech,
                lengths,
                decoding_chunk_size=-1,
                num_decoding_left_chunks=-1,
                simulate_streaming=False,
            )
            committed_ids = [int(x) for x in ctrl.committed]
            collector: dict[str, Any] = {}
            if len(committed_ids) >= enc_out.size(1):
                hyp_ids = list(committed_ids)
                copy_spans: list[tuple[int, int]] = []
            else:
                with _prefix_forced_hooks(
                    model, enc_out, enc_mask, committed_ids, context_tensor, use_copy, collector
                ):
                    dummy_speech = enc_out.new_zeros((1, 1, 1))
                    dummy_len = torch.ones(1, dtype=torch.int32, device=device)
                    if use_copy:
                        hyps, _ = model.copy_recognize(
                            dummy_speech,
                            dummy_len,
                            beam_size=beam_size,
                            context=context_repr,
                            context_tensor=context_tensor,
                            copy_threshold=copy_threshold,
                        )
                    else:
                        hyps, _ = model.recognize(
                            dummy_speech,
                            dummy_len,
                            beam_size=beam_size,
                            context=context_repr,
                            context_tensor=context_tensor,
                        )
                hyp_ids = _trim_ids(hyps[0].tolist(), eos_id)
                if hyp_ids[: len(committed_ids)] != committed_ids:
                    hyp_ids = committed_ids + hyp_ids[len(committed_ids) :]
                scores = collector.get("beam_scores") or []
                spans_list = collector.get("beam_spans") or []
                if scores and spans_list:
                    best_b = max(range(len(scores)), key=scores.__getitem__)
                    copy_spans = spans_list[best_b]
                else:
                    copy_spans = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        compute_s = (time.perf_counter() - t0) + (feat_sec if idx == 0 else 0.0)

        unit_texts = [render_token(wid, id_to_char, eos_id) for wid in hyp_ids]
        ctrl.update(
            current_units=hyp_ids,
            received_s=received_s,
            compute_s=compute_s,
            is_final=is_final,
            unit_texts=unit_texts,
            protected_spans=copy_spans,
        )

    final_ids = [int(x) for x in ctrl.committed]
    final_text = decode_ids_to_text(final_ids, id_to_char, eos_id)
    stats = ctrl.timing_stats()
    stats["data_load_sec"] = round(feat_sec, 6)
    return final_text, duration_sec, stats, ctrl.trace_record("", final_text)


@torch.inference_mode()
def infer_copyne_immediate(
    model: Any,
    wav_path: Path,
    num_mel_bins: int,
    dither: float,
    mode: str,
    beam_size: int,
    copy_threshold: float,
    context_repr: torch.Tensor,
    context_tensor: torch.Tensor,
    id_to_char: dict[int, str],
    eos_id: int,
    device: torch.device,
    chunk_ms: float,
    use_fp16: bool = False,
    fbank_cache_dir: Path | None = None,
    cache_key: str | None = None,
) -> tuple[str, float, dict[str, Any], dict[str, Any]]:
    """Run disjoint fixed-window non-overlapping chunk streaming with immediate commit (no holdback/stability delay)."""
    t_feat0 = time.perf_counter()
    fbank, duration_sec = extract_fbank(
        wav_path,
        num_mel_bins=num_mel_bins,
        dither=dither,
        cache_dir=fbank_cache_dir,
        cache_key=cache_key,
    )
    fbank_dev = fbank.to(device, non_blocking=(device.type == "cuda"))
    feat_sec = time.perf_counter() - t_feat0

    total_frames = int(fbank_dev.shape[0])
    slices = disjoint_chunk_slices_fbank(
        total_frames,
        frame_shift_ms=10.0,
        frame_length_ms=25.0,
        chunk_ms=chunk_ms,
        min_frames=MIN_SUBSAMPLE_FRAMES,
    )
    ctrl = StabilityHoldbackController(
        audio_duration_sec=duration_sec,
        hold_tokens=0,
        stable_updates=1,
        chunk_ms=chunk_ms,
    )
    use_copy = mode == "w_hotword"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if (use_fp16 and device.type == "cuda")
        else contextlib.nullcontext()
    )

    if not slices:
        ctrl.update(
            current_units=[],
            received_s=duration_sec,
            compute_s=feat_sec,
            is_final=True,
            unit_texts=[],
        )
    else:
        all_committed_ids: list[int] = []
        for idx, (start_frame, end_frame) in enumerate(slices):
            is_final = end_frame == total_frames
            received_s = (
                duration_sec
                if is_final
                else min(duration_sec, ((end_frame - 1) * 10.0 + 25.0) / 1000.0)
            )
            n_frames = end_frame - start_frame
            if n_frames < MIN_SUBSAMPLE_FRAMES:
                # Trailing sub-frame fragment (<75ms) cannot pass Conv2dSubsampling4; emit 0 tokens without peeking.
                chunk_ids: list[int] = []
                dec_sec = 0.0
            else:
                speech = fbank_dev[start_frame:end_frame].unsqueeze(0)
                lengths = torch.tensor([n_frames], dtype=torch.int32, device=device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with amp_ctx:
                    if use_copy:
                        hyps, _ = model.copy_recognize(
                            speech,
                            lengths,
                            beam_size=beam_size,
                            context=context_repr,
                            context_tensor=context_tensor,
                            copy_threshold=copy_threshold,
                        )
                    else:
                        hyps, _ = model.recognize(
                            speech,
                            lengths,
                            beam_size=beam_size,
                            context=context_repr,
                            context_tensor=context_tensor,
                        )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dec_sec = time.perf_counter() - t0
                chunk_ids = _trim_ids(hyps[0].tolist(), eos_id)

            compute_s = dec_sec + (feat_sec if idx == 0 else 0.0)
            all_committed_ids.extend(chunk_ids)
            unit_texts = [render_token(wid, id_to_char, eos_id) for wid in all_committed_ids]
            ctrl.update(
                current_units=all_committed_ids,
                received_s=received_s,
                compute_s=compute_s,
                is_final=is_final,
                unit_texts=unit_texts,
            )

    final_ids = [int(x) for x in ctrl.committed]
    final_text = decode_ids_to_text(final_ids, id_to_char, eos_id)
    stats = ctrl.timing_stats()
    stats["data_load_sec"] = round(feat_sec, 6)
    return final_text, duration_sec, stats, ctrl.trace_record("", final_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CopyNE pre-trained conformer inference.")
    parser.add_argument("--mode", choices=["wo_hotword", "w_hotword"], required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset JSONL (test-ne.json / test_addne.json)")
    parser.add_argument("--ne-vocab", type=Path, default=ROOT / "data_to_upload/aishell_vocab/test_ne.vocab")
    parser.add_argument("--wav-root", type=Path, default=None, help="Optional root overriding JSON wav prefix")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--copyne-dir", type=Path, default=ROOT / "third_party/CopyNE")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "models_cache/copyne")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit path to avg.model")
    parser.add_argument("--config", type=Path, default=None, help="YAML config (default: conf/copyne-conformer.yaml)")
    parser.add_argument("--char-dict", type=Path, default=None, help="Char vocab file (auto-matched if omitted)")
    parser.add_argument("--cmvn", type=Path, default=ROOT / "data_to_upload/aishell1_global_cmvn_mel80")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--copy-threshold", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (1 = exact per-utt latency; >1 faster)")
    parser.add_argument(
        "--delay-policy",
        choices=["none", "stability_holdback", "immediate"],
        default="none",
        help="none=full-utterance | stability_holdback=growing-chunk S+H | immediate=disjoint fixed-window no-delay",
    )
    parser.add_argument("--chunk-ms", type=float, default=2000.0, help="Chunk cadence in ms when --delay-policy != none")
    parser.add_argument("--hold-tokens", type=int, default=3, help="Trailing holdback H for stability_holdback")
    parser.add_argument("--stable-updates", type=int, default=2, help="Consecutive stable updates S for stability_holdback")
    parser.add_argument("--emit-trace", action="store_true", help="Emit single-flush commit_trace.jsonl in full-utterance mode")
    parser.add_argument("--dither", type=float, default=0.0, help="Fbank dither (0.0 = deterministic)")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp16", "fp32"],
        help="Compute precision (auto = torch.float16 autocast on CUDA / T4 SM 7.5, fp32 on CPU)",
    )
    parser.add_argument("--no-sdpa", action="store_true", help="Disable F.scaled_dot_product_attention patch in decoder")
    parser.add_argument("--cpu-threads", type=int, default=2, help="PyTorch intra-op CPU threads (2 per GPU on Kaggle 4 vCPUs)")
    parser.add_argument("--fbank-cache-dir", type=Path, default=None, help="Optional /tmp dir to cache extracted 80-mel fbank .npz across strides")
    parser.add_argument("--deadline-epoch", type=float, default=None, help="Unix timestamp hard-exit deadline (or BENCH_DEADLINE_EPOCH env)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    use_fp16 = (args.precision == "fp16" or (args.precision == "auto" and device.type == "cuda"))
    if use_fp16 and device.type != "cuda":
        raise RuntimeError("--precision fp16 requires CUDA device")
    active_precision = "fp16" if use_fp16 else "fp32"

    fbank_cache_dir = args.fbank_cache_dir
    if fbank_cache_dir is None:
        env_cache = os.environ.get("COPYNE_FBANK_CACHE_DIR", "").strip()
        if env_cache:
            fbank_cache_dir = Path(env_cache)
    deadline_epoch = resolve_deadline_epoch(args.deadline_epoch)

    copyne_dir = ensure_copyne_repo(args.copyne_dir)
    if str(copyne_dir) not in sys.path:
        sys.path.insert(0, str(copyne_dir))

    import supar.modules.lstm as supar_lstm
    from supar.utils.fn import pad as supar_pad
    from utils.process import build_context_tensor, read_context_table, read_symbol_table
    from wenet.transformer.asr_model import init_asr_model

    # Upstream CopyNE imports deprecated torch.nn.modules.rnn.apply_permutation; replace directly.
    supar_lstm.apply_permutation = lambda tensor, permutation, dim=1: tensor.index_select(dim, permutation)

    ckpt_path = ensure_copyne_checkpoint(args.weights_dir, args.checkpoint)
    state_dict = load_checkpoint_state(ckpt_path)

    config_path = args.config if args.config is not None else (copyne_dir / "conf" / "copyne-conformer.yaml")
    cmvn_path = args.cmvn if args.cmvn.is_file() else (copyne_dir / "data_to_upload" / "aishell1_global_cmvn_mel80")
    char_dict_path = resolve_char_dict(state_dict, args.char_dict, copyne_dir)

    with open(config_path, "r", encoding="utf-8") as fin:
        configs = yaml.load(fin, Loader=yaml.FullLoader)

    symbol_vocab = read_symbol_table(str(char_dict_path))
    id_to_char = {v: k for k, v in symbol_vocab.items()}
    vocab_size = len(symbol_vocab)
    eos_id = vocab_size - 1
    num_mel_bins = int(configs["dataset_conf"]["fbank_conf"]["num_mel_bins"])

    model_configs = copy.deepcopy(configs)
    model_configs["input_dim"] = num_mel_bins
    model_configs["output_dim"] = vocab_size
    model_configs["cmvn_file"] = str(cmvn_path)
    model_configs["is_json_cmvn"] = True
    model_configs["symbol_table"] = symbol_vocab
    model_configs["att_type"] = "simpleatt"
    model_configs["add_copy_loss"] = True
    model_configs["no_concat"] = False

    print(f"[copyne] Initializing model from {config_path.name} on {device} (precision={active_precision}) ...")
    model = init_asr_model(model_configs)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    patch_info = patch_copyne_for_t4(model, enable_sdpa=(not args.no_sdpa))

    # Build context tensor: empty (pure null context e_0) for wo_hotword, full NE vocab for w_hotword.
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_fp16
        else contextlib.nullcontext()
    )
    with torch.inference_mode():
        if args.mode == "w_hotword":
            ne_vocab_map = read_context_table(str(args.ne_vocab))
            context_tensor = build_context_tensor(ne_vocab_map, symbol_vocab, pad_value=-1).to(device)
            context_repr = model.concoder(context_tensor)
            n_hotwords = len(ne_vocab_map)
        else:
            context_tensor = torch.empty((0, 1), dtype=torch.long, device=device)
            context_repr = model.concoder(context_tensor)
            n_hotwords = 0

    print(
        f"[copyne] Ready: mode={args.mode}, delay_policy={args.delay_policy}, "
        f"chunk_ms={args.chunk_ms if args.delay_policy != 'none' else None}, "
        f"precision={active_precision}, sdpa_layers={patch_info['sdpa_layers']}, "
        f"conatt_cached={patch_info['conatt_patched']}, cpu_threads={args.cpu_threads}, hotwords={n_hotwords}, "
        f"beam_size={args.beam_size}, copy_threshold={args.copy_threshold}, batch_size={args.batch_size}, "
        f"fbank_cache={fbank_cache_dir}"
    )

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

    # Warmup once on first pending utterance and verify active FP16 tensor dtype (zero silent fallback).
    verified_enc_dtype = "none"
    if pending and device.type == "cuda":
        w_key = str(pending[0]["key"])
        w_path = resolve_wav_path(pending[0]["wav"], args.wav_root)
        w_fbank, _ = extract_fbank(
            w_path, num_mel_bins=num_mel_bins, dither=args.dither, cache_dir=fbank_cache_dir, cache_key=w_key
        )
        w_feat = w_fbank.unsqueeze(0).to(device)
        w_len = torch.tensor([w_fbank.size(0)], dtype=torch.int32, device=device)
        with torch.inference_mode(), amp_ctx:
            w_enc, _ = model._forward_encoder(w_feat, w_len, -1, -1, False)
            verified_enc_dtype = str(w_enc.dtype)
            # Confirm torch.float16 is genuinely active on Linear projections (encoder ends with LayerNorm -> fp32).
            w_proj = model.decoder.conatt.decoder_w(w_enc[:, :1, :])
            verified_proj_dtype = str(w_proj.dtype)
            if use_fp16 and w_proj.dtype != torch.float16:
                raise RuntimeError(f"Expected active torch.float16 under autocast, got {w_proj.dtype}")
            if w_proj.dtype == torch.bfloat16:
                raise RuntimeError("Silent BF16 fallback detected — forbidden on Kaggle T4 (SM 7.5)")
            if args.mode == "w_hotword":
                model.copy_recognize(
                    w_feat, w_len, beam_size=args.beam_size, context=context_repr,
                    context_tensor=context_tensor, copy_threshold=args.copy_threshold,
                )
            else:
                model.recognize(
                    w_feat, w_len, beam_size=args.beam_size, context=context_repr,
                    context_tensor=context_tensor,
                )
        torch.cuda.synchronize()
        print(f"[copyne] Warmup verified: active_linear_dtype={verified_proj_dtype}, enc_out_dtype={verified_enc_dtype}")

    bs = max(1, args.batch_size)
    chunk_ms_lbl = f"{int(args.chunk_ms)}" if float(args.chunk_ms).is_integer() else f"{args.chunk_ms:g}"
    stopped_early = False
    if args.delay_policy != "none":
        pbar = iter_progress(pending, desc=f"CopyNE ({args.mode}, {args.delay_policy}, {chunk_ms_lbl}ms)", unit="utt")
        for it in pbar:
            if deadline_reached(deadline_epoch):
                stopped_early = True
                print(
                    f"[copyne] Deadline reached ({len(done_records)}/{len(items)} utts done); "
                    "flushing resumable state and exiting cleanly."
                )
                break
            key = str(it["key"])
            wav_path = resolve_wav_path(it["wav"], args.wav_root)
            if not wav_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {wav_path}")
            if args.delay_policy == "immediate":
                text, dur, stats, trace = infer_copyne_immediate(
                    model=model,
                    wav_path=wav_path,
                    num_mel_bins=num_mel_bins,
                    dither=args.dither,
                    mode=args.mode,
                    beam_size=args.beam_size,
                    copy_threshold=args.copy_threshold,
                    context_repr=context_repr,
                    context_tensor=context_tensor,
                    id_to_char=id_to_char,
                    eos_id=eos_id,
                    device=device,
                    chunk_ms=args.chunk_ms,
                    use_fp16=use_fp16,
                    fbank_cache_dir=fbank_cache_dir,
                    cache_key=key,
                )
            else:
                text, dur, stats, trace = infer_copyne_delayed(
                    model=model,
                    wav_path=wav_path,
                    num_mel_bins=num_mel_bins,
                    dither=args.dither,
                    mode=args.mode,
                    beam_size=args.beam_size,
                    copy_threshold=args.copy_threshold,
                    context_repr=context_repr,
                    context_tensor=context_tensor,
                    id_to_char=id_to_char,
                    eos_id=eos_id,
                    device=device,
                    chunk_ms=args.chunk_ms,
                    hold_tokens=args.hold_tokens,
                    stable_updates=args.stable_updates,
                    use_fp16=use_fp16,
                    fbank_cache_dir=fbank_cache_dir,
                    cache_key=key,
                )
            trace["key"] = key
            rec = {
                "key": key,
                "text": text,
                "audio_sec": round(dur, 6),
                **stats,
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            append_trace_jsonl(trace_jsonl, trace)
            done_records[key] = rec
    else:
        batch_starts = range(0, len(pending), bs)
        pbar = iter_progress(batch_starts, desc=f"CopyNE ({args.mode}, full)", unit="batch")
        for start_idx in pbar:
            if deadline_reached(deadline_epoch):
                stopped_early = True
                print(
                    f"[copyne] Deadline reached ({len(done_records)}/{len(items)} utts done); "
                    "flushing resumable state and exiting cleanly."
                )
                break
            batch_items = pending[start_idx : start_idx + bs]
            fbanks: list[torch.Tensor] = []
            durations: list[float] = []
            keys: list[str] = []

            t_feat0 = time.perf_counter()
            for it in batch_items:
                key = str(it["key"])
                wav_path = resolve_wav_path(it["wav"], args.wav_root)
                if not wav_path.is_file():
                    raise FileNotFoundError(f"Audio file not found: {wav_path}")
                fb, dur = extract_fbank(
                    wav_path,
                    num_mel_bins=num_mel_bins,
                    dither=args.dither,
                    cache_dir=fbank_cache_dir,
                    cache_key=key,
                )
                fbanks.append(fb)
                durations.append(dur)
                keys.append(key)

            audio_feat = supar_pad(fbanks).to(device, non_blocking=(device.type == "cuda"))
            feat_lens = torch.tensor([f.size(0) for f in fbanks], dtype=torch.int32, device=device)
            data_load_batch_sec = time.perf_counter() - t_feat0

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            with torch.inference_mode(), amp_ctx:
                if args.mode == "w_hotword":
                    hyps, _ = model.copy_recognize(
                        audio_feat,
                        feat_lens,
                        beam_size=args.beam_size,
                        context=context_repr,
                        context_tensor=context_tensor,
                        copy_threshold=args.copy_threshold,
                    )
                else:
                    hyps, _ = model.recognize(
                        audio_feat,
                        feat_lens,
                        beam_size=args.beam_size,
                        context=context_repr,
                        context_tensor=context_tensor,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_end = time.perf_counter()

            # Total inference time includes fbank feature load + neural decode.
            total_batch_sec = t_end - t_feat0
            decode_batch_sec = t_end - t_dec0
            per_utt_proc = total_batch_sec / len(batch_items)
            per_utt_load = data_load_batch_sec / len(batch_items)
            per_utt_delay_ms = per_utt_proc * 1000.0

            hyps_list = [h.tolist() for h in hyps]
            for key, dur, hyp_ids in zip(keys, durations, hyps_list):
                text = decode_ids_to_text(hyp_ids, id_to_char, eos_id)
                rec = {
                    "key": key,
                    "text": text,
                    "audio_sec": round(dur, 6),
                    "proc_sec": round(per_utt_proc, 6),
                    "decode_sec": round(decode_batch_sec / len(batch_items), 6),
                    "data_load_sec": round(per_utt_load, 6),
                    "delay_ms": round(per_utt_delay_ms, 3),
                    "algo_delay_ms": 0.0,
                    "compute_tail_delay_ms": round(per_utt_delay_ms, 3),
                    "first_token_delay_ms": round(per_utt_delay_ms, 3),
                }
                append_checkpoint_jsonl(ckpt_jsonl, rec)
                if args.emit_trace:
                    append_trace_jsonl(
                        trace_jsonl,
                        build_full_utterance_trace(key, text, dur, per_utt_proc),
                    )
                done_records[key] = rec

    model_label = f"CopyNE (pre-trained {'w/' if args.mode == 'w_hotword' else 'w/o'} hotword)"
    if args.delay_policy == "immediate":
        model_label = (
            f"CopyNE ({'w/' if args.mode == 'w_hotword' else 'w/o'} hotword, "
            f"immediate @ {chunk_ms_lbl}ms)"
        )
    elif args.delay_policy != "none":
        model_label = (
            f"CopyNE ({'w/' if args.mode == 'w_hotword' else 'w/o'} hotword, "
            f"S{args.stable_updates}+H{args.hold_tokens} @ {chunk_ms_lbl}ms)"
        )
    elif args.emit_trace:
        model_label = f"CopyNE ({'w/' if args.mode == 'w_hotword' else 'w/o'} hotword, full)"
    run_meta: dict[str, Any] = {
        "model": model_label,
        "mode": args.mode,
        "precision": active_precision,
        "sdpa_layers": patch_info["sdpa_layers"],
        "delay_policy": args.delay_policy,
        "chunk_ms": args.chunk_ms if args.delay_policy != "none" else None,
        "hold_tokens": (
            0
            if args.delay_policy == "immediate"
            else (args.hold_tokens if args.delay_policy != "none" else None)
        ),
        "stable_updates": (
            1
            if args.delay_policy == "immediate"
            else (args.stable_updates if args.delay_policy != "none" else None)
        ),
        "checkpoint": str(ckpt_path),
        "config": str(config_path),
        "char_dict": str(char_dict_path),
        "n_hotwords": n_hotwords,
        "beam_size": args.beam_size,
        "copy_threshold": args.copy_threshold if args.mode == "w_hotword" else None,
        "batch_size": 1 if args.delay_policy != "none" else bs,
        "device": str(device),
        "stopped_early_deadline": stopped_early,
    }
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    delay_str = f"{timing['delay_ms']:.1f}ms" if timing["delay_ms"] is not None else "n/a"
    print(
        f"[copyne] Finished ({args.mode}, {active_precision}): utts={timing['num_utterances']}/{len(items)}, "
        f"proc={timing['processing_time_sec']:.2f}s, load_pct={timing['data_load_pct']}%, "
        f"audio={timing['total_audio_sec']:.2f}s, RTF={timing['rtf']:.4f}, delay={delay_str}"
    )
    if stopped_early:
        sys.exit(DEADLINE_EXIT_CODE)


if __name__ == "__main__":
    main()

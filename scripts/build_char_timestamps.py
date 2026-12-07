#!/usr/bin/env python3
"""Precompute shared reference character acoustic end-timestamps using CopyNE CTC Viterbi alignment.

Produces one canonical `char_timestamps.json` per dataset split so ALL models in the
generalized delayed and CopyNE stride ablation benchmarks (CopyNE, Zipformer, Paraformer)
are evaluated against the EXACT SAME character acoustic end times (zero per-model aligner bias).

Run inside `envs/copyne`:
  uv run --project envs/copyne python scripts/build_char_timestamps.py \
    --dataset data_to_upload/aishell_dataset/test-ne.json \
    --wav-root /home/felix/steam/datasets/aishell \
    --out data_to_upload/aishell_dataset/test-ne.char_timestamps.json
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import orjson
import soundfile as sf
import torch
import torchaudio as ta
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "runners") not in sys.path:
    sys.path.insert(0, str(ROOT / "runners"))

from bench_asr.common import iter_progress, load_jsonl, resolve_wav_path
from run_copyne import (
    ensure_copyne_checkpoint,
    ensure_copyne_repo,
    load_checkpoint_state,
    resolve_char_dict,
)


def norm_ref_chars(text: str) -> str:
    out: list[str] = []
    for ch in str(text):
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            ch = chr(cp - 0xFEE0)
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            continue
        out.append(ch.upper())
    return "".join(out)


def ctc_reference_endframes(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> list[int] | None:
    """Exact Viterbi forced alignment over `[blank, y1, blank, y2, ...]` returning end-frame per label."""
    if not labels:
        return []
    t_len = log_probs.shape[0]
    seq = [blank]
    for lab in labels:
        seq.extend([lab, blank])
    s_len = len(seq)
    prev = np.full(s_len, -np.inf, dtype=np.float64)
    prev[0] = log_probs[0, blank]
    if s_len > 1:
        prev[1] = log_probs[0, seq[1]]
    back = np.zeros((t_len, s_len), dtype=np.int8)
    seq_arr = np.asarray(seq, dtype=np.int64)
    can_skip = np.zeros(s_len, dtype=bool)
    can_skip[2:] = (seq_arr[2:] != blank) & (seq_arr[2:] != seq_arr[:-2])

    idx_arr = np.arange(s_len)
    for t in range(1, t_len):
        one = np.concatenate(([-np.inf], prev[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], prev[:-2]))
        two[~can_skip] = -np.inf
        choices = np.stack((prev, one, two))
        jump = choices.argmax(axis=0)
        back[t] = jump
        prev = choices[jump, idx_arr] + log_probs[t, seq_arr]

    end = s_len - 1 if prev[-1] >= prev[-2] else s_len - 2
    if not np.isfinite(prev[end]):
        return None
    ends: list[int | None] = [None] * len(labels)
    for t in range(t_len - 1, -1, -1):
        if end % 2 == 1 and ends[end // 2] is None:
            ends[end // 2] = t
        end -= int(back[t, end])
    if any(x is None for x in ends):
        return None
    return [int(x) for x in ends if x is not None]


def extract_fbank(wav_path: Path, num_mel_bins: int = 80) -> tuple[torch.Tensor, float]:
    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    dur = len(samples) / float(sr)
    waveform = torch.from_numpy(np.ascontiguousarray(samples)).unsqueeze(0)
    if sr != 16000:
        waveform = ta.functional.resample(waveform, sr, 16000)
        sr = 16000
    waveform = waveform * (1 << 15)
    fbank = ta.compliance.kaldi.fbank(
        waveform,
        num_mel_bins=num_mel_bins,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
        energy_floor=0.0,
        sample_frequency=sr,
    )
    return fbank, dur


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared CTC forced-aligned character timestamps.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--copyne-dir", type=Path, default=ROOT / "third_party/CopyNE")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "models_cache/copyne")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--cmvn", type=Path, default=ROOT / "data_to_upload/aishell1_global_cmvn_mel80")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    copyne_dir = ensure_copyne_repo(args.copyne_dir)
    if str(copyne_dir) not in sys.path:
        sys.path.insert(0, str(copyne_dir))

    import supar.modules.lstm as supar_lstm
    from utils.process import read_symbol_table
    from wenet.transformer.asr_model import init_asr_model

    supar_lstm.apply_permutation = lambda tensor, permutation, dim=1: tensor.index_select(dim, permutation)

    ckpt_path = ensure_copyne_checkpoint(args.weights_dir, args.checkpoint)
    state_dict = load_checkpoint_state(ckpt_path)
    config_path = copyne_dir / "conf" / "copyne-conformer.yaml"
    cmvn_path = args.cmvn if args.cmvn.is_file() else (copyne_dir / "data_to_upload" / "aishell1_global_cmvn_mel80")
    char_dict_path = resolve_char_dict(state_dict, None, copyne_dir)

    with open(config_path, "r", encoding="utf-8") as fin:
        configs = yaml.load(fin, Loader=yaml.FullLoader)

    symbol_vocab = read_symbol_table(str(char_dict_path))
    num_mel_bins = int(configs["dataset_conf"]["fbank_conf"]["num_mel_bins"])
    frame_shift = float(configs["dataset_conf"]["fbank_conf"]["frame_shift"])
    frame_length = float(configs["dataset_conf"]["fbank_conf"]["frame_length"])

    model_configs = copy.deepcopy(configs)
    model_configs.update(
        {
            "input_dim": num_mel_bins,
            "output_dim": len(symbol_vocab),
            "cmvn_file": str(cmvn_path),
            "is_json_cmvn": True,
            "symbol_table": symbol_vocab,
            "att_type": "simpleatt",
            "add_copy_loss": True,
            "no_concat": False,
        }
    )
    model = init_asr_model(model_configs)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    rate = int(model.encoder.embed.subsampling_rate)
    right = int(model.encoder.embed.right_context)
    blank_id = int(model.blank_id)

    items = load_jsonl(args.dataset)
    if args.max_samples is not None:
        items = items[: args.max_samples]

    out_map: dict[str, dict] = {}
    aligned_ok = 0
    skipped_oov = 0
    skipped_align = 0

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    env_cache = os.environ.get("COPYNE_FBANK_CACHE_DIR", "").strip()
    fbank_cache_dir = Path(env_cache) if env_cache else None

    for it in iter_progress(items, desc="CTC forced alignment", unit="utt"):
        key = str(it["key"])
        ref_norm = norm_ref_chars(it["txt"])
        # Look up exact or lowercase symbol in CopyNE vocab (some Latin chars may be lowercase)
        label_ids: list[int] = []
        oov = False
        for ch in ref_norm:
            if ch in symbol_vocab:
                label_ids.append(symbol_vocab[ch])
            elif ch.lower() in symbol_vocab:
                label_ids.append(symbol_vocab[ch.lower()])
            else:
                oov = True
                break
        if oov or not label_ids:
            skipped_oov += 1
            continue

        wav_path = resolve_wav_path(it["wav"], args.wav_root)
        fbank, dur = extract_fbank(wav_path, num_mel_bins=num_mel_bins)
        if fbank_cache_dir is not None:
            fbank_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = fbank_cache_dir / f"{key}.npz"
            if not cache_file.is_file():
                tmp_file = fbank_cache_dir / f"{key}.{os.getpid()}.tmp.npz"
                np.savez(tmp_file, fbank=fbank.numpy(), duration_sec=np.float64(dur))
                os.replace(tmp_file, cache_file)
        speech = fbank.unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))
        lengths = torch.tensor([fbank.shape[0]], dtype=torch.int32, device=device)
        with torch.inference_mode(), amp_ctx:
            enc, _ = model._forward_encoder(
                speech,
                lengths,
                decoding_chunk_size=-1,
                num_decoding_left_chunks=-1,
                simulate_streaming=False,
            )
            lp = model.ctc.log_softmax(enc)[0].detach().float().cpu().numpy()

        ends = ctc_reference_endframes(lp, label_ids, blank=blank_id)
        if ends is None:
            skipped_align += 1
            continue

        n_frames = int(fbank.shape[0])
        char_end_s = [
            round((min(n_frames - 1, t * rate + right) * frame_shift + frame_length) / 1000.0, 4)
            for t in ends
        ]
        out_map[key] = {
            "ref_norm": ref_norm,
            "duration_s": round(dur, 4),
            "char_end_s": char_end_s,
        }
        aligned_ok += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(orjson.dumps(out_map))
    print(
        f"[timestamps] Saved {args.out}: aligned={aligned_ok}/{len(items)}, "
        f"skipped_oov={skipped_oov}, skipped_align={skipped_align}, size={args.out.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()

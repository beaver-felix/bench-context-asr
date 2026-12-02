#!/usr/bin/env python3
"""Inference runner for CopyNE (conf/copyne-conformer.yaml + pre-trained avg.model).

Runs in isolated `envs/copyne` uv environment.
Supports:
  --mode wo_hotword : Empty NE dict (pure null context `e_0 = empty`, attention beam search)
  --mode w_hotword  : Full `test_ne.vocab` NE dict (`copy_recognize`, copy_threshold=0.9, beam_size=10)
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio as ta
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bench_asr.common import (
    append_checkpoint_jsonl,
    get_wav_duration,
    load_checkpoint_jsonl,
    load_jsonl,
    resolve_wav_path,
    summarize_and_save_run,
)

COPYNE_REPO_URL = "https://github.com/zsLin177/CopyNE.git"
COPYNE_GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1KP6JD7vFNkeo9ZWKba0ToDpQzd4Z1lhT"
SPECIAL_BRACKETS = ("(", ")", "<", ">", "[", "]", "$")


def ensure_copyne_repo(copyne_dir: Path) -> Path:
    if (copyne_dir / "wenet" / "transformer" / "asr_model.py").is_file():
        return copyne_dir
    copyne_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[copyne] Cloning official CopyNE repo into {copyne_dir} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", COPYNE_REPO_URL, str(copyne_dir)],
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
        quiet=False,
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


def extract_fbank(wav_path: Path, num_mel_bins: int = 80, dither: float = 0.0) -> tuple[torch.Tensor, float]:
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
    return fbank, duration_sec


def decode_ids_to_text(token_ids: list[int], id_to_char: dict[int, str], eos_id: int) -> str:
    chars: list[str] = []
    for wid in token_ids:
        if wid == eos_id:
            break
        sym = id_to_char.get(wid, "<unk>")
        if sym == "<unk>":
            # Exact CopyNE convention (asr.py line 1588) so <unk> counts as substitution error.
            chars.append("淦")
        elif sym in ("<blank>", "<sos/eos>"):
            continue
        else:
            chars.append(sym)
    text = "".join(chars)
    for b in SPECIAL_BRACKETS:
        text = text.replace(b, "")
    return text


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
    parser.add_argument("--dither", type=float, default=0.0, help="Fbank dither (0.0 = deterministic)")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")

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

    print(f"[copyne] Initializing model from {config_path.name} on {device} ...")
    model = init_asr_model(model_configs)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    # Build context tensor: empty (pure null context e_0) for wo_hotword, full NE vocab for w_hotword.
    with torch.no_grad():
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
        f"[copyne] Ready: mode={args.mode}, hotwords={n_hotwords}, "
        f"beam_size={args.beam_size}, copy_threshold={args.copy_threshold}, batch_size={args.batch_size}"
    )

    items = load_jsonl(args.dataset)
    if args.max_samples is not None:
        items = items[: args.max_samples]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_jsonl = args.out_dir / "utterance_timings.jsonl"
    if args.no_resume and ckpt_jsonl.is_file():
        ckpt_jsonl.unlink()
    done_records = load_checkpoint_jsonl(ckpt_jsonl)
    pending = [it for it in items if str(it["key"]) not in done_records]

    # Warmup once on first pending utterance (excluded from benchmark timing)
    if pending and device.type == "cuda":
        w_path = resolve_wav_path(pending[0]["wav"], args.wav_root)
        w_fbank, _ = extract_fbank(w_path, num_mel_bins=num_mel_bins, dither=args.dither)
        w_feat = w_fbank.unsqueeze(0).to(device)
        w_len = torch.tensor([w_fbank.size(0)], dtype=torch.int32, device=device)
        with torch.no_grad():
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

    bs = max(1, args.batch_size)
    pbar = tqdm(range(0, len(pending), bs), desc=f"CopyNE ({args.mode})", unit="batch")
    for start_idx in pbar:
        batch_items = pending[start_idx : start_idx + bs]
        fbanks: list[torch.Tensor] = []
        durations: list[float] = []
        keys: list[str] = []

        t_feat0 = time.perf_counter()
        for it in batch_items:
            wav_path = resolve_wav_path(it["wav"], args.wav_root)
            if not wav_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {wav_path}")
            fb, dur = extract_fbank(wav_path, num_mel_bins=num_mel_bins, dither=args.dither)
            fbanks.append(fb)
            durations.append(dur)
            keys.append(str(it["key"]))

        audio_feat = supar_pad(fbanks).to(device)
        feat_lens = torch.tensor([f.size(0) for f in fbanks], dtype=torch.int32, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        with torch.no_grad():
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

        # Total inference time includes fbank feature extraction + neural decode.
        total_batch_sec = t_end - t_feat0
        decode_batch_sec = t_end - t_dec0
        per_utt_proc = total_batch_sec / len(batch_items)
        # End-of-utterance delay: full batch wall time if batch_size==1, amortized otherwise.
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
                "delay_ms": round(per_utt_delay_ms, 3),
                "algo_delay_ms": 0.0,
                "compute_tail_delay_ms": round(per_utt_delay_ms, 3),
                "first_token_delay_ms": round(per_utt_delay_ms, 3),
            }
            append_checkpoint_jsonl(ckpt_jsonl, rec)
            done_records[key] = rec

    run_meta: dict[str, Any] = {
        "model": f"CopyNE (pre-trained {'w/' if args.mode == 'w_hotword' else 'w/o'} hotword)",
        "mode": args.mode,
        "checkpoint": str(ckpt_path),
        "config": str(config_path),
        "char_dict": str(char_dict_path),
        "n_hotwords": n_hotwords,
        "beam_size": args.beam_size,
        "copy_threshold": args.copy_threshold if args.mode == "w_hotword" else None,
        "batch_size": bs,
        "device": str(device),
    }
    timing = summarize_and_save_run(args.out_dir, run_meta, items, done_records)
    print(
        f"[copyne] Finished ({args.mode}): utts={timing['num_utterances']}, "
        f"proc={timing['processing_time_sec']:.2f}s, audio={timing['total_audio_sec']:.2f}s, "
        f"RTF={timing['rtf']:.4f}, delay={timing['delay_ms']:.1f}ms"
    )


if __name__ == "__main__":
    main()

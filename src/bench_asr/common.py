"""Shared I/O, audio path resolution, checkpointing, and streaming delay utilities.

Kept lightweight (stdlib + orjson, optional numpy/soundfile) so every isolated
model uv environment can import it via PYTHONPATH without dependency clashes.
"""

from __future__ import annotations

import ctypes
import math
import os
import statistics
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import orjson

# Distinct exit code (EX_TEMPFAIL) for clean 11.5h Kaggle session wall-clock exit.
DEADLINE_EXIT_CODE = 75

_NVIDIA_PRELOAD_ORDER: tuple[str, ...] = (
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcurand.so.10",
    "libnvrtc.so.12",
    "libcudnn.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_engines_tensor_ir.so.9",
    "libcudnn_heuristic.so.9",
)
_PRELOADED_CUDA_HANDLES: list[ctypes.CDLL] = []


def find_nvidia_lib_dirs() -> list[Path]:
    """Return installed `nvidia/*/lib` directories inside the active Python environment."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for entry in sys.path:
        if not entry:
            continue
        nv_root = Path(entry) / "nvidia"
        if not nv_root.is_dir():
            continue
        for lib_dir in sorted(nv_root.glob("*/lib")):
            resolved = lib_dir.resolve()
            if resolved.is_dir() and resolved not in seen:
                seen.add(resolved)
                dirs.append(resolved)
    return dirs


def preload_nvidia_cuda_libs() -> list[str]:
    """Preload bundled CUDA 12 / cuDNN 9 shared libs with RTLD_GLOBAL before ORT CUDA dlopen."""
    lib_dirs = find_nvidia_lib_dirs()
    if not lib_dirs:
        return []
    candidates: dict[str, Path] = {}
    for d in lib_dirs:
        for f in d.iterdir():
            if f.is_file() and ".so" in f.name and f.name not in candidates:
                candidates[f.name] = f

    loaded: list[str] = []
    errors: list[str] = []
    for name in _NVIDIA_PRELOAD_ORDER:
        target = candidates.get(name)
        if target is None:
            continue
        try:
            handle = ctypes.CDLL(str(target), mode=ctypes.RTLD_GLOBAL)
            _PRELOADED_CUDA_HANDLES.append(handle)
            loaded.append(name)
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    if errors and not loaded:
        print(f"[cuda] Warning: failed to preload bundled NVIDIA libs: {'; '.join(errors)}", flush=True)
    return loaded


def detect_cuda_device_count() -> int:
    """Detect visible NVIDIA CUDA GPUs via libcuda driver API without importing torch."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() in ("", "-1"):
        return 0
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        if libcuda.cuInit(0) != 0:
            return 0
        count = ctypes.c_int(0)
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return max(0, int(count.value))
    except OSError:
        return 0


def resolve_sherpa_provider(requested: str, sherpa_module: Any) -> str:
    """Resolve sherpa-onnx provider ('auto' | 'cuda' | 'cpu') and guard against silent CUDA fallback."""
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported sherpa-onnx provider: {requested!r} (expected auto|cuda|cpu)")
    if req == "cpu":
        return "cpu"

    preload_nvidia_cuda_libs()
    pkg_dir = Path(sherpa_module.__file__).resolve().parent
    cuda_ep = pkg_dir / "lib" / "libonnxruntime_providers_cuda.so"
    shared_ep = pkg_dir / "lib" / "libonnxruntime_providers_shared.so"
    has_cuda_ep = cuda_ep.is_file()
    n_gpus = detect_cuda_device_count()

    if n_gpus == 0:
        if req == "auto":
            print("[sherpa] provider=auto -> cpu (no CUDA GPU visible)", flush=True)
            return "cpu"
        raise RuntimeError("Requested --provider cuda, but no CUDA GPU is visible (cuDeviceGetCount == 0).")

    if not has_cuda_ep:
        if req == "auto":
            print(f"[sherpa] provider=auto -> cpu (missing {cuda_ep.name}; CPU-only sherpa-onnx wheel)", flush=True)
            return "cpu"
        raise RuntimeError(
            f"Requested --provider cuda, but {cuda_ep} is missing. "
            "Install the CUDA wheel via `bash scripts/setup_envs.sh`."
        )

    # Verify core CUDA 12 runtime/BLAS/cuRAND shared libs are resolvable before ORT dlopens CUDA EP.
    # Never dlopen libonnxruntime_providers_cuda.so directly: ORT initializes its ProviderHost inside its own loader.
    required_cuda_libs = ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcurand.so.10")
    missing_libs: list[str] = []
    for soname in required_cuda_libs:
        try:
            ctypes.CDLL(soname, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            missing_libs.append(soname)
    if missing_libs:
        msg = f"missing CUDA 12 libs: {', '.join(missing_libs)}"
        if req == "auto":
            print(f"[sherpa] provider=auto -> cpu ({msg})", flush=True)
            return "cpu"
        raise RuntimeError(
            f"Requested --provider cuda, but {msg}. "
            "Ensure nvidia-*-cu12 packages are synced via `bash scripts/setup_envs.sh`."
        )
    return "cuda"


def resolve_deadline_epoch(explicit: float | None = None) -> float | None:
    """Resolve Unix epoch deadline from explicit CLI flag or BENCH_DEADLINE_EPOCH env var."""
    if explicit is not None and explicit > 0:
        return float(explicit)
    raw = os.environ.get("BENCH_DEADLINE_EPOCH", "").strip()
    if not raw:
        return None
    val = float(raw)
    return val if val > 0 else None


def deadline_reached(deadline_epoch: float | None, safety_margin_sec: float = 0.0) -> bool:
    if deadline_epoch is None or deadline_epoch <= 0:
        return False
    return time.time() >= (deadline_epoch - safety_margin_sec)


def iter_progress(
    items: Any,
    desc: str,
    unit: str = "utt",
    interval_sec: float | None = None,
) -> Iterable[Any]:
    """Yield items while logging clean newline-only progress at most once per `interval_sec` (default 60s).

    Avoids carriage-return (`\\r`) tqdm spam that bloats Kaggle notebook log JSON to gigabytes.
    Override cadence via `BENCH_PROGRESS_INTERVAL_SEC` env var.
    """
    if interval_sec is None:
        raw = os.environ.get("BENCH_PROGRESS_INTERVAL_SEC", "").strip()
        interval_sec = float(raw) if raw else 60.0
    interval_sec = max(1.0, float(interval_sec))

    total = len(items) if hasattr(items, "__len__") else None
    t_start = time.monotonic()
    t_last = t_start
    count = 0

    for item in items:
        yield item
        count += 1
        now = time.monotonic()
        if (now - t_last) >= interval_sec:
            elapsed = max(1e-6, now - t_start)
            rate = count / elapsed
            if total:
                pct = (count * 100.0) / total
                eta_min = max(0.0, (total - count) / max(rate, 1e-9)) / 60.0
                print(
                    f"[progress] {desc}: {count}/{total} ({pct:.1f}%) | "
                    f"{rate:.2f} {unit}/s | elapsed {elapsed/60.0:.1f}m | ETA {eta_min:.1f}m",
                    flush=True,
                )
            else:
                print(
                    f"[progress] {desc}: {count} {unit} | {rate:.2f} {unit}/s | elapsed {elapsed/60.0:.1f}m",
                    flush=True,
                )
            t_last = now

    if count > 0 and (time.monotonic() - t_last) > 0.0:
        elapsed = max(1e-6, time.monotonic() - t_start)
        rate = count / elapsed
        tot_str = f"{count}/{total} (100.0%)" if total else f"{count} {unit}"
        print(
            f"[progress] {desc}: {tot_str} | {rate:.2f} {unit}/s | elapsed {elapsed/60.0:.1f}m",
            flush=True,
        )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "rb") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(orjson.loads(stripped))
    return records


def load_json(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return orjson.loads(f.read())


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = orjson.dumps(payload, option=orjson.OPT_INDENT_2)
    with open(p, "wb") as f:
        f.write(data)
        f.write(b"\n")


def load_ne_vocab(path: str | Path) -> list[str]:
    """Load CopyNE-format NE vocab JSON (`{entity: idx}`) preserving order."""
    vocab = load_json(path)
    if isinstance(vocab, dict):
        # Preserve integer index order if values are ints, else key order.
        if vocab and all(isinstance(v, int) for v in vocab.values()):
            return [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        return list(vocab.keys())
    if isinstance(vocab, list):
        return [str(x) for x in vocab]
    raise ValueError(f"Unsupported NE vocab format in {path}: {type(vocab)}")


def resolve_wav_path(raw_wav: str, wav_root: str | Path | None = None) -> Path:
    """Resolve dataset WAV path using CopyNE's trailing-5-component convention.

    Matches scripts/change_wav_path.py:
        raw_wav.split('/')[-5:] -> ['data_aishell', 'wav', 'test', 'S0764', 'BAC009...wav']
    If wav_root is given, remaps at runtime without mutating JSON files on disk.
    """
    normalized = raw_wav.replace("\\", "/")
    if wav_root is not None and str(wav_root).strip():
        root = Path(os.path.expanduser(str(wav_root))).resolve()
        parts = [p for p in normalized.split("/") if p]
        candidates = []
        if len(parts) >= 5:
            candidates.append(root.joinpath(*parts[-5:]))
        if len(parts) >= 4:
            candidates.append(root.joinpath(*parts[-4:]))
        candidates.append(root / normalized)
        for cand in candidates:
            if cand.is_file():
                return cand
        # Return primary canonical path so error messages show expected layout.
        return candidates[0]

    direct = Path(os.path.expanduser(raw_wav))
    if direct.is_file():
        return direct
    return direct


def get_wav_duration(wav_path: str | Path) -> float:
    """Read exact audio duration in seconds without loading full samples if PCM WAV."""
    path = Path(wav_path)
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except (wave.Error, EOFError, OSError):
        # Fallback to soundfile for non-standard WAV/FLAC/MP3 containers.
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate > 0:
            return info.frames / float(info.samplerate)
    raise ValueError(f"Cannot determine audio duration for {path}")


def read_audio_float32_16k(wav_path: str | Path) -> tuple[Any, int]:
    """Load mono float32 waveform resampled to 16 kHz."""
    import numpy as np
    import soundfile as sf

    samples, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float32)
    if sr != 16000:
        try:
            import soxr

            samples = soxr.resample(samples, sr, 16000).astype(np.float32)
        except ImportError:
            import librosa

            samples = librosa.resample(samples, orig_sr=sr, target_sr=16000).astype(np.float32)
        sr = 16000
    return np.ascontiguousarray(samples, dtype=np.float32), sr


def sanitize_asr_text(text: str) -> str:
    """Collapse internal newlines/tabs so every .asr entry stays strictly one line."""
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def write_asr_file(path: str | Path, predictions: Iterable[tuple[str, str]]) -> Path:
    """Write predictions in exact CopyNE `.asr` format: `<key> <text>\\n`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for key, text in predictions:
            clean = sanitize_asr_text(text)
            f.write(f"{key} {clean}\n")
    return p


def load_asr_file(path: str | Path) -> dict[str, str]:
    """Load `<key> <text>` `.asr` file into a dict preserving insertion order."""
    preds: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\r\n")
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            key = parts[0]
            txt = parts[1] if len(parts) > 1 else ""
            preds[key] = txt
    return preds


def load_checkpoint_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load per-utterance checkpoint records keyed by utterance `key`."""
    p = Path(path)
    if not p.is_file():
        return {}
    done: dict[str, dict[str, Any]] = {}
    with open(p, "rb") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = orjson.loads(stripped)
            key = rec.get("key")
            if key is not None:
                done[str(key)] = rec
    return done


def append_checkpoint_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "ab") as f:
        f.write(orjson.dumps(record))
        f.write(b"\n")


@dataclass
class StreamingDelayTracker:
    """Discrete-event simulator for real-time streaming ASR latency.

    Models audio arriving in real time (1.0s audio per 1.0s wall clock) in chunks
    while a single streaming worker decodes each chunk sequentially.

    - When RTF < 1, compute finishes before the next chunk arrives, so EoU delay
      captures final-chunk + tail-flush latency (+ algorithmic lookahead).
    - When RTF > 1, compute queues behind real-time arrival, so EoU delay
      naturally captures accumulated real-time lag as well.
    """

    audio_duration_sec: float
    algo_delay_ms: float = 0.0
    stream_cursor_sec: float = 0.0
    worker_free_sec: float = 0.0
    total_compute_sec: float = 0.0
    first_token_wall_sec: float | None = None
    first_token_audio_sec: float | None = None
    chunk_count: int = 0
    _had_output: bool = field(default=False, repr=False)

    def on_chunk(
        self,
        chunk_audio_sec: float,
        compute_sec: float,
        has_new_text: bool = False,
    ) -> None:
        self.chunk_count += 1
        self.stream_cursor_sec += chunk_audio_sec
        arrive_sec = self.stream_cursor_sec
        start_sec = max(self.worker_free_sec, arrive_sec)
        end_sec = start_sec + compute_sec
        self.worker_free_sec = end_sec
        self.total_compute_sec += compute_sec
        if has_new_text and not self._had_output:
            self._had_output = True
            self.first_token_wall_sec = end_sec
            self.first_token_audio_sec = arrive_sec

    def on_finalize(self, compute_sec: float, has_new_text: bool = False) -> None:
        arrive_sec = max(self.stream_cursor_sec, self.audio_duration_sec)
        start_sec = max(self.worker_free_sec, arrive_sec)
        end_sec = start_sec + compute_sec
        self.worker_free_sec = end_sec
        self.total_compute_sec += compute_sec
        if has_new_text and not self._had_output:
            self._had_output = True
            self.first_token_wall_sec = end_sec
            self.first_token_audio_sec = arrive_sec

    def summary(self) -> dict[str, float | int | None]:
        """Compute End-of-Utterance delay and latency breakdown (ms)."""
        eou_compute_delay_ms = max(0.0, (self.worker_free_sec - self.audio_duration_sec) * 1000.0)
        total_delay_ms = self.algo_delay_ms + eou_compute_delay_ms
        ttft_ms = (
            self.first_token_wall_sec * 1000.0 if self.first_token_wall_sec is not None else total_delay_ms
        )
        return {
            "delay_ms": round(total_delay_ms, 3),
            "algo_delay_ms": round(self.algo_delay_ms, 3),
            "compute_tail_delay_ms": round(eou_compute_delay_ms, 3),
            "first_token_delay_ms": round(ttft_ms, 3),
            "proc_sec": round(self.total_compute_sec, 6),
            "chunks": self.chunk_count,
        }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def summarize_and_save_run(
    out_dir: str | Path,
    run_meta: dict[str, Any],
    dataset_items: list[dict[str, Any]],
    records_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Write ordered `pred.asr` and aggregated `timing.json` for a completed run."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ordered_preds: list[tuple[str, str]] = []
    ordered_records: list[dict[str, Any]] = []
    missing_keys: list[str] = []

    for item in dataset_items:
        key = str(item["key"])
        rec = records_by_key.get(key)
        if rec is None:
            missing_keys.append(key)
            continue
        ordered_preds.append((key, str(rec.get("text", ""))))
        ordered_records.append(rec)

    asr_path = write_asr_file(out_path / "pred.asr", ordered_preds)

    audio_secs = [float(r["audio_sec"]) for r in ordered_records]
    proc_secs = [float(r["proc_sec"]) for r in ordered_records]
    data_load_secs = [float(r["data_load_sec"]) for r in ordered_records if r.get("data_load_sec") is not None]
    delays_ms = [float(r["delay_ms"]) for r in ordered_records if r.get("delay_ms") is not None]
    algo_delays_ms = [float(r["algo_delay_ms"]) for r in ordered_records if r.get("algo_delay_ms") is not None]
    tail_delays_ms = [
        float(r["compute_tail_delay_ms"])
        for r in ordered_records
        if r.get("compute_tail_delay_ms") is not None
    ]
    ttft_delays_ms = [
        float(r["first_token_delay_ms"])
        for r in ordered_records
        if r.get("first_token_delay_ms") is not None
    ]

    total_audio_sec = sum(audio_secs)
    total_proc_sec = sum(proc_secs)
    total_data_load_sec = sum(data_load_secs)
    rtf = (total_proc_sec / total_audio_sec) if total_audio_sec > 0 else 0.0
    data_load_pct = (total_data_load_sec * 100.0 / total_proc_sec) if (data_load_secs and total_proc_sec > 0) else None

    timing = {
        **run_meta,
        "asr_file": str(asr_path),
        "asr_dir": str(out_path),
        "num_utterances": len(ordered_records),
        "num_missing": len(missing_keys),
        "total_audio_sec": round(total_audio_sec, 4),
        "processing_time_sec": round(total_proc_sec, 4),
        "data_load_time_sec": round(total_data_load_sec, 4) if data_load_secs else None,
        "data_load_pct": round(data_load_pct, 2) if data_load_pct is not None else None,
        "rtf": round(rtf, 6),
        "delay_ms": round(statistics.fmean(delays_ms), 3) if delays_ms else None,
        "p50_delay_ms": round(percentile(delays_ms, 50.0), 3) if delays_ms else None,
        "p95_delay_ms": round(percentile(delays_ms, 95.0), 3) if delays_ms else None,
        "algo_delay_ms": round(statistics.fmean(algo_delays_ms), 3) if algo_delays_ms else None,
        "compute_tail_delay_ms": round(statistics.fmean(tail_delays_ms), 3) if tail_delays_ms else None,
        "first_token_delay_ms": round(statistics.fmean(ttft_delays_ms), 3) if ttft_delays_ms else None,
    }
    write_json(out_path / "timing.json", timing)
    return timing

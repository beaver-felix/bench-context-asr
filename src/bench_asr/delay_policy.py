"""Model-agnostic streaming commit controller (Stability + Holdback) for delayed ASR benchmarks.

Generalizes the monotonic prefix commit policy from CopyNE streaming ablations:
  - Holdback (H): withhold the last H output units before committing on non-final chunks.
  - Stability / LocalAgreement (S): commit position i only after agreeing across S consecutive chunks.
  - Atomic span protection: optionally avoid splitting active multi-unit spans (e.g., CopyNE copy actions).
  - Monotonic prefix invariant: committed prefix never shrinks or rewrites.
  - Discrete-event real-time wall clock:
      wall_done_s = max(stream_clock_s, received_s) + compute_s
    so every commit records BOTH algorithmic arrival time (`received_s`) and
    real-time end-to-end completion time (`wall_commit_s`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import orjson


def chunk_endpoints_samples(
    total_samples: int,
    sample_rate: int = 16000,
    chunk_ms: float = 2000.0,
    min_chunk_ms: float | None = None,
) -> list[int]:
    """Return strictly increasing cumulative sample endpoints ending at `total_samples`."""
    if total_samples <= 0:
        return []
    eff_min_ms = min(400.0, chunk_ms) if min_chunk_ms is None else min_chunk_ms
    step = max(1, int(round(sample_rate * (chunk_ms / 1000.0))))
    min_samples = max(1, int(round(sample_rate * (eff_min_ms / 1000.0))))
    points: list[int] = []
    pos = step
    while pos < total_samples:
        if pos >= min_samples and (not points or pos > points[-1]):
            points.append(pos)
        pos += step
    if not points or points[-1] != total_samples:
        points.append(total_samples)
    return points


def chunk_endpoints_fbank(
    total_frames: int,
    frame_shift_ms: float = 10.0,
    frame_length_ms: float = 25.0,
    chunk_ms: float = 2000.0,
    min_frames: int | None = None,
) -> list[int]:
    """Return strictly increasing cumulative fbank frame endpoints for CopyNE stride replay.

    When `min_frames` is None:
      - Uses 40 frames for chunk_ms >= 415ms (exact parity with 500ms / 2000ms runs).
      - Uses max(7, floor((chunk_ms - frame_length_ms) / frame_shift_ms) + 1) for short strides
        like 160ms (14 frames >= 7-frame Conv2dSubsampling4 minimum).
    """
    if total_frames <= 0:
        return []
    if min_frames is None:
        first_n = int(math.floor((chunk_ms - frame_length_ms) / frame_shift_ms)) + 1
        min_frames = min(40, max(7, first_n))
    duration_ms = (total_frames - 1) * frame_shift_ms + frame_length_ms
    points: list[int] = []
    t_ms = chunk_ms
    while t_ms < duration_ms - 1e-6:
        n = int(math.floor((t_ms - frame_length_ms) / frame_shift_ms)) + 1
        if n >= min_frames:
            n = min(n, total_frames)
            if not points or n > points[-1]:
                points.append(n)
        t_ms += chunk_ms
    if not points or points[-1] != total_frames:
        points.append(total_frames)
    return points


def disjoint_chunk_slices_fbank(
    total_frames: int,
    frame_shift_ms: float = 10.0,
    frame_length_ms: float = 25.0,
    chunk_ms: float = 2000.0,
    min_frames: int = 7,
) -> list[tuple[int, int]]:
    """Return non-overlapping `(start_frame, end_frame)` fbank slices covering `[0, total_frames)`.

    Follows the same `chunk_ms` arrival cadence as `chunk_endpoints_fbank` while ensuring every
    non-final slice contains at least `min_frames` frames (7 = CopyNE Conv2dSubsampling4 minimum).
    The final slice always ends at `total_frames` and may be shorter than `min_frames`.
    """
    if total_frames <= 0:
        return []
    if chunk_ms <= 0:
        raise ValueError(f"chunk_ms must be > 0, got {chunk_ms}")
    eff_min = max(1, int(min_frames))
    duration_ms = (total_frames - 1) * frame_shift_ms + frame_length_ms
    slices: list[tuple[int, int]] = []
    start = 0
    t_ms = chunk_ms
    while t_ms < duration_ms - 1e-6:
        end = int(math.floor((t_ms - frame_length_ms) / frame_shift_ms)) + 1
        end = min(end, total_frames)
        if end - start >= eff_min:
            slices.append((start, end))
            start = end
            if start >= total_frames:
                break
        t_ms += chunk_ms
    if start < total_frames:
        slices.append((start, total_frames))
    return slices


def reconcile_monotonic_prefix(committed: str, current_text: str) -> str:
    """Ensure a streaming hypothesis respects an already-committed immutable prefix.

    Prefix-forced models (CopyNE) already guarantee `current_text.startswith(committed)`.
    For native streaming decoders (sherpa-onnx Zipformer / Paraformer) where a rare boundary
    revision could alter a previously committed character, keep `committed` immutable and attach
    the remaining suffix from `current_text`.
    """
    if not committed or current_text.startswith(committed):
        return current_text
    # Find longest suffix of `committed` matching a prefix of `current_text`, or align by length.
    c_len = len(committed)
    if len(current_text) <= c_len:
        return committed
    return committed + current_text[c_len:]


def lcp_length(a: Sequence[Any], b: Sequence[Any]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class StabilityHoldbackController:
    """Monotonic Stability (S) + Holdback (H) commit controller over discrete token or char units."""

    def __init__(
        self,
        audio_duration_sec: float,
        hold_tokens: int = 3,
        stable_updates: int = 2,
        chunk_ms: float = 2000.0,
    ) -> None:
        if hold_tokens < 0:
            raise ValueError(f"hold_tokens must be >= 0, got {hold_tokens}")
        if stable_updates < 1:
            raise ValueError(f"stable_updates must be >= 1, got {stable_updates}")
        self.audio_duration_sec = float(audio_duration_sec)
        self.hold_tokens = int(hold_tokens)
        self.stable_updates = int(stable_updates)
        self.chunk_ms = float(chunk_ms)

        self.committed: list[Any] = []
        self.previous: list[Any] = []
        self.ages: list[int] = []
        self.commits: list[dict[str, Any]] = []
        self.chunks: list[dict[str, Any]] = []
        self.revisions: int = 0
        self.total_compute_sec: float = 0.0
        self.stream_clock_sec: float = 0.0
        self.first_commit_wall_sec: float | None = None
        self.committed_char_len: int = 0
        self.final_flush_chars: int = 0

    def update(
        self,
        current_units: Sequence[Any],
        received_s: float,
        compute_s: float,
        is_final: bool,
        unit_texts: Sequence[str] | None = None,
        protected_spans: Sequence[tuple[int, int]] = (),
    ) -> tuple[list[Any], int]:
        """Process one chunk hypothesis and return `(new_committed_units, cut_index)`."""
        cur = list(current_units)
        old_cut = len(self.committed)
        if cur[:old_cut] != self.committed:
            raise AssertionError(
                f"Decoder violated committed prefix: committed_len={old_cut}, cur_len={len(cur)}"
            )

        self.total_compute_sec += float(compute_s)
        wall_done_s = max(self.stream_clock_sec, float(received_s)) + float(compute_s)
        self.stream_clock_sec = wall_done_s

        # Update consecutive agreement ages (LocalAgreement-S)
        new_ages: list[int] = []
        equal = True
        for i, unit in enumerate(cur):
            equal = equal and (i < len(self.previous)) and (unit == self.previous[i])
            new_ages.append((self.ages[i] + 1) if (equal and i < len(self.ages)) else 1)

        if is_final:
            cut = len(cur)
        else:
            stable_cut = 0
            for age in new_ages:
                if age < self.stable_updates:
                    break
                stable_cut += 1
            cut = min(stable_cut, max(0, len(cur) - self.hold_tokens))
            # Atomic span boundary protection (e.g., CopyNE multi-char entity copy)
            for span_start, span_end in protected_spans:
                if span_start < cut < span_end:
                    cut = span_start
            cut = max(cut, old_cut)

        common = lcp_length(cur, self.previous)
        chunk_revisions = max(0, len(self.previous) - common)
        self.revisions += chunk_revisions

        if unit_texts is None:
            texts = [str(u) for u in cur]
        else:
            texts = list(unit_texts)

        if cut > old_cut:
            delta_text = "".join(texts[old_cut:cut])
            char_start = self.committed_char_len
            char_end = char_start + len(delta_text)
            self.committed_char_len = char_end
            if is_final:
                self.final_flush_chars += len(delta_text)
            if self.first_commit_wall_sec is None and delta_text.strip():
                self.first_commit_wall_sec = wall_done_s
            self.commits.append(
                {
                    "received_s": round(float(received_s), 6),
                    "wall_commit_s": round(wall_done_s, 6),
                    "unit_start": old_cut,
                    "unit_end": cut,
                    "char_start": char_start,
                    "char_end": char_end,
                    "text": delta_text,
                    "is_final": bool(is_final),
                }
            )

        self.committed = cur[:cut]
        self.previous = cur
        self.ages = new_ages

        self.chunks.append(
            {
                "received_s": round(float(received_s), 6),
                "compute_s": round(float(compute_s), 6),
                "wall_done_s": round(wall_done_s, 6),
                "committed_before": old_cut,
                "committed_after": cut,
                "hyp_len": len(cur),
                "revised_tokens": chunk_revisions,
                "final_chunk": bool(is_final),
            }
        )
        return self.committed, cut

    def timing_stats(self) -> dict[str, Any]:
        """Return timing metrics compatible with `summarize_and_save_run`."""
        tail_delay_ms = max(0.0, (self.stream_clock_sec - self.audio_duration_sec) * 1000.0)
        algo_delay_ms = self.chunk_ms
        total_delay_ms = algo_delay_ms + tail_delay_ms
        ttft_ms = (
            self.first_commit_wall_sec * 1000.0
            if self.first_commit_wall_sec is not None
            else total_delay_ms
        )
        return {
            "proc_sec": round(self.total_compute_sec, 6),
            "delay_ms": round(total_delay_ms, 3),
            "algo_delay_ms": round(algo_delay_ms, 3),
            "compute_tail_delay_ms": round(tail_delay_ms, 3),
            "first_token_delay_ms": round(ttft_ms, 3),
            "n_chunks": len(self.chunks),
            "revised_tokens": self.revisions,
        }

    def trace_record(self, key: str, prediction: str) -> dict[str, Any]:
        """Return compact JSON-serializable trace record for Go commit-lag evaluation."""
        total_chars = self.committed_char_len
        flush_ratio = (self.final_flush_chars / total_chars) if total_chars > 0 else 0.0
        return {
            "key": key,
            "prediction": prediction,
            "duration_s": round(self.audio_duration_sec, 6),
            "chunk_ms": self.chunk_ms,
            "hold_tokens": self.hold_tokens,
            "stable_updates": self.stable_updates,
            "n_chunks": len(self.chunks),
            "revised_tokens": self.revisions,
            "final_flush_chars": self.final_flush_chars,
            "total_committed_chars": total_chars,
            "final_flush_ratio": round(flush_ratio, 6),
            "commits": self.commits,
            "chunks": self.chunks,
        }


def build_full_utterance_trace(
    key: str,
    prediction: str,
    duration_s: float,
    compute_s: float,
) -> dict[str, Any]:
    """Build a single final-flush commit_trace record for full-utterance (`full` stride) ablation."""
    dur = float(duration_s)
    comp = float(compute_s)
    wall_done = dur + comp
    n_chars = len(prediction)
    commits = []
    if n_chars > 0:
        commits.append(
            {
                "received_s": round(dur, 6),
                "wall_commit_s": round(wall_done, 6),
                "unit_start": 0,
                "unit_end": n_chars,
                "char_start": 0,
                "char_end": n_chars,
                "text": prediction,
                "is_final": True,
            }
        )
    return {
        "key": key,
        "prediction": prediction,
        "duration_s": round(dur, 6),
        "chunk_ms": 0.0,
        "hold_tokens": 0,
        "stable_updates": 1,
        "n_chunks": 1,
        "revised_tokens": 0,
        "final_flush_chars": n_chars,
        "total_committed_chars": n_chars,
        "final_flush_ratio": 1.0 if n_chars > 0 else 0.0,
        "commits": commits,
        "chunks": [
            {
                "received_s": round(dur, 6),
                "compute_s": round(comp, 6),
                "wall_done_s": round(wall_done, 6),
                "committed_before": 0,
                "committed_after": n_chars,
                "hyp_len": n_chars,
                "revised_tokens": 0,
                "final_chunk": True,
            }
        ],
    }


def append_trace_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as f:
        f.write(orjson.dumps(record))
        f.write(b"\n")


def parse_multi_stride_specs(raw_specs: Sequence[str]) -> list[tuple[str, float | None, Path]]:
    """Parse repeatable `STRIDE=OUT_DIR` specs (e.g. `full=/a`, `2000ms=/b`, `500ms=/c`, `160ms=/d`)."""
    parsed: list[tuple[str, float | None, Path]] = []
    seen: set[str] = set()
    for raw in raw_specs:
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --multi-stride-out spec {raw!r}; expected STRIDE=OUT_DIR")
        stride_raw, out_raw = item.split("=", 1)
        key = stride_raw.strip().lower()
        out_dir = Path(out_raw.strip())
        if not str(out_dir):
            raise ValueError(f"Empty output directory in --multi-stride-out spec {raw!r}")
        if key in ("full", "full_utt", "utterance"):
            canon = "full"
            chunk_ms: float | None = None
        else:
            ms_str = key[:-2] if key.endswith("ms") else key
            val = float(ms_str)
            if val <= 0:
                raise ValueError(f"Stride ms must be > 0, got {raw!r}")
            canon = f"{int(val)}ms" if val.is_integer() else f"{val:g}ms"
            chunk_ms = val
        if canon in seen:
            raise ValueError(f"Duplicate stride {canon!r} in --multi-stride-out")
        seen.add(canon)
        parsed.append((canon, chunk_ms, out_dir))
    return parsed


def decode_online_multi_stride(
    recognizer: Any,
    samples: np.ndarray,
    sr: int,
    tail_pad_sec: float,
    stride_chunks: Sequence[tuple[str, float | None]],
    hold_tokens: int,
    stable_updates: int,
) -> dict[str, tuple[str, dict[str, Any], dict[str, Any]]]:
    """Run ONE causal streaming pass and derive exact per-stride outputs (`full` + `StabilityHoldback`).

    Because `sherpa_onnx.OnlineRecognizer` is strictly causal with fixed internal encoder chunking,
    feeding samples along the sorted union of stride endpoints executes the exact same ONNX forward
    passes once while attributing exact accumulated compute time to each stride's commit cadence.
    """
    n_samples = len(samples)
    audio_sec = n_samples / float(sr) if sr > 0 else 0.0
    tail = np.zeros(int(tail_pad_sec * sr), dtype=np.float32)

    endpoints_by_stride: dict[str, list[int]] = {}
    controllers: dict[str, StabilityHoldbackController] = {}
    for name, chunk_ms in stride_chunks:
        if chunk_ms is None:
            endpoints_by_stride[name] = [n_samples] if n_samples > 0 else []
        else:
            endpoints_by_stride[name] = chunk_endpoints_samples(n_samples, sample_rate=sr, chunk_ms=chunk_ms)
            controllers[name] = StabilityHoldbackController(
                audio_duration_sec=audio_sec,
                hold_tokens=hold_tokens,
                stable_updates=stable_updates,
                chunk_ms=chunk_ms,
            )

    all_endpoints = sorted({pt for pts in endpoints_by_stride.values() for pt in pts})
    endpoint_sets = {name: set(pts) for name, pts in endpoints_by_stride.items()}
    accum_compute = {name: 0.0 for name, _ in stride_chunks}

    stream = recognizer.create_stream()
    cur_text = ""
    prev_end = 0

    if not all_endpoints:
        t0 = time.perf_counter()
        if len(tail) > 0:
            stream.accept_waveform(sr, tail)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        cur_text = str(recognizer.get_result(stream)).strip()
        proc_sec = time.perf_counter() - t0
        results: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}
        for name, chunk_ms in stride_chunks:
            if chunk_ms is None:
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
                results[name] = (cur_text, stats, build_full_utterance_trace("", cur_text, audio_sec, proc_sec))
            else:
                ctrl = controllers[name]
                units = list(cur_text)
                ctrl.update(units, received_s=0.0, compute_s=proc_sec, is_final=True, unit_texts=units)
                final_text = "".join(ctrl.committed).strip()
                results[name] = (final_text, ctrl.timing_stats(), ctrl.trace_record("", final_text))
        return results

    for end in all_endpoints:
        is_final = end == n_samples
        received_s = end / float(sr)
        chunk = samples[prev_end:end]
        t0 = time.perf_counter()
        if len(chunk) > 0:
            stream.accept_waveform(sr, chunk)
        if is_final:
            if len(tail) > 0:
                stream.accept_waveform(sr, tail)
            stream.input_finished()
        decoded_any = False
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            decoded_any = True
        if decoded_any or is_final:
            cur_text = str(recognizer.get_result(stream)).strip()
        step_compute_s = time.perf_counter() - t0

        for name, chunk_ms in stride_chunks:
            accum_compute[name] += step_compute_s
            if end in endpoint_sets[name] and chunk_ms is not None:
                ctrl = controllers[name]
                safe_text = reconcile_monotonic_prefix("".join(ctrl.committed), cur_text)
                units = list(safe_text)
                ctrl.update(
                    current_units=units,
                    received_s=received_s,
                    compute_s=accum_compute[name],
                    is_final=is_final,
                    unit_texts=units,
                )
                accum_compute[name] = 0.0
        prev_end = end

    results = {}
    for name, chunk_ms in stride_chunks:
        if chunk_ms is None:
            proc_sec = accum_compute[name]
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
            results[name] = (cur_text, stats, build_full_utterance_trace("", cur_text, audio_sec, proc_sec))
        else:
            ctrl = controllers[name]
            final_text = "".join(ctrl.committed).strip()
            results[name] = (final_text, ctrl.timing_stats(), ctrl.trace_record("", final_text))
    return results

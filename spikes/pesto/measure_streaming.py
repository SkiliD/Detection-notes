"""Measure PESTO's stateful `streaming=True` mode, separately from one-shot calls.

The 2.0.1 wheel implements streaming in its CQT (`StreamingCQT`), not in
`pesto.predict`: the caller feeds successive audio chunks. There is no
model-level reset; the documented path is one model per stream, while the CQT
cache can be reset manually through `CachedPadding1d.init_cache()`. This
script measures that shape of use and compares the
concatenated stream with a one-shot reference on the same file.

The output is a local spike artifact, not a live integration.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch
from pesto import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPIKE_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIO = ("demo.wav", "chant.wav")
DEFAULT_CHUNKS = (0.1, 0.2, 0.5, 1.0, 2.0)


@dataclass
class AudioCase:
    name: str
    source_sr: int
    duration_s: float
    tensor: torch.Tensor


class RssSampler(threading.Thread):
    """Sample RSS every 5 ms; a blocking single call would miss its peak."""

    def __init__(self, interval_s: float = 0.005) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.values: list[int] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        process = psutil.Process()
        while not self._stop_event.is_set():
            self.values.append(process.memory_info().rss)
            self._stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=1.0)

    @property
    def peak_mb(self) -> float:
        return max(self.values, default=0) / (1024 * 1024)


def _mb(value: int | float) -> float:
    return round(float(value) / (1024 * 1024), 3)


def _load_audio(path: Path, target_sr: int = 22050) -> AudioCase:
    data, source_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if source_sr != target_sr:
        from scipy.signal import resample_poly

        factor = math.gcd(source_sr, target_sr)
        data = resample_poly(data, target_sr // factor, source_sr // factor)
    data = np.ascontiguousarray(data, dtype=np.float32)
    return AudioCase(
        name=path.name,
        source_sr=source_sr,
        duration_s=len(data) / target_sr,
        tensor=torch.from_numpy(data.copy()),
    )


def _load_streaming_model(step_ms: float) -> Any:
    model = load_model(
        "mir-1k_g7",
        step_size=step_ms,
        sampling_rate=22050,
        streaming=True,
        max_batch_size=1,
    )
    model.eval()
    return model


def _full_reference(case: AudioCase, step_ms: float) -> tuple[torch.Tensor, torch.Tensor]:
    model = load_model("mir-1k_g7", step_size=step_ms, sampling_rate=22050)
    model.eval()
    with torch.inference_mode():
        preds, confidence, _volume = model(
            case.tensor, sr=22050, convert_to_freq=True, return_activations=False
        )
    return preds.cpu(), confidence.cpu()


def _stream_once(
    case: AudioCase,
    chunk_s: float,
    step_ms: float,
) -> tuple[list[float], torch.Tensor, torch.Tensor, float, float]:
    """Feed one stream through a fresh stateful model; the cache is per stream."""
    chunk_samples = max(1, int(chunk_s * 22050))
    chunks = [case.tensor[i : i + chunk_samples] for i in range(0, len(case.tensor), chunk_samples)]
    model = _load_streaming_model(step_ms)
    sampler = RssSampler()
    sampler.start()
    process = psutil.Process()
    cpu_before = process.cpu_times()
    walls: list[float] = []
    preds: list[torch.Tensor] = []
    confidences: list[torch.Tensor] = []
    with torch.inference_mode():
        for chunk in chunks:
            started = time.perf_counter()
            pitch, confidence, _volume = model(
                chunk, sr=22050, convert_to_freq=True, return_activations=False
            )
            walls.append(time.perf_counter() - started)
            preds.append(pitch.detach().cpu())
            confidences.append(confidence.detach().cpu().reshape(-1))
    cpu_after = process.cpu_times()
    sampler.stop()
    total_cpu = (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
    total_wall = sum(walls)
    return (
        walls,
        torch.cat(preds),
        torch.cat(confidences),
        sampler.peak_mb,
        100.0 * total_cpu / total_wall if total_wall else 0.0,
    )


def _quantile(values: torch.Tensor, q: float) -> float:
    return float(values.quantile(q)) if values.numel() else float("nan")


def _compare(
    full: torch.Tensor,
    streamed: torch.Tensor,
    full_confidence: torch.Tensor,
    streamed_confidence: torch.Tensor,
) -> dict[str, Any]:
    """Find the stream's frame offset, then report voiced pitch error in cents."""
    full_count = min(len(full), len(full_confidence))
    streamed_count = min(len(streamed), len(streamed_confidence))
    full = full[:full_count]
    full_confidence = full_confidence[:full_count]
    streamed = streamed[:streamed_count]
    streamed_confidence = streamed_confidence[:streamed_count]
    best: tuple[int, float, int] | None = None
    for lag in range(-200, 201):
        if lag >= 0:
            reference = full[lag:]
            candidate = streamed[: len(reference)]
            reference_confidence = full_confidence[lag:]
            candidate_confidence = streamed_confidence[: len(reference_confidence)]
        else:
            candidate = streamed[-lag:]
            reference = full[: len(candidate)]
            candidate_confidence = streamed_confidence[-lag:]
            reference_confidence = full_confidence[: len(candidate_confidence)]
        count = min(len(reference), len(candidate))
        if count == 0:
            continue
        reference = reference[:count]
        candidate = candidate[:count]
        reference_confidence = reference_confidence[:count]
        candidate_confidence = candidate_confidence[:count]
        voiced = (reference_confidence > 0.5) & (candidate_confidence > 0.5)
        if int(voiced.sum()) < 10:
            continue
        cents = (
            1200
            * torch.log2(candidate.clamp(min=1e-6) / reference.clamp(min=1e-6))
        ).abs()
        voiced_count = int(voiced.sum())
        median = float(cents[voiced].median())
        # Coverage first: a tiny overlap can otherwise win with a good median.
        if best is None or (voiced_count, -median, -abs(lag)) > (
            best[2],
            -best[1],
            -abs(best[0]),
        ):
            best = (lag, median, voiced_count)
    if best is None:
        return {"lag_frames": 0, "frames": 0}
    lag = best[0]
    if lag >= 0:
        reference = full[lag:]
        candidate = streamed[: len(reference)]
        reference_confidence = full_confidence[lag:]
        candidate_confidence = streamed_confidence[: len(reference_confidence)]
    else:
        candidate = streamed[-lag:]
        reference = full[: len(candidate)]
        candidate_confidence = streamed_confidence[-lag:]
        reference_confidence = full_confidence[: len(candidate_confidence)]
    count = min(len(reference), len(candidate))
    reference = reference[:count]
    candidate = candidate[:count]
    reference_confidence = reference_confidence[:count]
    candidate_confidence = candidate_confidence[:count]
    voiced = (reference_confidence > 0.5) & (candidate_confidence > 0.5)
    cents = (
        1200 * torch.log2(candidate.clamp(min=1e-6) / reference.clamp(min=1e-6))
    ).abs()
    if not bool(voiced.any()):
        return {"lag_frames": lag, "frames": count, "voiced_frames": 0}
    cents = cents[voiced]
    return {
        "lag_frames": lag,
        "frames": count,
        "voiced_frames": int(voiced.sum()),
        "median_cents": round(_quantile(cents, 0.50), 1),
        "p90_cents": round(_quantile(cents, 0.90), 1),
        "max_cents": round(float(cents.max()), 1),
        "within_50_cents_pct": round(100.0 * float((cents <= 50).float().mean()), 1),
    }


def _aggregate_comparisons(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [item for item in comparisons if item.get("voiced_frames")]
    if not usable:
        return {"insufficient_voiced": True}
    keys = (
        "lag_frames",
        "frames",
        "voiced_frames",
        "median_cents",
        "p90_cents",
        "within_50_cents_pct",
    )
    return {key: round(statistics.median(item[key] for item in usable), 1) for key in keys}


def _run(
    case: AudioCase, chunks: tuple[float, ...], repeats: int, step_ms: float
) -> dict[str, Any]:
    print(f"audio {case.name}: {case.duration_s:.2f}s at 22050 Hz")
    reference, reference_confidence = _full_reference(case, step_ms)
    print(f"one-shot reference frames: {len(reference)}")
    rows: list[dict[str, Any]] = []
    for chunk_s in chunks:
        first_wall: list[float] = []
        medians: list[float] = []
        p95s: list[float] = []
        max_walls: list[float] = []
        peaks: list[float] = []
        cpu_percents: list[float] = []
        frame_counts: list[int] = []
        comparisons: list[dict[str, Any]] = []
        for _repeat in range(repeats):
            walls, streamed, confidence, peak, cpu_percent = _stream_once(
                case, chunk_s, step_ms
            )
            first_wall.append(walls[0])
            medians.append(statistics.median(walls))
            p95s.append(sorted(walls)[max(0, math.ceil(0.95 * len(walls)) - 1)])
            max_walls.append(max(walls))
            peaks.append(peak)
            cpu_percents.append(cpu_percent)
            frame_counts.append(len(streamed))
            comparisons.append(
                _compare(reference, streamed, reference_confidence, confidence)
            )
        row = {
            "chunk_s": chunk_s,
            "step_ms": step_ms,
            "repeats": repeats,
            "chunks_per_run": math.ceil(case.duration_s / chunk_s),
            "first_wall_s": round(statistics.median(first_wall), 6),
            "median_wall_s": round(statistics.median(medians), 6),
            "p95_wall_s": round(statistics.median(p95s), 6),
            "max_wall_s": round(statistics.median(max_walls), 6),
            "rtf": round(statistics.median(medians) / chunk_s, 6),
            "cpu_percent": round(statistics.median(cpu_percents), 2),
            "peak_rss_mb": round(max(peaks), 2),
            "stream_frames": statistics.median(frame_counts),
            "reference_frames": len(reference),
            "comparison": comparisons,
            "comparison_median": _aggregate_comparisons(comparisons),
        }
        rows.append(row)
        print(
            f"  chunk {chunk_s:.1f}s: first={row['first_wall_s']:.4f}s "
            f"median={row['median_wall_s']:.4f}s p95={row['p95_wall_s']:.4f}s "
            f"rtf={row['rtf']:.4f} cpu={row['cpu_percent']:.0f}% "
            f"rss={row['peak_rss_mb']:.0f}MB frames={row['stream_frames']}"
        )
        for comparison in comparisons[:1]:
            print(
                f"    lag={comparison.get('lag_frames')} frames, "
                f"p50={comparison.get('median_cents')} cents, "
                f"p90={comparison.get('p90_cents')} cents"
            )
    return {
        "name": case.name,
        "source_sr": case.source_sr,
        "duration_s": round(case.duration_s, 3),
        "step_ms": step_ms,
        "rows": rows,
    }


def _write_markdown(results: dict[str, Any], path: Path) -> None:
    lines = [
        "# PESTO streaming spike",
        "",
        "- `streaming=True` uses the packaged `StreamingCQT`; it is stateful and low-level.",
        "- No model-level reset; the documented path is one fresh model per stream.",
        "  `CachedPadding1d.init_cache()` can reset the CQT cache manually.",
        "- The comparison uses a one-shot inference on the same audio as reference.",
        "- Peak RSS includes that reference model; no standalone streaming-only figure is claimed.",
        "- The closing interpretation describes the default demo/chant run; for other",
        "  inputs the tables are authoritative.",
        "",
    ]
    for audio in results["audio"]:
        lines += [
            f"## {audio['name']} ({audio['duration_s']:.2f} s)",
            "",
            "| chunk s | first s | median s | p95 s | max s | RTF | CPU % | peak RSS MB | "
            "frames (stream/ref) | delay frames | p50 cents | p90 cents | ≤50 cents |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in audio["rows"]:
            comparison = row.get("comparison_median", {})
            lines.append(
                f"| {row['chunk_s']:.1f} | {row['first_wall_s']:.4f} | "
                f"{row['median_wall_s']:.4f} | {row['p95_wall_s']:.4f} | "
                f"{row['max_wall_s']:.4f} | {row['rtf']:.4f} | {row['cpu_percent']:.0f} | "
                f"{row['peak_rss_mb']:.0f} | {row['stream_frames']}/"
                f"{row['reference_frames']} | {comparison.get('lag_frames', '')} | "
                f"{comparison.get('median_cents', '')} | "
                f"{comparison.get('p90_cents', '')} | "
                f"{comparison.get('within_50_cents_pct', '')}% |"
            )
        lines += [
            "",
            "`delay frames` and cents use the best alignment over ±200 frames. The",
            "stream loses frames at start-up and has boundary frames; cents are masked",
            "to voiced frames (both confidence > 0.5). Latency columns are chunk",
            "latencies within one stream, aggregated over repeats. Read the table for",
            "the current input; large boundary loss below 0.5 s is the main limit. This",
            "is promising for a chunked/offline path, not a validated live integration.",
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument("--chunks", default=",".join(str(v) for v in DEFAULT_CHUNKS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--step-ms", type=float, default=10.0)
    parser.add_argument("--json", type=Path, default=SPIKE_DIR / "results-streaming.json")
    parser.add_argument("--markdown", type=Path, default=SPIKE_DIR / "results-streaming.md")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.audio] or [PROJECT_ROOT / name for name in DEFAULT_AUDIO]
    cases = [_load_audio(path) for path in paths if path.exists()]
    if not cases:
        raise SystemExit("no input audio found")
    chunks = tuple(float(value) for value in args.chunks.split(",") if value)
    results = {
        "spike": "pesto-pitch-streaming",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pesto": "2.0.1",
        "torch": torch.__version__,
        "audio": [_run(case, chunks, args.repeats, args.step_ms) for case in cases],
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_markdown(results, args.markdown)
    print(f"\nwrote {args.json} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

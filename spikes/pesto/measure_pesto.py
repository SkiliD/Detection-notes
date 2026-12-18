"""Standalone PESTO spike: latency, CPU, memory and packaging facts.

This file is deliberately outside ``src/`` and ``scripts/``: it is not imported
by the application, never touches the live path, and uses its own isolated
virtual environment. It measures the released ``pesto-pitch==2.0.1`` wheel with
a pinned CPU-only torch pair.

The script uses ``soundfile`` instead of ``torchaudio.load`` because the
released package does not declare ``torchcodec``; measuring through the
documented loader would fail before inference. The failure is recorded as a
packaging fact rather than hidden.

Run:
    <spike-venv>/python spikes/pesto/measure_pesto.py \
        --audio demo.wav --audio chant.wav --json spikes/pesto/results.json
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import gc
import importlib.metadata as metadata
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_IMPORT_STARTED = time.perf_counter()

import numpy as np
import pesto
import psutil
import soundfile as sf
import torch
import torchaudio
from pesto import load_model

_IMPORT_SECONDS = time.perf_counter() - _IMPORT_STARTED

DEFAULT_AUDIO = ("demo.wav", "chant.wav")
DEFAULT_STEPS = (10.0, 20.0)
DEFAULT_THREADS = (1, 2, 4, 8)
DEFAULT_CHUNKS = (0.1, 0.2, 0.5, 1.0, 2.0)
PYPI_WHEELS = {
    "torch-2.11.0-cp312-cp312-win_amd64.whl": 114_556_047,
    "torch-2.11.0-cp312-cp312-manylinux_2_28_x86_64.whl": 530_712_279,
    "torchaudio-2.11.0-cp312-cp312-win_amd64.whl": 328_663,
    "pesto_pitch-2.0.1-py3-none-any.whl": 627_938,
}
SPIKE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SPIKE_DIR.parents[1]


@dataclass(frozen=True)
class AudioCase:
    name: str
    source_sr: int
    duration_s: float
    tensor: torch.Tensor


class RssSampler:
    """Sample process RSS while one inference call runs."""

    def __init__(self, interval_s: float = 0.005) -> None:
        self.interval_s = interval_s
        self.values: list[int] = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        process = psutil.Process()
        while not self._stop_event.is_set():
            self.values.append(process.memory_info().rss)
            self._stop_event.wait(self.interval_s)

    @property
    def peak_mb(self) -> float:
        return max(self.values, default=0) / (1024 * 1024)


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _dist_metadata(distribution: str) -> dict[str, Any]:
    try:
        meta = metadata.metadata(distribution)
    except metadata.PackageNotFoundError:
        return {"installed": False}
    return {
        "installed": True,
        "version": meta.get("Version"),
        "license": meta.get("License"),
        "license_expression": meta.get("License-Expression"),
        "classifiers": meta.get_all("Classifier") or [],
        "requires": metadata.requires(distribution) or [],
    }


def _license_label(dist: dict[str, Any]) -> str:
    if not dist.get("installed"):
        return "not installed"
    for classifier in dist.get("classifiers", []):
        if classifier.startswith("License ::"):
            return classifier.removeprefix("License ::").strip()
    explicit = dist.get("license_expression") or dist.get("license")
    if explicit:
        # Some distributions embed the whole license text; keep the table readable.
        return str(explicit).strip().splitlines()[0][:100]
    return "metadata missing"


def _tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _mb(value: int | float) -> float:
    return round(float(value) / (1024 * 1024), 3)


def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def _load_audio(path: Path, target_sr: int = 22050) -> AudioCase:
    data, source_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if source_sr != target_sr:
        # scipy's polyphase resampler is enough for a latency input; it is
        # not part of the measured model path.
        from scipy.signal import resample_poly

        factor = math.gcd(source_sr, target_sr)
        data = resample_poly(data, target_sr // factor, source_sr // factor)
    data = np.ascontiguousarray(data, dtype=np.float32)
    tensor = torch.from_numpy(data.copy())
    return AudioCase(
        name=path.name,
        source_sr=source_sr,
        duration_s=len(data) / target_sr,
        tensor=tensor,
    )


def _synthetic_audio(duration_s: float, source: AudioCase) -> AudioCase:
    repeats = max(1, math.ceil(duration_s / source.duration_s))
    tiled = source.tensor.repeat(repeats)[: int(duration_s * 22050)]
    return AudioCase(
        name=f"synthetic_{duration_s:.0f}s",
        source_sr=22050,
        duration_s=len(tiled) / 22050,
        tensor=tiled,
    )


def _measure_call(
    fn: Callable[[], Any],
    *,
    duration_s: float,
) -> dict[str, Any]:
    """Measure one already-warmed callable, including CPU and peak RSS."""
    process = psutil.Process()
    gc.collect()
    sampler = RssSampler()
    sampler.start()
    cpu_before = process.cpu_times()
    started = time.perf_counter()
    with torch.inference_mode():
        out = fn()
    wall_s = time.perf_counter() - started
    cpu_after = process.cpu_times()
    sampler.stop()
    del out
    cpu_s = (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
    info = process.memory_info()
    return {
        "wall_s": round(wall_s, 6),
        "cpu_s": round(cpu_s, 6),
        "cpu_percent": round(100.0 * cpu_s / wall_s, 2) if wall_s else None,
        "rtf": round(wall_s / duration_s, 6) if duration_s else None,
        "peak_rss_mb": round(sampler.peak_mb, 2),
        "rss_after_mb": _mb(info.rss),
        "peak_wset_mb": _mb(getattr(info, "peak_wset", info.rss)),
    }


def _measure_repeated(
    fn: Callable[[], Any],
    *,
    repeats: int,
    duration_s: float,
) -> dict[str, Any]:
    warmup = _measure_call(fn, duration_s=duration_s)
    rows = [_measure_call(fn, duration_s=duration_s) for _ in range(repeats)]
    rows_by_wall = sorted(row["wall_s"] for row in rows)
    p95_index = min(len(rows_by_wall) - 1, math.ceil(0.95 * len(rows_by_wall)) - 1)
    cpu_values = [row["cpu_percent"] for row in rows if row["cpu_percent"] is not None]
    rtf_values = [row["rtf"] for row in rows if row["rtf"] is not None]
    return {
        "warmup": warmup,
        "median_wall_s": round(statistics.median(rows_by_wall), 6),
        "p95_wall_s": round(rows_by_wall[p95_index], 6),
        "min_wall_s": round(rows_by_wall[0], 6),
        "max_wall_s": round(rows_by_wall[-1], 6),
        "median_cpu_s": round(statistics.median(row["cpu_s"] for row in rows), 6),
        "median_cpu_percent": round(statistics.median(cpu_values), 2) if cpu_values else None,
        "median_rtf": round(statistics.median(rtf_values), 6) if rtf_values else None,
        "peak_rss_mb": max(row["peak_rss_mb"] for row in rows),
        "peak_wset_mb": max(row["peak_wset_mb"] for row in rows),
    }


def _model_facts(model: Any) -> dict[str, Any]:
    package_dir = Path(pesto.__file__).resolve().parent
    weights = []
    for path in sorted((package_dir / "weights").glob("*")):
        weights.append({"name": path.name, "bytes": path.stat().st_size})
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "weight_files": weights,
        "package_dir": str(package_dir),
        "package_bytes": _tree_bytes(package_dir),
        "step_size_ms": model.hop_size,
    }


def _packaging_facts(audio_path: Path) -> dict[str, Any]:
    site_packages = Path(sysconfig.get_paths()["purelib"])
    distributions = ("pesto-pitch", "torch", "torchaudio", "numpy", "scipy", "soundfile")
    facts: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "total_ram_mb": _mb(psutil.virtual_memory().total),
        "venv": sys.prefix,
        "site_packages": str(site_packages),
        "site_packages_bytes": _tree_bytes(site_packages),
        "site_packages_mb": _mb(_tree_bytes(site_packages)),
        "imports_s": round(_IMPORT_SECONDS, 4),
        "distributions": {name: _dist_metadata(name) for name in distributions},
        "torch": {
            "version": torch.__version__,
            "cpu_only": "+cpu" in torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "parallel_info": torch.__config__.parallel_info().strip().splitlines(),
        },
    }
    facts["package_tree_bytes"] = {
        name: _tree_bytes(site_packages / name)
        for name in ("pesto", "torch", "torchaudio", "numpy", "scipy", "soundfile")
    }
    if not facts["package_tree_bytes"]["soundfile"]:
        facts["package_tree_bytes"]["soundfile"] = _tree_bytes(Path(sf.__file__)) + _tree_bytes(
            site_packages / "_soundfile_data"
        )
    facts["package_tree_mb"] = {
        name: _mb(value) for name, value in facts["package_tree_bytes"].items()
    }
    try:
        facts["torchaudio_load"] = {
            "ok": True,
            "sample": [int(v) for v in torchaudio.load(str(audio_path))[0].shape],
        }
    except Exception as exc:  # noqa: BLE001 - this is a packaging probe
        facts["torchaudio_load"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        candidate = load_model(
            "mir-1k_g7", step_size=10.0, sampling_rate=22050, streaming=True
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        facts["streaming_api"] = {"available": False, "kwargs_accepted": False, "error": str(exc)}
    else:
        cqt_class = type(candidate.preprocessor.hcqt_kernels.cqt_kernels[0]).__name__
        facts["streaming_api"] = {
            "available": "Streaming" in cqt_class,
            "kwargs_accepted": True,
            "cqt_class": cqt_class,
            "high_level_predict_streaming": "streaming"
            in inspect.signature(pesto.predict).parameters,
            "stateful": True,
        }
    facts["torchcodec_installed"] = _version("torchcodec") is not None
    facts["pypi_wheel_bytes"] = PYPI_WHEELS
    return facts


def _print_environment(facts: dict[str, Any]) -> None:
    print("PESTO spike")
    print("===========")
    print(f"python        : {facts['python']} ({facts['platform']})")
    print(f"cpu           : {facts['physical_cpus']} physical / {facts['logical_cpus']} logical")
    print(f"ram           : {facts['total_ram_mb']:.0f} MB")
    print(f"imports       : {facts['imports_s']:.3f} s")
    print(f"pesto         : {pesto.__version__}")
    print(f"torch         : {torch.__version__} (cuda={torch.cuda.is_available()})")
    print(f"torchaudio    : {torchaudio.__version__}")
    print(f"torchcodec    : {facts['torchcodec_installed']}")
    print(f"venv size     : {facts['site_packages_mb']:.1f} MB site-packages")
    print(f"pesto package : {_mb(facts['package_tree_bytes']['pesto']):.2f} MB")
    print(f"torch package : {facts['package_tree_mb']['torch']:.1f} MB")
    print(f"torchaudio    : {facts['torchaudio_load']}")
    print(f"streaming API : {facts['streaming_api']}")
    for name in ("pesto-pitch", "torch", "torchaudio"):
        dist = facts["distributions"][name]
        print(f"license {name:<12}: {_license_label(dist)}")
    print()


def _run_isolated(args: argparse.Namespace) -> dict[str, Any]:
    """Measure every full file in its own process, so peak RSS is not cumulative."""
    audio_paths = [Path(p) for p in args.audio]
    if not audio_paths:
        audio_paths = [PROJECT_ROOT / name for name in DEFAULT_AUDIO]
    existing = [path for path in audio_paths if path.exists()]
    missing = [str(path) for path in audio_paths if not path.exists()]
    if not existing:
        raise SystemExit("no input audio found")

    with tempfile.TemporaryDirectory(prefix="pesto-spike-") as temp_dir:
        temp = Path(temp_dir)
        sources = list(existing)
        if args.synthetic_seconds > 0:
            synthetic = _synthetic_audio(args.synthetic_seconds, _load_audio(existing[0]))
            synthetic_path = temp / f"{synthetic.name}.wav"
            sf.write(synthetic_path, synthetic.tensor.detach().cpu().numpy(), 22050)
            sources.append(synthetic_path)

        facts = _packaging_facts(existing[0])
        _print_environment(facts)
        results: dict[str, Any] = {
            "spike": "pesto-pitch",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "environment": facts,
            "missing_audio": missing,
            "audio": [],
            "models": {},
            "full": [],
            "chunks": [],
        }
        script = str(Path(__file__).resolve())
        common = [
            script,
            "--worker",
            "--quiet",
            "--steps",
            args.steps,
            "--threads",
            args.threads,
            "--repeats",
            str(args.repeats),
            "--synthetic-seconds",
            "0",
        ]

        for index, source in enumerate(sources):
            child_json = temp / f"full_{index}.json"
            command = [
                sys.executable,
                *common,
                "--audio",
                str(source),
                "--chunks",
                "",
                "--json",
                str(child_json),
                "--markdown",
                str(temp / f"full_{index}.md"),
            ]
            subprocess.run(command, check=True)
            child = json.loads(child_json.read_text(encoding="utf-8"))
            results["audio"].extend(child["audio"])
            results["full"].extend(child["full"])
            for step, model in child["models"].items():
                results["models"].setdefault(step, model)

        if args.chunks:
            child_json = temp / "chunks.json"
            command = [
                sys.executable,
                *common,
                "--audio",
                str(existing[0]),
                "--no-full",
                "--chunks",
                args.chunks,
                "--json",
                str(child_json),
                "--markdown",
                str(temp / "chunks.md"),
            ]
            subprocess.run(command, check=True)
            child = json.loads(child_json.read_text(encoding="utf-8"))
            results["chunks"].extend(child["chunks"])
            for step, model in child["models"].items():
                results["models"].setdefault(step, model)

    print(
        f"measured {len(results['full'])} full rows and {len(results['chunks'])} "
        "chunk rows in isolated processes"
    )
    return results


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.isolate and not args.worker:
        return _run_isolated(args)
    audio_paths = [Path(p) for p in args.audio]
    if not audio_paths:
        audio_paths = [PROJECT_ROOT / name for name in DEFAULT_AUDIO]
    cases = [_load_audio(path) for path in audio_paths if path.exists()]
    missing = [str(path) for path in audio_paths if not path.exists()]
    if not cases:
        raise SystemExit("no input audio found")
    if args.synthetic_seconds > 0:
        cases.append(_synthetic_audio(args.synthetic_seconds, cases[0]))
    packaging_audio = next((path for path in audio_paths if path.exists()), audio_paths[0])
    if args.worker:
        facts = {}
    else:
        facts = _packaging_facts(packaging_audio)
        _print_environment(facts)

    step_sizes = [float(value) for value in args.steps.split(",") if value]
    thread_counts = [int(value) for value in args.threads.split(",") if value]
    chunk_sizes = [float(value) for value in args.chunks.split(",") if value]

    results: dict[str, Any] = {
        "spike": "pesto-pitch",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": facts,
        "missing_audio": missing,
        "audio": [
            {
                "name": case.name,
                "source_sr": case.source_sr,
                "duration_s": round(case.duration_s, 3),
            }
            for case in cases
        ],
        "models": {},
        "full": [],
        "chunks": [],
    }

    for step_size in step_sizes:
        torch.set_num_threads(max(thread_counts))
        load_rss_before = psutil.Process().memory_info().rss
        load_started = time.perf_counter()
        model = load_model("mir-1k_g7", step_size=step_size, sampling_rate=22050)
        load_s = time.perf_counter() - load_started
        model.eval()
        model_facts = _model_facts(model)
        model_facts["load_s"] = round(load_s, 4)
        rss_now = psutil.Process().memory_info().rss
        model_facts["load_rss_after_mb"] = _mb(rss_now)
        model_facts["load_rss_delta_mb"] = _mb(rss_now - load_rss_before)
        results["models"][str(step_size)] = model_facts
        if not args.quiet:
            print(
                f"step {step_size:g} ms: load {load_s:.3f} s, "
                f"{model_facts['parameters']} params, "
                f"{sum(w['bytes'] for w in model_facts['weight_files'])} weight bytes"
            )

        if not args.no_full:
            for threads in thread_counts:
                torch.set_num_threads(threads)
                for case in cases:
                    def infer(case: AudioCase = case, model: Any = model) -> Any:
                        return model(
                            case.tensor,
                            sr=22050,
                            convert_to_freq=True,
                            return_activations=False,
                        )

                    measured = _measure_repeated(
                        infer, repeats=args.repeats, duration_s=case.duration_s
                    )
                    row = {
                        "case": case.name,
                        "audio_s": round(case.duration_s, 3),
                        "step_ms": step_size,
                        "threads": threads,
                        **measured,
                    }
                    results["full"].append(row)
                    if not args.quiet:
                        print(
                            f"  full {case.name:<16} {case.duration_s:6.2f}s "
                            f"step={step_size:g} threads={threads} "
                            f"median={row['median_wall_s']:.3f}s "
                            f"p95={row['p95_wall_s']:.3f}s "
                            f"rtf={row['median_rtf']:.4f} "
                            f"cpu={row['median_cpu_percent']:.0f}% "
                            f"rss={row['peak_rss_mb']:.0f}MB"
                        )

        if args.chunks and cases:
            torch.set_num_threads(max(thread_counts))
            base = cases[0]
            for chunk_s in chunk_sizes:
                n = int(chunk_s * 22050)
                if n <= 0 or n > len(base.tensor):
                    continue
                chunk = base.tensor[:n]

                def infer_chunk(chunk: torch.Tensor = chunk, model: Any = model) -> Any:
                    return model(
                        chunk,
                        sr=22050,
                        convert_to_freq=True,
                        return_activations=False,
                    )

                measured = _measure_repeated(infer_chunk, repeats=args.repeats, duration_s=chunk_s)
                row = {
                    "case": base.name,
                    "chunk_s": chunk_s,
                    "step_ms": step_size,
                    "threads": max(thread_counts),
                    **measured,
                }
                results["chunks"].append(row)
                if not args.quiet:
                    print(
                        f"  chunk {chunk_s:4.2f}s step={step_size:g} "
                        f"median={row['median_wall_s']:.3f}s "
                        f"p95={row['p95_wall_s']:.3f}s "
                        f"rss={row['peak_rss_mb']:.0f}MB"
                    )

    return results


def _write_markdown(results: dict[str, Any], path: Path) -> None:
    env = results["environment"]
    lines = [
        "# PESTO spike results",
        "",
        f"- Generated: {results['generated_at']}",
        f"- Python: {env['python']} on {env['platform']}",
        f"- CPU: {env['physical_cpus']} physical / {env['logical_cpus']} logical",
        f"- PESTO: {pesto.__version__}; torch: {torch.__version__}; "
        f"torchaudio: {torchaudio.__version__}",
        f"- Isolated site-packages: {env['site_packages_mb']:.1f} MB",
        f"- torchcodec installed: {env['torchcodec_installed']}",
        f"- torchaudio.load: {env['torchaudio_load']}",
        f"- streaming API: {env['streaming_api']}",
        "",
        "## Verdict (package-level, not legal advice)",
        "",
        "- **LGPL-3.0**: not a blocker for internal use/no distribution; a",
        "  distributed application must meet LGPL source/license/relink duties.",
        "- **torch**: BSD-3-Clause, so not a license blocker; its installed",
        "  footprint is the dependency-install packaging burden for a slim desktop",
        "  distribution. The 753.4 MB is the full isolated environment; the project",
        "  already has numpy/scipy/soundfile, so the marginal cost is mostly torch.",
        "- **Streaming**: `streaming=True` exists but has no model-level reset and",
        "  loses start/boundary frames; good voiced agreement at 1–2 s is not a",
        "  live validation.",
        "- **Scope**: dependency installation and PyPI wheels only; no frozen app was",
        "  built. This is not a full transitive-license/weight audit.",
        "",
        "## Model load",
        "",
        "| step ms | load s | parameters | weight MB | load RSS delta MB |",
        "|---:|---:|---:|---:|---:|",
    ]
    for step, model in results["models"].items():
        weight_bytes = sum(w["bytes"] for w in model["weight_files"])
        lines.append(
            f"| {step} | {model['load_s']:.3f} | {model['parameters']} | "
            f"{_mb(weight_bytes):.2f} | {model.get('load_rss_delta_mb', 0):.0f} |"
        )
    lines += [
        "",
        "Load RSS is incremental inside one worker: the 20 ms model is loaded after",
        "the 10 ms model, so its delta is not a cold-start figure.",
        "",
    ]
    lines += [
        "## Packaging",
        "",
        f"Isolated site-packages: **{env['site_packages_mb']:.1f} MB**.",
        "",
        "| package | version | license | package tree MB |",
        "|---|---|---|---:|",
    ]
    for name, dist in env["distributions"].items():
        tree_name = "pesto" if name == "pesto-pitch" else name
        lines.append(
            f"| {name} | {dist.get('version', '')} | {_license_label(dist)} | "
            f"{env['package_tree_mb'].get(tree_name, 0):.2f} |"
        )
    lines += [
        "",
        "PESTO is LGPL-3.0 (declared by the upstream repository and its PyPI"
        " classifier; the PyPI `License` field itself is empty). Torch is"
        " BSD-3-Clause. The spike is local and is not distributed.",
        "",
        "### PyPI wheels (pinned versions, 2026-12-06)",
        "",
        "| wheel | bytes |",
        "|---|---:|",
        *(
            f"| {name} | {size} |"
            for name, size in env["pypi_wheel_bytes"].items()
        ),
        "",
        "The Linux default wheel can pull CUDA packages; use the PyTorch CPU"
        " index on Linux. These figures are Windows CPU for the installed tree.",
        "",
        "## Full-file inference",
        "",
        "| audio | s | step ms | threads | median s | p95 s | max s | RTF | CPU % | peak RSS MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["full"]:
        lines.append(
            f"| {row['case']} | {row['audio_s']:.1f} | {row['step_ms']:g} | {row['threads']} | "
            f"{row['median_wall_s']:.3f} | {row['p95_wall_s']:.3f} | "
            f"{row['max_wall_s']:.3f} | {row['median_rtf']:.4f} | "
            f"{_format_percent(row['median_cpu_percent'])} | {row['peak_rss_mb']:.0f} |"
        )
    lines += [
        "",
        "`p95` is nearest-rank. With five repeats it equals the maximum; the max is",
        "shown separately rather than presenting a five-sample tail as a p95.",
        "",
    ]
    lines += [
        "",
        "## One-shot chunk calls (not stateful streaming)",
        "",
        "| chunk s | step ms | threads | median s | p95 s | "
        "CPU % (n/a under 50 ms) | peak RSS MB |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["chunks"]:
        lines.append(
            f"| {row['chunk_s']:.2f} | {row['step_ms']:g} | {row['threads']} | "
            f"{row['median_wall_s']:.3f} | {row['p95_wall_s']:.3f} | "
            "n/a | "
            f"{row['peak_rss_mb']:.0f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", action="append", default=[], help="audio file (repeatable)")
    parser.add_argument("--steps", default=",".join(str(v) for v in DEFAULT_STEPS))
    parser.add_argument("--threads", default=",".join(str(v) for v in DEFAULT_THREADS))
    parser.add_argument("--chunks", default=",".join(str(v) for v in DEFAULT_CHUNKS))
    parser.add_argument("--synthetic-seconds", type=float, default=60.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="run each full audio and the chunk probe in a fresh process (clean peak RSS)",
    )
    parser.add_argument("--no-full", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--json", type=Path, default=SPIKE_DIR / "results.json")
    parser.add_argument("--markdown", type=Path, default=SPIKE_DIR / "results.md")
    args = parser.parse_args(argv)

    results = _run(args)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not args.worker:
        _write_markdown(results, args.markdown)
    if not args.quiet:
        print(f"\nwrote {args.json} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

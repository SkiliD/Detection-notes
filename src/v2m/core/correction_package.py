"""Blind packaging of the five rendered versions.

The listener receives `renders/<code>.wav` only: every file name is a
three-digit code, and no name carries A-E. The key at the bundle root is the
only place that maps a code to its version, take and excerpt, and it carries
the SHA-256 of the render and of its plan. A is the original, so its plan hash
is empty. `plans/` and `checks/` use the same code, so a file joins a key row
without a version name in its path.

The coded plans and checks do not name a version either: a checks document
carries its `code` and its pairs as two codes, so `key.csv` is the only file
that maps a code to A-E. A bundle is written once: an existing `key.csv` or a
non-empty `renders/`, `plans/` or `checks/` folder is refused, never
overwritten. The draw is seeded and the seed is in every key row, so a bundle
is reproducible. The trial check runs on the in-memory float32 signals; the
shipped WAVs are PCM_16, one least-significant bit below, and the key hashes
bind the files that are actually shipped.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from . import audio_io
from .correction_render import (
    ALL_VERSIONS,
    CORRECTION_VERSIONS,
    CorrectionVersion,
    RenderedVersion,
    RenderMetadata,
    Version,
    alignment_lag,
    check_trials,
    checks_document,
    plan_document,
    sha256_file,
    write_json_document,
)
from .listening import CODE_MAX, CODE_MIN
from .mapping import NoteMapping

# The render key's columns. `plan_sha256` is empty for A, which has no plan.
KEY_FIELDS = (
    "code",
    "seed",
    "take",
    "excerpt",
    "version",
    "target_source",
    "render_sha256",
    "plan_sha256",
)


@dataclass(frozen=True)
class BlindPackage:
    """The five coded renders and the files that name them.

    `codes` is version -> three-digit code; the key is the reverse map plus
    the fingerprints. `renders` holds only `renders/<code>.wav` paths.
    """

    codes: dict[Version, str]
    renders: dict[Version, Path]
    plans: dict[CorrectionVersion, Path]
    checks: dict[Version, Path]
    key: Path


def blind_codes(seed: int) -> dict[Version, str]:
    """Draw one three-digit code per version from the study's pool.

    Versions are shuffled before they meet the codes, so A does not always
    take the first draw. The same seed gives the same mapping; the key stores
    the seed so a reader can reproduce it.
    """
    _check_seed(seed)
    rng = np.random.default_rng(seed)
    drawn = rng.choice(
        np.arange(CODE_MIN, CODE_MAX + 1), size=len(ALL_VERSIONS), replace=False
    )
    versions: list[Version] = list(ALL_VERSIONS)
    rng.shuffle(versions)
    return {
        version: f"{int(code):03d}"
        for version, code in zip(versions, drawn, strict=True)
    }


def package_renders(
    versions: Mapping[Version, RenderedVersion],
    mapping: NoteMapping,
    metadata: RenderMetadata,
    destination: Path | str,
    excerpt: str,
    *,
    seed: int,
    target_source: str = "score",
) -> BlindPackage:
    """Write one excerpt's five coded renders, plans, checks and key.

    The destination gets `renders/<code>.wav`, `plans/<code>.plan.json`
    (B-E), `checks/<code>.checks.json` (A-E) and `key.csv`. The render and
    plan hashes in the key are read back from the written files. A failed
    trial raises before anything is written, so a bundle never carries a
    render that does not match its plan.
    """
    if (
        not isinstance(excerpt, str)
        or not excerpt.strip()
        or excerpt in (".", "..")
        or any(separator in excerpt for separator in ("/", "\\"))
    ):
        raise ValueError("excerpt must be one file-name component")
    if not isinstance(target_source, str) or not target_source.strip():
        raise ValueError("target_source must be a non-empty string")
    codes = blind_codes(seed)
    destination = Path(destination)
    if destination.exists() and not destination.is_dir():
        raise ValueError("the destination must be a directory")
    renders_dir = destination / "renders"
    plans_dir = destination / "plans"
    checks_dir = destination / "checks"
    key_path = destination / "key.csv"
    if key_path.exists():
        raise ValueError("the bundle already has a key.csv")
    for folder in (renders_dir, plans_dir, checks_dir):
        if not folder.exists():
            continue
        if not folder.is_dir():
            raise ValueError(f"{folder.name}/ must be a directory")
        if any(folder.iterdir()):
            raise ValueError(f"{folder.name}/ is not empty")

    missing = [version for version in ALL_VERSIONS if version not in versions]
    if missing:
        raise ValueError(
            f"the package needs every version, missing: {', '.join(missing)}"
        )
    b_rendered = versions["B"]
    if b_rendered.plan is None:
        raise ValueError("version B has no plan")
    documents: dict[CorrectionVersion, dict[str, Any]] = {}
    for version in CORRECTION_VERSIONS:
        plan = versions[version].plan
        if plan is None:
            raise ValueError(f"version {version} has no plan")
        documents[version] = plan_document(plan, mapping, metadata)

    trials = check_trials(versions, b_rendered.plan.shifts)
    failed = [trial.pair for trial in trials if not trial.ok]
    if failed:
        raise ValueError(
            f"the render failed its trial check: {', '.join(failed)}"
        )
    reference = versions["A"].signal
    alignments: dict[Version, float | None] = {
        version: alignment_lag(reference, rendered.signal, rendered.sr)
        for version, rendered in versions.items()
    }

    renders_dir.mkdir(parents=True, exist_ok=True)
    render_paths: dict[Version, Path] = {}
    for version in ALL_VERSIONS:
        rendered = versions[version]
        path = renders_dir / f"{codes[version]}.wav"
        audio_io.save_file(rendered.signal, str(path), rendered.sr)
        render_paths[version] = path

    plans_dir.mkdir(parents=True, exist_ok=True)
    plan_paths: dict[CorrectionVersion, Path] = {}
    for version in CORRECTION_VERSIONS:
        path = plans_dir / f"{codes[version]}.plan.json"
        write_json_document(documents[version], path)
        plan_paths[version] = path

    checks_dir.mkdir(parents=True, exist_ok=True)
    code_by_version = {str(version): code for version, code in codes.items()}
    checks_paths: dict[Version, Path] = {}
    for version in ALL_VERSIONS:
        rendered = versions[version]
        wav = render_paths[version]
        plan_path = plan_paths.get(cast(CorrectionVersion, version))
        document = checks_document(
            rendered,
            trials,
            metadata,
            wav_name=wav.name,
            wav_sha256=sha256_file(wav),
            alignment_s=alignments[version],
            plan_name=plan_path.name if plan_path is not None else None,
            plan_sha256=(
                sha256_file(plan_path) if plan_path is not None else None
            ),
        )
        _blind_checks(document, codes[version], code_by_version)
        path = checks_dir / f"{codes[version]}.checks.json"
        write_json_document(document, path)
        checks_paths[version] = path

    rows: list[dict[str, object]] = []
    for version in ALL_VERSIONS:
        plan_path = plan_paths.get(cast(CorrectionVersion, version))
        rows.append(
            {
                "code": codes[version],
                "seed": seed,
                "take": metadata.take,
                "excerpt": excerpt,
                "version": version,
                "target_source": target_source,
                "render_sha256": sha256_file(render_paths[version]),
                "plan_sha256": (
                    sha256_file(plan_path) if plan_path is not None else ""
                ),
            }
        )
    rows.sort(key=lambda row: str(row["code"]))
    _write_key(key_path, rows)
    return BlindPackage(
        codes=codes,
        renders=render_paths,
        plans=plan_paths,
        checks=checks_paths,
        key=key_path,
    )


def _blind_checks(
    document: dict[str, Any], code: str, code_by_version: Mapping[str, str]
) -> None:
    """Replace the checks document's version and pair names with codes."""
    document.pop("version")
    document["code"] = code
    for trial in document["trials"]:
        left, right = str(trial["pair"]).split("/")
        trial["pair"] = f"{code_by_version[left]}/{code_by_version[right]}"


def _check_seed(seed: object) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a zero-or-positive integer")


def _write_key(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the key in its own file, never inside `renders/`."""
    fieldnames: list[str] = list(KEY_FIELDS)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


__all__ = [
    "BlindPackage",
    "KEY_FIELDS",
    "blind_codes",
    "package_renders",
]

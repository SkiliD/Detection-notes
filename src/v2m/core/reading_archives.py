"""A take's stored reading reports, as comparison-only results.

A take keeps immutable JSON archives beside its audio: the automatic
reading, then one corrected reading per kept splice (`v1`, `v2`, ...). The
compare panel shows what changed between two of them without touching the
active result, so an archive that cannot describe a reading must never be
offered as one: every failure here skips the archive, and the panel simply
has fewer candidates. A half-written file, a foreign document in that
folder or a row with reversed timing is a normal finding, not a crash.

The rows are the export's own report (`notes` with `start_s`/`end_s`/
`midi`/`confidence`, a `tempo` block, `duration_s`), read back into the
core's `AnalysisResult` because the compare needs the grid and the notes,
not the file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .grid import BeatGrid
from .pipeline import AnalysisResult
from .reading_document import InvalidReading, read_reading_document
from .takes import automatic_reading_dir, corrected_readings_dir, read_report, report_path


@dataclass(frozen=True)
class ArchivedReading:
    """One readable archive, named by what it is rather than by its path."""

    result: AnalysisResult
    kind: str  # "automatic" (the first interpretation) or "corrected"
    version: int | None = None  # the splice round number, corrected only


def archive_candidates(
    take_dir: Path | str | None, stem: str | None
) -> list[tuple[str, int | None, Path]]:
    """The reports one take holds: automatic first, then corrected by version.

    `corrected_readings_dir` holds one folder per kept splice named `vN`;
    the listing sorts by the NUMBER, so `v10` follows `v2` instead of
    preceding it the way a plain string sort would.
    """
    if take_dir is None or stem is None:
        return []
    take_dir = Path(take_dir)
    candidates: list[tuple[str, int | None, Path]] = []

    automatic = report_path(automatic_reading_dir(take_dir) / stem)
    if automatic.is_file():
        candidates.append(("automatic", None, automatic))

    corrected_parent = corrected_readings_dir(take_dir)
    if corrected_parent.is_dir():
        corrected_dirs = sorted(
            (path for path in corrected_parent.glob("v*") if path.is_dir()),
            key=lambda path: int(path.name[1:]) if path.name[1:].isdigit() else -1,
        )
        for path in corrected_dirs:
            version = path.name[1:]
            if not version.isdigit():
                continue
            report = report_path(path / stem)
            if report.is_file():
                candidates.append(("corrected", int(version), report))
    return candidates


def parse_reading_report(path: Path | str) -> AnalysisResult | None:
    """One report file as a comparison-only result, or None when unreadable.

    The archive's error vocabulary is silence: a missing/corrupt file and a
    document `reading_document` refuses are both "this archive cannot be
    offered as a reading", so the panel simply has fewer candidates.
    The shared reader owns the row rule, tempo and effective duration; this
    adapter only builds the result the compare needs. A reading document does
    not carry the tuning fields, so this comparison-only result leaves them
    at their defaults.
    """
    report = read_report(path)
    if report is None:
        return None
    try:
        document = read_reading_document(report)
    except InvalidReading:
        return None
    return AnalysisResult(
        source="live",
        duration_s=document.duration_s,
        notes=list(document.notes),
        tempo=None,
        key=None,
        grid=BeatGrid(document.bpm),
    )


def read_archived_readings(
    take_dir: Path | str | None, stem: str | None
) -> list[ArchivedReading]:
    """Every readable archive of one take, in the order they were written."""
    readings: list[ArchivedReading] = []
    for kind, version, path in archive_candidates(take_dir, stem):
        result = parse_reading_report(path)
        if result is not None:
            readings.append(ArchivedReading(result=result, kind=kind, version=version))
    return readings

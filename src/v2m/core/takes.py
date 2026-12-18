"""Live take identity and ARTIFACTS: where a take lives, what it owns on disk.

A live take is one folder of artifacts. Its name IS its timestamp, minted by
`live_take_name` and read back by `parse_take_name` — ONE grammar, so anything
that groups takes by date (the coherence summary) derives the format instead
of re-encoding it. The directory layout lives here too: one folder for every
live export, one sub-folder per take.

This module also owns the artifact CONTRACT: which files a take owns
(`ARTIFACTS`), how each path is spelled (`stem_path`, `report_path`,
`sidecar_path`, `evidence_path`), and how the live/final audit sidecar and the
exported report are read (`read_sidecar`, `read_report`). Every consumer that
needs a take artifact path — the GUI announcer, replay script, drift watch,
coherence reader and reinterpret tool — asks here. A single path contract keeps
the sidecar and its take stem consistent.

This module is a LEAF on purpose (stdlib only). The readers of a take's
name — the GUI, the CLI live session, `report` and the offline tools —
share this vocabulary without sharing each other's weight: reading a name
must not import the engraving stack.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .reading_rules import (
    InvalidReading,
    declared_duration,
    declared_tempo,
    note_row,
    reported_n_notes,
)

# Where live takes land: one folder for every live export, one sub-folder per
# take (timestamped, so no two takes can collide). ONE owner: the export
# writers, the GUI, the CLI and the coherence tools all read this.
LIVE_TAKES_DIR = Path("prises_live")

# The live take stem format, minted and parsed from ONE literal: deriving the
# pattern from the format keeps both ends in sync if the format ever changes.
TAKE_NAME_PREFIX = "live_"
TAKE_NAME_STAMP = "%Y%m%d_%H%M%S"

# What each strftime directive reads back as when parsing a take name.
_STAMP_DIGITS = {
    "%Y": r"\d{4}",
    "%m": r"\d{2}",
    "%d": r"\d{2}",
    "%H": r"\d{2}",
    "%M": r"\d{2}",
    "%S": r"\d{2}",
}


def _stamp_pattern(stamp: str) -> str:
    """Regex source reading back a strftime `stamp`: every directive -> digits."""
    pattern = stamp
    for directive, digits in _STAMP_DIGITS.items():
        pattern = pattern.replace(directive, digits)
    return pattern


_TAKE_NAME_RE = re.compile(
    re.escape(TAKE_NAME_PREFIX)
    + f"(?P<date>{_stamp_pattern('%Y%m%d')})"
    + "_"
    + f"(?P<clock>{_stamp_pattern('%H%M%S')})$"
)

# --------------------------------------------------------------------------- #
# The artifact contract: what a take's folder OWNS, and how it is spelled.
# --------------------------------------------------------------------------- #

# The data artifacts `report.export_result` writes (the export announcer and
# the verify gate read this, never their own tuple).
ARTIFACTS = (".mid", ".musicxml", ".json", ".csv", ".coherence.csv")

# The take's LIVE/FINAL audit sidecar (the gap breakdown: `core.compare`).
SIDECAR_SUFFIX = ".live_vs_final.json"
# The evidence cache (the decoded-once pYIN+curve payload, `VoiceObservation`).
EVIDENCE_SUFFIX = ".observation.npz"

# A live take's preserved readings are kept outside the root artifact bundle:
# the root remains the current export consumed by existing audit tools.
READINGS_DIRNAME = "readings"
AUTOMATIC_READING_DIRNAME = "automatic"
CORRECTED_READINGS_DIRNAME = "corrected"


def live_take_name() -> str:
    """Unique stem for one live take: live_YYYYmmdd_HHMMSS."""
    return TAKE_NAME_PREFIX + time.strftime(TAKE_NAME_STAMP)


def parse_take_name(name: str | Path) -> tuple[str, str] | None:
    """(date, time) read from a live take stem — the twin of `live_take_name`.

    Returns ("YYYYmmdd", "HHMMSS") for a stem the minting could have written,
    else None. The SHAPE is the contract, not the calendar: a hand-made
    `live_20261340_000000` is a take name here, exactly as before. Callers
    that need the moment turn it into a datetime themselves.
    """
    match = _TAKE_NAME_RE.match(Path(name).name)
    return (match["date"], match["clock"]) if match else None


def live_export_dir(stem: str | Path) -> Path:
    """Folder holding one live take's artifacts: `prises_live/<stem>/`."""
    return LIVE_TAKES_DIR / Path(stem).name


def export_stem_prefix(source: str, chosen: str | Path) -> Path:
    """The artifact prefix for one export: a take's folder or a file's stem.

    A live take names its folder ONCE — the controller mints it at the first
    export and every later re-export reuses it — so `chosen` is the
    controller's stem for a live source and the source path for a file.
    `source` itself must stay "live": the signal cache and the voice button
    test for that exact value.
    """
    src = Path(chosen)
    stem = src.with_suffix("") if src.suffix else src
    if source == "live":
        stem = live_export_dir(stem) / stem.name
    return stem


def stem_path(stem: str | Path, suffix: str) -> Path:
    """A take's `<stem><suffix>` artifact path (one spelling for every writer)."""
    return Path(f"{stem}{suffix}")


def report_path(stem: str | Path) -> Path:
    """The take's exported report, from the artifacts' common prefix.

    `<stem>.json`: the artifact the export writes and every reader opens —
    the coherence trend's block, the WAV-vs-JSON cross-check, the phrase
    comparison, a reinterpretation's diff. The caller's prefix answers as
    given (folder included), so the report sits where its take does.
    """
    return stem_path(stem, ".json")


def read_report(path: str | Path) -> dict | None:
    """A take's exported report FILE (see `report_path`), or None.

    The ONE reader of a report (the twin of `read_sidecar`): a missing,
    corrupt or non-dict file means "this take is unreadable", not an
    exception — every comparison goes on without it.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def take_dir_stem(take_dir: Path) -> str | None:
    """The stem a take folder holds, or None when the folder is not a take.

    The folder name IS the stem (one sub-folder per take) — but only for a
    name the grammar mints: the coherence tools must not read a stray
    directory as a take.
    """
    name = Path(take_dir).name
    return name if parse_take_name(name) else None


# The preview keeps every note up to this count; beyond it, the curve is
# sampled down so a long take cannot make the home page paint thousands of
# segments. The report's note count and duration stay untouched.
PREVIEW_LIMIT = 240
# A practice week with more named entries than this is not summarised: the
# block would otherwise make the home page read an unbounded archive.
WEEK_ENTRY_LIMIT = 40


@dataclass(frozen=True)
class TakePoint:
    """One valid note of a take's preview, read from its exported report."""

    start_s: float
    end_s: float
    midi: int


@dataclass(frozen=True)
class TakeSummary:
    """One archived take reduced to what a list prints and reopens.

    The report's schema is read HERE, once, so a view never decodes JSON
    fields itself; `audio` is None when the take was recorded without a WAV
    (the recording boxes is a user choice), and the row then keeps its facts
    without promising a file.
    """

    stem: str
    moment: dt.datetime
    notes: int
    duration: float
    audio: Path | None
    bpm: float | None = None
    preview: tuple[TakePoint, ...] = ()


@dataclass(frozen=True)
class WeekSummary:
    """The latest practice week: Monday to Sunday of the newest take."""

    monday: dt.date
    sunday: dt.date
    takes: int
    notes: int
    seconds: float


@dataclass(frozen=True)
class HomeArchive:
    """The home page's one archive read: latest takes and their week."""

    takes: tuple[TakeSummary, ...]
    week: WeekSummary | None


def _summary_moment(stem: str) -> dt.datetime | None:
    """The clock a take name minted, or None for a name no calendar wrote.

    `parse_take_name` checks the SHAPE only (a hand-made but well-formed name
    still parses), so the calendar is read here too.
    """
    stamp = parse_take_name(stem)
    if stamp is None:
        return None
    try:
        return dt.datetime.strptime("".join(stamp), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def _sample_preview(points: list[TakePoint]) -> tuple[TakePoint, ...]:
    """Keep every point up to the limit, else evenly sample the list.

    For more than `PREVIEW_LIMIT` points the first and last stay, with 238
    evenly spaced points between them. The step `(n - 1) / 239` is greater
    than one, so the rounded indices are strictly increasing and unique.
    """
    total = len(points)
    if total <= PREVIEW_LIMIT:
        return tuple(points)
    return tuple(
        points[round(i * (total - 1) / (PREVIEW_LIMIT - 1))]
        for i in range(PREVIEW_LIMIT)
    )


def _preview_from(report: dict) -> tuple[TakePoint, ...]:
    """The report's valid preview points, in order; bad notes are skipped.

    Each row goes through the shared frozen-format rule (`reading_rules`),
    so the preview accepts exactly the rows the other readers accept.
    """
    raw = report.get("notes")
    if not isinstance(raw, list):
        return ()
    points: list[TakePoint] = []
    for entry in raw:
        try:
            row = note_row(entry)
        except InvalidReading:
            continue
        points.append(TakePoint(start_s=row.start_s, end_s=row.end_s, midi=row.midi))
    return _sample_preview(points)


def _archive_folders(base: Path) -> list[tuple[Path, str]]:
    """Take folders under `base`, newest first, with their stems."""
    try:
        folders = sorted(
            (folder for folder in base.iterdir() if folder.is_dir()),
            key=lambda folder: folder.name,
            reverse=True,
        )
    except OSError:
        return []
    listed: list[tuple[Path, str]] = []
    for folder in folders:
        stem = take_dir_stem(folder)
        if stem is not None:
            listed.append((folder, stem))
    return listed


def _read_summary(folder: Path, stem: str) -> TakeSummary | None:
    """One readable take's summary, with BPM and preview; else None."""
    moment = _summary_moment(stem)
    if moment is None:
        return None
    report = read_report(report_path(folder / stem))
    if report is None:
        return None
    notes = reported_n_notes(report)
    if notes is None:
        return None
    try:
        seconds = declared_duration(report)
    except InvalidReading:
        return None
    audio = stem_path(folder / stem, ".wav")
    return TakeSummary(
        stem=stem,
        moment=moment,
        notes=notes,
        duration=seconds,
        audio=audio if audio.exists() else None,
        bpm=declared_tempo(report),
        preview=_preview_from(report),
    )


def recent_takes(root: str | Path | None = None, limit: int = 6) -> list[TakeSummary]:
    """The latest archived takes that still have a readable report.

    Newest first from the directory names (the take stems sort by their own
    timestamp). A stray folder, a hand-edited date or a folder without its
    JSON is skipped rather than guessed: a summary that prints wrong facts is
    worse than a shorter list. `limit` bounds the walk, and a limit below one
    returns nothing — an empty list is a fact, one row is a bug.
    """
    if limit <= 0:
        return []
    base = Path(root) if root is not None else LIVE_TAKES_DIR
    rows: list[TakeSummary] = []
    for folder, stem in _archive_folders(base):
        if _summary_moment(stem) is None:
            continue
        summary = _read_summary(folder, stem)
        if summary is None:
            continue
        rows.append(summary)
        if len(rows) >= limit:
            break
    return rows


def home_archive(limit: int = 6, root: str | Path | None = None) -> HomeArchive:
    """One archive read for the home page: latest takes and their week.

    The folder is listed once. The reports of the first readable takes are
    read (remembering every attempted folder, unreadable included), then the
    other named entries of that newest take's Monday-to-Sunday week are read
    once each. More than `WEEK_ENTRY_LIMIT` named entries in the week drop the
    summary without reading any extra report; only readable reports count in
    the sums, and an empty week has no summary.
    """
    if limit <= 0:
        return HomeArchive(takes=(), week=None)
    base = Path(root) if root is not None else LIVE_TAKES_DIR
    entries: list[tuple[Path, str, dt.datetime]] = []
    for folder, stem in _archive_folders(base):
        moment = _summary_moment(stem)
        if moment is not None:
            entries.append((folder, stem, moment))

    rows: list[TakeSummary] = []
    summaries: dict[Path, TakeSummary] = {}
    attempted: set[Path] = set()
    for folder, stem, _moment in entries:
        attempted.add(folder)
        summary = _read_summary(folder, stem)
        if summary is None:
            continue
        rows.append(summary)
        summaries[folder] = summary
        if len(rows) >= limit:
            break
    taken = tuple(rows)
    if not taken:
        return HomeArchive(takes=taken, week=None)

    newest_date = taken[0].moment.date()
    monday = newest_date - dt.timedelta(days=newest_date.weekday())
    sunday = monday + dt.timedelta(days=6)
    week_entries = [
        (folder, stem)
        for folder, stem, moment in entries
        if monday <= moment.date() <= sunday
    ]
    if len(week_entries) > WEEK_ENTRY_LIMIT:
        return HomeArchive(takes=taken, week=None)

    week_rows: list[TakeSummary] = []
    for folder, stem in week_entries:
        if folder in attempted:
            summary = summaries.get(folder)
        else:
            summary = _read_summary(folder, stem)
        if summary is not None:
            week_rows.append(summary)
    if not week_rows:
        return HomeArchive(takes=taken, week=None)
    return HomeArchive(
        takes=taken,
        week=WeekSummary(
            monday=monday,
            sunday=sunday,
            takes=len(week_rows),
            notes=sum(row.notes for row in week_rows),
            seconds=sum(row.duration for row in week_rows),
        ),
    )


def automatic_reading_dir(take_dir: str | Path) -> Path:
    """The immutable first interpretation's archive directory for one take."""
    return Path(take_dir) / READINGS_DIRNAME / AUTOMATIC_READING_DIRNAME


def corrected_readings_dir(take_dir: str | Path) -> Path:
    """The parent directory holding a take's numbered corrected readings."""
    return Path(take_dir) / READINGS_DIRNAME / CORRECTED_READINGS_DIRNAME


def corrected_reading_dir(take_dir: str | Path, version: int) -> Path:
    """One corrected-reading archive (`v001`, `v002`, …); versions start at 1."""
    if version < 1:
        raise ValueError("corrected reading versions start at 1")
    return corrected_readings_dir(take_dir) / f"v{version:03d}"


def sidecar_path(take_dir: str | Path, stem: str | None = None) -> Path:
    """The take's live/final audit sidecar, under its folder.

    `stem` defaults to the folder's own name (the layout's rule: one
    sub-folder per take, the folder IS the stem).
    """
    d = Path(take_dir)
    return d / f"{stem or d.name}{SIDECAR_SUFFIX}"


def read_sidecar(take_dir: str | Path, stem: str | None = None) -> dict | None:
    """The take's archived live/final audit, or None (never a guess).

    The ONE reader of the sidecar (the coherence aggregator, the drift
    watch, the weekly report): a missing, corrupt or non-dict file means
    "no audit", not an exception.
    """
    try:
        data = json.loads(sidecar_path(take_dir, stem).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def evidence_path(audio_path: str | Path) -> Path:
    """The evidence cache next to its audio: `<audio-stem>.observation.npz`."""
    return Path(audio_path).with_suffix(EVIDENCE_SUFFIX)


def has_artifacts(stem_path_prefix: str | Path, extras: tuple[str, ...] = ()) -> list[str]:
    """The suffixes of the take's artifacts that EXIST on disk.

    The export announcer's rule (a half-written export must never be
    announced complete), in one place: `extras` (the conditional ones,
    `.wav`/`.pdf`/the sidecar) are checked the same way.
    """
    base = str(stem_path_prefix)
    return [s for s in (*ARTIFACTS, *extras) if Path(base + s).exists()]

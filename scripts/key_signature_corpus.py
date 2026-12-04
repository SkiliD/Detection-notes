"""Re-measure the key figures quoted in docs/agents/notation-and-export.md.

The export notes quote one dated measurement of the take corpus: how many
folders hold a readable report, the detected keys, how many notes the pre-fix
sharp-only export rule would respell and to which side, and how many takes
change key signature under the signature-aware rule. Those numbers were
hand-copied once; this script produces them from the corpus instead.

It reads the exported reports (`<stem>.json`) of `prises_live/` and, when
present beside it, the three reference takes (`chant.wav`, `demo.wav`,
`prise2.wav`). The baseline ("the pre-fix rule") is HEAD's export code on
2026-12-03 (`src/v2m/core/musicxml.py` then): its `_key_fifths` looked a minor
key's relative major up by SHARP names, so D#/G#/A# missed the table and
answered C major (0), and its `_pitch_xml` spelled every black key as a sharp
whatever the signature said.

Usage:
    python scripts/key_signature_corpus.py
    python scripts/key_signature_corpus.py --corpus prises_live --reference chant.wav
    python scripts/key_signature_corpus.py --reference   # folder corpus only
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from v2m.core.music import FIFTHS_BY_TONIC, NOTE_NAMES, Pitch, key_fifths, spell
from v2m.core.pipeline import analyze_file
from v2m.core.takes import read_report

REFERENCE_TAKES = ("chant.wav", "demo.wav", "prise2.wav")
DEFAULT_CORPUS = Path("prises_live")

# The pre-fix export rule (HEAD on 2026-12-03; see the module docstring).
_OLD_FIFTHS_MAJOR = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
}
_OLD_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
_PITCH_CLASS_BY_NAME = {name: pitch_class for pitch_class, name in enumerate(NOTE_NAMES)}
_PITCH_CLASS_BY_NAME.update(
    {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4}
)
_KNOWN_TONICS = frozenset(FIFTHS_BY_TONIC)


@dataclass(frozen=True)
class Reading:
    """One detected key and the MIDI numbers it was read over."""

    label: str
    midis: tuple[int, ...]


@dataclass(frozen=True)
class FolderCounts:
    """What the corpus folders hold, one bucket per folder."""

    total: int = 0
    readable: int = 0
    empty: int = 0
    comparison_only: int = 0
    trace_only: int = 0
    unreadable: int = 0
    other: int = 0

    @property
    def without_report(self) -> int:
        """Folders with no readable report, as the sum of their buckets."""
        return (
            self.empty
            + self.comparison_only
            + self.trace_only
            + self.unreadable
            + self.other
        )


@dataclass(frozen=True)
class Measurement:
    """The figures the export notes quote."""

    readings: tuple[Reading, ...]
    distribution: Counter[str]
    flat: int
    sharp: int
    natural: int
    unchanged: int
    flat_spellings: Counter[str]
    sharp_spellings: Counter[str]
    signature_changes: Counter[str]

    @property
    def notes(self) -> int:
        return sum(len(reading.midis) for reading in self.readings)

    @property
    def changed(self) -> int:
        return self.flat + self.sharp + self.natural

    @property
    def signatures_changed(self) -> int:
        return sum(self.signature_changes.values())


def _split_label(label: str) -> tuple[str, str]:
    """A key label as (tonic, mode); a malformed one is not a reading."""
    tonic, _, mode = label.strip().partition(" ")
    if not tonic or mode not in ("major", "minor"):
        raise ValueError(f"not a key label: {label!r}")
    return tonic, mode


def _old_key_fifths(tonic: str, mode: str) -> int:
    """The pre-fix `_key_fifths`: a minor key's relative major by SHARP name.

    The detector emits sharp tonic labels; a flat label (which the old code
    would have raised on) is normalized to its sharp pitch class so a
    hand-built corpus can still be measured.
    """
    if mode == "minor":
        pitch_class = _PITCH_CLASS_BY_NAME.get(tonic)
        if pitch_class is None:
            return 0
        t = NOTE_NAMES[(pitch_class + 3) % 12]
    else:
        t = tonic
    if t in _OLD_FIFTHS_MAJOR:
        return _OLD_FIFTHS_MAJOR[t]
    return _OLD_FIFTHS_MAJOR.get(_OLD_ENHARMONIC.get(t, t), 0)


def _as_midi(value: object) -> int | None:
    """An integral MIDI number, or None (a fractional one is not a note)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _reading(label: str, midis: Sequence[object]) -> Reading | None:
    """One reading, or None: known tonic, parseable label, integral MIDI notes."""
    try:
        tonic, _ = _split_label(label)
    except ValueError:
        return None
    if tonic not in _KNOWN_TONICS:
        return None
    values: list[int] = []
    for value in midis:
        midi = _as_midi(value)
        if midi is None:
            return None
        values.append(midi)
    return Reading(label, tuple(values))


def _reading_from_report(report: dict | None) -> Reading | None:
    """A readable report's key and notes, or None (the notes' definition)."""
    if not isinstance(report, dict):
        return None
    notes = report.get("notes")
    key = report.get("key")
    if not isinstance(notes, list) or not notes:
        return None
    if not isinstance(key, dict) or not isinstance(key.get("best"), str):
        return None
    midis: list[object] = []
    for note in notes:
        if not isinstance(note, dict):
            return None
        midis.append(note.get("midi"))
    return _reading(key["best"], midis)


def read_folders(root: Path) -> tuple[FolderCounts, tuple[Reading, ...]]:
    """Count the take folders and read every report that parses."""
    total = readable = empty = comparison_only = trace_only = 0
    unreadable = other = 0
    readings: list[Reading] = []
    for folder in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        total += 1
        if not any(folder.iterdir()):
            empty += 1
            continue
        report_path = folder / f"{folder.name}.json"
        if report_path.exists():
            reading = _reading_from_report(read_report(report_path))
            if reading is None:
                unreadable += 1
            else:
                readable += 1
                readings.append(reading)
            continue
        if (folder / f"{folder.name}.live_vs_final.json").exists():
            comparison_only += 1
        elif (folder / f"{folder.name}.trace.json").exists():
            trace_only += 1
        else:
            other += 1
    counts = FolderCounts(
        total=total,
        readable=readable,
        empty=empty,
        comparison_only=comparison_only,
        trace_only=trace_only,
        unreadable=unreadable,
        other=other,
    )
    return counts, tuple(readings)


def reference_paths(corpus: Path, override: Sequence[Path] | None) -> list[Path]:
    """The reference takes to read: the override, or the three beside the corpus."""
    if override is not None:
        return list(override)
    return [corpus.parent / name for name in REFERENCE_TAKES]


def read_reference(
    path: Path, analyze: Callable[[str], object] = analyze_file
) -> Reading | None:
    """One reference audio file as a reading, or None when it has no key."""
    if not path.is_file():
        return None
    outcome = analyze(str(path))
    result = getattr(outcome, "analysis", outcome)
    key = getattr(result, "key", None)
    notes = getattr(result, "notes", None)
    best = getattr(key, "best", None)
    label = getattr(best, "label", None)
    if not isinstance(label, str) or not notes:
        return None
    return _reading(label, [getattr(note, "midi", None) for note in notes])


def read_references(
    paths: Sequence[Path], analyze: Callable[[str], object] = analyze_file
) -> tuple[tuple[str, ...], tuple[Reading, ...]]:
    """The reference takes that yielded a reading, by name, and their readings."""
    names: list[str] = []
    readings: list[Reading] = []
    for path in paths:
        reading = read_reference(path, analyze)
        if reading is not None:
            names.append(path.name)
            readings.append(reading)
    return tuple(names), tuple(readings)


def measure(readings: Sequence[Reading]) -> Measurement:
    """The distribution, the respellings and the signature changes."""
    distribution: Counter[str] = Counter()
    signature_changes: Counter[str] = Counter()
    flat_spellings: Counter[str] = Counter()
    sharp_spellings: Counter[str] = Counter()
    flat = sharp = natural = unchanged = 0
    for reading in readings:
        distribution[reading.label] += 1
        tonic, mode = _split_label(reading.label)
        fifths = key_fifths(reading.label)
        if _old_key_fifths(tonic, mode) != fifths:
            signature_changes[reading.label] += 1
        for midi in reading.midis:
            old_name = NOTE_NAMES[midi % 12]
            old_spelling = (old_name[0], 1 if old_name.endswith("#") else 0)
            pitch = spell(midi, fifths)
            if (pitch.letter, pitch.alter) == old_spelling:
                unchanged += 1
            elif pitch.alter < 0:
                flat += 1
                flat_spellings[_spelling_name(pitch)] += 1
            elif pitch.alter > 0:
                sharp += 1
                sharp_spellings[_spelling_name(pitch)] += 1
            else:
                natural += 1
    return Measurement(
        readings=tuple(readings),
        distribution=distribution,
        flat=flat,
        sharp=sharp,
        natural=natural,
        unchanged=unchanged,
        flat_spellings=flat_spellings,
        sharp_spellings=sharp_spellings,
        signature_changes=signature_changes,
    )


def _note_count(n: int) -> str:
    return f"{n} note" if n == 1 else f"{n} notes"


def _spelling_name(pitch: Pitch) -> str:
    accidental = "#" * pitch.alter if pitch.alter > 0 else "b" * -pitch.alter
    return f"{pitch.letter}{accidental}"


def _spelling_summary(spellings: Counter[str]) -> str:
    if not spellings:
        return ""
    ordered = sorted(spellings.items(), key=lambda item: (-item[1], item[0]))
    return " (" + ", ".join(f"{name} {count}" for name, count in ordered) + ")"


def _reading_count(n: int) -> str:
    return f"{n} reading" if n == 1 else f"{n} readings"


def render(
    corpus: Path,
    counts: FolderCounts,
    reference_names: Sequence[str],
    measured: Measurement,
) -> str:
    """The measurement as the lines the export notes quote."""
    lines = [
        f"Corpus: {corpus}",
        f"  folders: {counts.total}",
        f"  readable reports: {counts.readable}",
        f"  without a readable report: {counts.without_report}",
        f"    empty: {counts.empty}",
        f"    comparison-only (live/final JSON): {counts.comparison_only}",
        f"    trace-only: {counts.trace_only}",
        f"    unreadable report: {counts.unreadable}",
        f"    no report, no comparison: {counts.other}",
        "Reference takes: "
        + (f"{len(reference_names)} ({', '.join(reference_names)})" if reference_names else "none"),
        f"Readings: {len(measured.readings)} ({_note_count(measured.notes)})",
        f"Key distribution ({_reading_count(len(measured.readings))}):",
    ]
    if measured.distribution:
        for label, count in sorted(
            measured.distribution.items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"  {count:4d}  {label}")
    else:
        lines.append("  none")
    lines.extend(
        [
            f"Respellings against the pre-fix rule ({_note_count(measured.notes)}):",
            f"  to the flat side: {measured.flat}"
            f"{_spelling_summary(measured.flat_spellings)}",
            f"  to the sharp side: {measured.sharp}"
            f"{_spelling_summary(measured.sharp_spellings)}",
            f"  to a natural: {measured.natural}",
            f"  changed: {measured.changed} ({measured.unchanged} unchanged)",
        ]
    )
    if measured.signature_changes:
        lines.append(
            f"Signature changes ({measured.signatures_changed} of "
            f"{_reading_count(len(measured.readings))}):"
        )
        for label, count in sorted(
            measured.signature_changes.items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"  {count:4d}  {label}")
    else:
        lines.append("Signature changes: none")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="key_signature_corpus.py",
        description="Re-measure the take corpus's key distribution, flat-side "
        "respellings and signature changes quoted in the export notes.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS,
        help="take folders to scan (default: prises_live)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        nargs="*",
        default=None,
        help="audio takes to read instead of the default three beside the "
        "corpus (chant.wav, demo.wav, prise2.wav; no value reads none)",
    )
    args = parser.parse_args(argv)

    corpus: Path = args.corpus
    if not corpus.is_dir():
        print(f"no take folder: {corpus}")
        return 2
    counts, readings = read_folders(corpus)
    reference_names, reference_readings = read_references(
        reference_paths(corpus, args.reference)
    )
    measured = measure((*readings, *reference_readings))
    print(render(corpus, counts, reference_names, measured))
    return 0


if __name__ == "__main__":  # pragma: no cover - manual diagnostic
    raise SystemExit(main())

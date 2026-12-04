"""The ear-verified truth file: one schema, one validator, one conversion.

`prises_verite/` holds takes whose notes a human checked by ear. The guide
writes their `<take>.truth.json`; the diagnostics, the corpus drift net and
the test harness all read the same notes. This module owns the contract:
`audio` and `checked_by`, then `midi`/`start`/`end` per note, converted to the
ONE `SungNote` the accuracy harness measures. The guide and
`score_accuracy.py --truth` are adapters of this seam.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .i18n import tr
from .music import PIANO_MAX_MIDI, PIANO_MIN_MIDI

TRUTH_SUFFIX = ".truth.json"
CORPUS_MIN_NOTES = 4
CORPUS_MAX_NOTES = 12


def in_corpus_note_range(count: int) -> bool:
    """Whether a truth's note count obeys the corpus README's phrase rule.

    The 4–12-note rule is a SELECTION rule, not a schema rule: a shorter
    truth still loads for scoring, but it can neither enter the corpus nor
    arm its drift gate. The guide's `--audit` and the corpus tests share
    this predicate so they cannot drift apart.
    """
    return CORPUS_MIN_NOTES <= count <= CORPUS_MAX_NOTES


@dataclass(frozen=True)
class SungNote:
    """A note actually sung (the reference).

    `amp`: the note's RELATIVE amplitude in the take (1.0 by default) — it is
    what manufactures the accents the attack strength must read. `lyric` is
    the optional syllable a truth file may carry; synthesis ignores it.
    """

    midi: int
    start_s: float
    dur_s: float
    amp: float = 1.0
    lyric: str | None = None

    @property
    def hz(self) -> float:
        return 440.0 * 2.0 ** ((self.midi - 69) / 12.0)


@dataclass(frozen=True)
class TruthTake:
    """One validated truth file, already converted to sung notes."""

    audio: str
    checked_by: str
    notes: tuple[SungNote, ...]


class TruthError(ValueError):
    """A truth file the contract refuses; `errors` names every reason."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


def expected_audio_name(path: Path | str) -> str:
    """The WAV a `<take>.truth.json` names, derived from its own filename."""
    path = Path(path)
    name = path.name
    stem = name[: -len(TRUTH_SUFFIX)] if name.endswith(TRUTH_SUFFIX) else path.stem
    return stem + ".wav"


def validate_truth(data: object, audio_name: str) -> list[str]:
    """Blocking errors of a truth object (empty list = valid).

    The piano range, the timing order and the overlap rule are the contract
    the guide and the scoring script both enforce; `audio_name` is the WAV
    the truth claims to describe, never a guess from the stem.
    """
    if not isinstance(data, dict):
        return [tr("err truth object")]
    errors: list[str] = []
    if data.get("audio") != audio_name:
        errors.append(tr("err truth audio").format(actual=data.get("audio"), expected=audio_name))
    if data.get("checked_by") != "humain":
        errors.append(tr("err truth checked_by"))
    notes = data.get("notes")
    if not isinstance(notes, list) or not notes:
        errors.append(tr("err truth notes"))
        return errors

    previous_end = -1.0
    for index, note in enumerate(notes):
        if not isinstance(note, dict):
            errors.append(tr("err truth note").format(index=index))
            continue
        missing = [key for key in ("midi", "start", "end") if key not in note]
        if missing:
            errors.append(tr("err truth missing").format(index=index, missing=missing))
            continue
        lyric = note.get("lyric")
        if lyric is not None and not isinstance(lyric, str):
            errors.append(tr("err truth lyric").format(index=index))
        midi, start, end = note["midi"], note["start"], note["end"]
        if not isinstance(midi, int) or not PIANO_MIN_MIDI <= midi <= PIANO_MAX_MIDI:
            errors.append(
                tr("err truth midi").format(
                    index=index,
                    midi=midi,
                    low=PIANO_MIN_MIDI,
                    high=PIANO_MAX_MIDI,
                )
            )
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
        ):
            errors.append(tr("err truth numeric").format(index=index))
            continue
        if not _finite(start) or not _finite(end):
            errors.append(tr("err truth finite").format(index=index))
            continue
        if start < 0 or end < 0:
            errors.append(tr("err truth bounds").format(index=index, start=start, end=end))
        if end <= start:
            errors.append(tr("err truth end").format(index=index, end=end, start=start))
        if start < previous_end:
            errors.append(
                tr("err truth overlap").format(
                    index=index, start=start, previous=previous_end
                )
            )
        previous_end = max(previous_end, float(end))
    return errors


def _finite(value: float | int) -> bool:
    """True for a finite number; huge JSON integers are finite-but-unusable."""
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def write_truth(
    path: Path | str,
    *,
    name: str,
    audio: str,
    recorded: str,
    checked_by: str,
    notes: Sequence[Mapping[str, object]],
) -> None:
    """Write the wire document both guide paths emit, in one spelling.

    `notes` carries the guide's measured fields; this function owns the
    top-level keys, the per-note keys and the file encoding/indentation, so
    a new field cannot land on one write path and miss the other.
    """
    document = {
        "name": name,
        "audio": audio,
        "recorded": recorded,
        "checked_by": checked_by,
        "notes": [_wire_note(note) for note in notes],
    }
    Path(path).write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")


def _wire_note(note: Mapping[str, object]) -> dict[str, object]:
    unknown = set(note) - {"midi", "start", "end", "lyric"}
    if unknown:
        raise ValueError(f"unknown truth note field(s): {sorted(unknown)}")
    wire: dict[str, object] = {key: note[key] for key in ("midi", "start", "end")}
    lyric = note.get("lyric")
    # keep ANY present value: a bad lyric must reach the validator and be
    # refused, never disappear on the way out
    if lyric is not None:
        wire["lyric"] = lyric
    return wire


def load_truth(path: Path | str, audio_name: str | None = None) -> TruthTake:
    """Read and validate one truth file; `TruthError` names every refusal.

    `audio_name` defaults to the WAV beside the truth (the guide's layout), so
    a corpus file validates against its own take. The scoring script passes
    the actual audio filename instead, because its truth may sit elsewhere.
    """
    path = Path(path)
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TruthError([str(exc)]) from exc
    expected = audio_name or expected_audio_name(path)
    errors = validate_truth(data, expected)
    if errors:
        raise TruthError(errors)
    return TruthTake(
        audio=str(data["audio"]),
        checked_by=str(data["checked_by"]),
        notes=tuple(
            SungNote(
                midi=int(note["midi"]),
                start_s=float(note["start"]),
                dur_s=float(note["end"]) - float(note["start"]),
                lyric=note.get("lyric") if isinstance(note.get("lyric"), str) else None,
            )
            for note in data["notes"]
        ),
    )

"""Field rules for the frozen exported reading document (`<stem>.json`).

The format has one writer, `report._report_payload`, and several readers of
different weights. `reading_archives` and `companion` build the typed
`ReadingDocument`; the home archive (`takes`) summarises a take and
`verify_take` checks a take's WAV/JSON pair without importing the engraving
stack. This module is a stdlib-only LEAF so those lighter readers share the
one acceptance rule without pulling in `notes` (numpy, observation, pitch):

- `note_row`: one accepted row as plain numbers; a row is a dict with finite
  `start_s` / `end_s`, `start_s >= 0`, `end_s >= start_s`, an int `midi` in
  0..127 and finite `confidence` / `strength` (0.0 when absent);
- `declared_tempo`: the document's finite, strictly positive BPM, or None;
- `tempo_bpm`: that BPM with the 120.0 fallback `BeatGrid` applies;
- `declared_duration`: the declared length (0.0 when absent), finite and
  non-negative;
- `reported_n_notes`: the declared note count when it is a non-boolean int.

Every refused field is named by `InvalidReading.field`, which keeps a
failure testable without matching a sentence. The effective duration
(`max(duration_s, last note end)`) belongs to `reading_document`, which
uses these rules to build its typed value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_BPM = 120.0
DEFAULT_CONFIDENCE = 0.0
DEFAULT_STRENGTH = 0.0


class InvalidReading(ValueError):
    """A document (or one of its rows) the frozen format cannot describe.

    `field` names the input that was refused: the document itself, the
    `notes` list, a row field (`start_s`, `end_s`, `midi`, `confidence`,
    `strength`) or `duration_s`. Adapters translate it into their own
    vocabulary; they never parse the message.
    """

    def __init__(self, field: str) -> None:
        super().__init__(field)
        self.field = field


@dataclass(frozen=True)
class NoteRow:
    """One accepted note row, as plain numbers (no engraving objects)."""

    start_s: float
    end_s: float
    midi: int
    confidence: float
    strength: float


def finite_number(value: object, field: str) -> float:
    """`value` as a finite float, or `InvalidReading(field)`.

    A bool is not a number here even though Python's `bool` subclasses
    `int`: `true` in a timing field is a foreign document, and silently
    reading it as 1.0 would hide that. An int too large for a float is
    refused the same way instead of leaking an `OverflowError`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidReading(field)
    try:
        number = float(value)
    except OverflowError:
        raise InvalidReading(field) from None
    if not math.isfinite(number):
        raise InvalidReading(field)
    return number


def note_row(item: object) -> NoteRow:
    """One note row, accepted or refused by the frozen-format rule."""
    if not isinstance(item, dict):
        raise InvalidReading("notes")
    if not all(key in item for key in ("start_s", "end_s", "midi")):
        raise InvalidReading("notes")
    start = finite_number(item["start_s"], "start_s")
    if start < 0.0:
        raise InvalidReading("start_s")
    end = finite_number(item["end_s"], "end_s")
    if end < start:
        raise InvalidReading("end_s")
    midi = item["midi"]
    if isinstance(midi, bool) or not isinstance(midi, int) or not 0 <= midi <= 127:
        raise InvalidReading("midi")
    confidence = finite_number(item.get("confidence", DEFAULT_CONFIDENCE), "confidence")
    strength = finite_number(item.get("strength", DEFAULT_STRENGTH), "strength")
    return NoteRow(
        start_s=start,
        end_s=end,
        midi=midi,
        confidence=confidence,
        strength=strength,
    )


def declared_tempo(payload: object) -> float | None:
    """The document's BPM when it is a finite, strictly positive number.

    An absent, unusable or non-positive tempo is None: callers that show a
    tempo omit it (`takes`), while callers that need a grid take the 120.0
    fallback through `tempo_bpm`.
    """
    if not isinstance(payload, dict):
        return None
    tempo = payload.get("tempo")
    if not isinstance(tempo, dict):
        return None
    try:
        bpm = finite_number(tempo.get("bpm"), "tempo")
    except InvalidReading:
        return None
    return bpm if bpm > 0.0 else None


def tempo_bpm(payload: object) -> float:
    """The document's BPM, or 120.0 when the tempo is absent or unusable.

    An unusable tempo is a FALLBACK, not a refusal: a tempo-less document
    still carries notes worth comparing. A NaN or a negative value cannot
    build a grid, so it takes the same fallback.
    """
    bpm = declared_tempo(payload)
    return DEFAULT_BPM if bpm is None else bpm


def declared_duration(payload: object) -> float:
    """The document's declared length, or 0.0 when the key is absent.

    Finite and non-negative: a document cannot declare a negative or
    non-finite length. The effective duration that keeps a document
    coherent with its last note is `reading_document`'s rule.
    """
    if not isinstance(payload, dict):
        raise InvalidReading("document")
    duration = finite_number(payload.get("duration_s", 0.0), "duration_s")
    if duration < 0.0:
        raise InvalidReading("duration_s")
    return duration


def reported_n_notes(payload: object) -> int | None:
    """The document's declared note count when it is a non-boolean int."""
    if not isinstance(payload, dict):
        return None
    count = payload.get("n_notes")
    if isinstance(count, bool) or not isinstance(count, int):
        return None
    return count


__all__ = [
    "DEFAULT_BPM",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_STRENGTH",
    "InvalidReading",
    "NoteRow",
    "declared_duration",
    "declared_tempo",
    "finite_number",
    "note_row",
    "reported_n_notes",
    "tempo_bpm",
]

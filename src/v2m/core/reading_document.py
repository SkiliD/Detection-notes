"""One reader for the FROZEN exported reading document (`<stem>.json`).

The format has one writer, `report._report_payload`, and three readers: a
take's archive, the loopback companion, and the phrase comparison. They keep
their own refusal vocabulary, but this module owns the one acceptance rule
beside the frozen format, so a row means the same thing to every adapter.
It deliberately does not know what an adapter does with a refusal:

- `reading_archives` skips the archive (None);
- `companion` raises its own `BadCompare("exported")`;
- `phrase` keeps its line-oriented output and returns no lines.

The rule, and why each part of it:

- the document is a dict with a `notes` list; an empty list is a document
  (an archive can legitimately hold a reading with no notes);
- a row is a dict with finite `start_s` / `end_s`, `start_s >= 0`, and
  `end_s >= start_s`. ZERO-LENGTH rows are accepted because the frozen
  archive already accepts them and refuses to rewrite an old take: a
  zero-length note is useless to a singer, but it is still a row the writer
  could have produced, and the effective duration below keeps the document
  coherent;
- `midi` is an int in 0..127. The writer only produces ints, so a float, a
  string or a bool is a foreign document, not an old one;
- an absent confidence is 0.0, never 1.0: absence is missing evidence, and
  inventing certainty would overstate the archive. The conservative value
  wins. `strength` follows the same rule;
- `tempo.bpm` is used when it is a finite positive number; otherwise the
  grid falls back to 120.0 (the same fallback `BeatGrid` applies);
- `duration_s` must be finite and non-negative; the EFFECTIVE duration is
  `max(duration_s, last note end)`, so a document that understates its
  length cannot truncate the comparison, and one that overstates it keeps
  the silence it declares.

Every refused field is named by `InvalidReading.field`, which keeps the
failure testable without matching a sentence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .notes import Note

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
class ReadingDocument:
    """One exported reading, typed: accepted notes, tempo and real duration.

    `notes` is a tuple in DOCUMENT order (the phrase comparison sorts its
    own copy by onset; the archive keeps the order it was written in).
    `duration_s` is already the effective duration described above.
    """

    notes: tuple[Note, ...]
    bpm: float
    duration_s: float

    @property
    def n_notes(self) -> int:
        """How many rows the document accepted."""
        return len(self.notes)


def _finite_number(value: object, field: str) -> float:
    """`value` as a finite float, or `InvalidReading(field)`.

    A bool is not a number here even though Python's `bool` subclasses
    `int`: `true` in a timing field is a foreign document, and silently
    reading it as 1.0 would hide that.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidReading(field)
    number = float(value)
    if not math.isfinite(number):
        raise InvalidReading(field)
    return number


def _row_note(item: object) -> Note:
    """One note row, accepted or refused by the frozen-format rule."""
    if not isinstance(item, dict):
        raise InvalidReading("notes")
    if not all(key in item for key in ("start_s", "end_s", "midi")):
        raise InvalidReading("notes")
    start = _finite_number(item["start_s"], "start_s")
    if start < 0.0:
        raise InvalidReading("start_s")
    end = _finite_number(item["end_s"], "end_s")
    if end < start:
        raise InvalidReading("end_s")
    midi = item["midi"]
    if isinstance(midi, bool) or not isinstance(midi, int) or not 0 <= midi <= 127:
        raise InvalidReading("midi")
    confidence = _finite_number(item.get("confidence", DEFAULT_CONFIDENCE), "confidence")
    strength = _finite_number(item.get("strength", DEFAULT_STRENGTH), "strength")
    return Note(
        start=start,
        end=end,
        midi=midi,
        confidence=confidence,
        strength=strength,
    )


def _tempo_bpm(payload: dict) -> float:
    """The document's BPM, or 120.0 when the tempo is absent or unusable.

    An unusable tempo is a FALLBACK, not a refusal: the archive and phrase
    readers already treated it as one, and a tempo-less document still
    carries notes worth comparing. A NaN or a negative value cannot build
    a grid, so it takes the same fallback.
    """
    tempo = payload.get("tempo")
    if not isinstance(tempo, dict):
        return DEFAULT_BPM
    try:
        bpm = _finite_number(tempo.get("bpm", DEFAULT_BPM), "tempo")
    except InvalidReading:
        return DEFAULT_BPM
    return bpm if bpm > 0.0 else DEFAULT_BPM


def read_reading_document(payload: object) -> ReadingDocument:
    """Read one exported reading document, or raise `InvalidReading`.

    All-or-nothing: one refused row refuses the document. A comparison
    over a silently thinned reading would claim a difference the document
    never described, so the adapters decide how to show the refusal (a
    skipped archive, a 400, no comparison lines) rather than losing rows.
    """
    if not isinstance(payload, dict):
        raise InvalidReading("document")
    rows = payload.get("notes")
    if not isinstance(rows, list):
        raise InvalidReading("notes")
    notes = tuple(_row_note(item) for item in rows)
    duration = _finite_number(payload.get("duration_s", 0.0), "duration_s")
    if duration < 0.0:
        raise InvalidReading("duration_s")
    effective_duration = max(duration, max((note.end for note in notes), default=0.0))
    return ReadingDocument(
        notes=notes,
        bpm=_tempo_bpm(payload),
        duration_s=effective_duration,
    )


__all__ = [
    "DEFAULT_BPM",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_STRENGTH",
    "InvalidReading",
    "ReadingDocument",
    "read_reading_document",
]

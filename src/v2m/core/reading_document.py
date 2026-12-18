"""One reader for the FROZEN exported reading document (`<stem>.json`).

The format has one writer, `report._report_payload`, and several readers:
a take's archive, the loopback companion, the phrase comparison, the home
archive's take summaries and `verify_take`. They keep their own refusal
vocabulary, but this module owns the one all-or-nothing acceptance rule
beside the frozen format, so a row means the same thing to every adapter.
The field rules themselves live in `reading_rules` (a stdlib-only leaf) so
the home archive and `verify_take` can apply them without importing the
engraving stack. This module deliberately does not know what an adapter
does with a refusal:

- `reading_archives` skips the archive (None);
- `companion` raises its own `BadCompare("exported")`;
- `phrase` keeps its line-oriented output and returns no lines;
- `takes` skips a refused row in the preview and an unreadable summary;
- `verify_take` reports `STATUS_UNREADABLE` instead of raising.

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

`ReadingDocument.rows` keeps the caller's accepted row dicts in document
order (figure, names, positions intact), so the phrase comparison reads
the validated rows instead of opening `payload["notes"]` a second time.

Every refused field is named by `InvalidReading.field`, which keeps the
failure testable without matching a sentence.
"""

from __future__ import annotations

from dataclasses import dataclass

from .notes import Note
from .reading_rules import (
    DEFAULT_BPM,
    DEFAULT_CONFIDENCE,
    DEFAULT_STRENGTH,
    InvalidReading,
    declared_duration,
    note_row,
    tempo_bpm,
)


@dataclass(frozen=True)
class ReadingDocument:
    """One exported reading, typed: accepted notes, tempo and real duration.

    `notes` is a tuple in DOCUMENT order (the phrase comparison sorts its
    own copy by onset; the archive keeps the order it was written in).
    `rows` are the caller's accepted dicts in the same order, unchanged.
    `duration_s` is already the effective duration described above.
    """

    notes: tuple[Note, ...]
    bpm: float
    duration_s: float
    rows: tuple[dict, ...]

    @property
    def n_notes(self) -> int:
        """How many rows the document accepted."""
        return len(self.notes)


def read_reading_document(payload: object) -> ReadingDocument:
    """Read one exported reading document, or raise `InvalidReading`.

    All-or-nothing: one refused row refuses the document. A comparison
    over a silently thinned reading would claim a difference the document
    never described, so the adapters decide how to show the refusal (a
    skipped archive, a 400, no comparison lines) rather than losing rows.
    """
    if not isinstance(payload, dict):
        raise InvalidReading("document")
    raw_rows = payload.get("notes")
    if not isinstance(raw_rows, list):
        raise InvalidReading("notes")
    notes: list[Note] = []
    rows: list[dict] = []
    for item in raw_rows:
        row = note_row(item)
        rows.append(item)
        notes.append(
            Note(
                start=row.start_s,
                end=row.end_s,
                midi=row.midi,
                confidence=row.confidence,
                strength=row.strength,
            )
        )
    duration = declared_duration(payload)
    effective_duration = max(duration, max((note.end for note in notes), default=0.0))
    return ReadingDocument(
        notes=tuple(notes),
        bpm=tempo_bpm(payload),
        duration_s=effective_duration,
        rows=tuple(rows),
    )


__all__ = [
    "DEFAULT_BPM",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_STRENGTH",
    "InvalidReading",
    "ReadingDocument",
    "read_reading_document",
]

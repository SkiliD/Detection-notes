"""Side-by-side comparison of two takes of the same phrase: ONE engine.

The user works by repetition: sing a phrase, listen, sing it again. This
module compares the takes with the matching policy shared by the other
two-reading comparison
(`core.compare.chronological_pairs`):
each note of take A pairs with a note of take B through one chronological
dynamic program (an association costs its onset shift, an unpaired note
costs a beat — so a nearest-first choice cannot spend a partner a later
note needed), and every pairing is CLASSIFIED:

- `same`: identical pitch, onset within the window — the phrase is
  stable there;
- `off1`: a ±1-semitone neighbour, within the window — the same sung
  degree read by two roundings (the same family the live/final gap
  decomposes into; a take-to-tune-of-the-day difference, not a mistake);
- `shifted`: same pitch, onset beyond the window — the note moved in
  TIME (the measured case: hesitation, an extra breath);
- `moved`: a real pitch change — the singer sang something different;
- plus the counts the net cannot pair: notes take A sang that take B
  has no counterpart for (`missing`), and the reverse (`added`).

The window is the SAME rule as the live/final net: the largest of the
take's grid sixteenth and the segmenter's 0.10 s dating lead — a
time-shifted label under one sixteenth is the same reading, not a move.
A pair only forms WITHIN ONE BEAT of take B (`60 / bpm_b`, the same
bound CONTEXT.md publishes): past a beat the two notes are not the same
event (the singer restructured the phrase) and the note is
missing/added instead.
The onsets are compared at a COMMON TEMPO: each take has its own BPM,
so the shift is expressed in the SECOND take's beats (`tempo-scaled`):
the same sung phrase at a slightly different tempo must not flood the
comparison with `shifted`. A ±1-label pairing never counts `shifted`
for its onset: the rounding family absorbs it.

The inputs are the takes' exported report dicts (`<stem>.json`, the
`export_result` schema: `notes` with `start_s`/`midi`, `tempo.bpm`),
read by `read_report` — missing or corrupt means None, never a guess
(the take is listed as unreadable, the comparison goes on without it).
Stdlib only: reading a take must not import the engraving stack (the
`core.takes` leaf rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .compare import LIVE_DATING_LEAD_S, chronological_pairs
from .reading_document import (
    DEFAULT_BPM,
    InvalidReading,
    ReadingDocument,
    read_reading_document,
)
from .takes import read_report

# The two reports' tempo disagreement that still counts as "the same
# phrase": beyond this relative gap the timing shift is dominated by the
# tempo change itself and the report says so instead of listing every
# note as shifted (measured: takes of one phrase sit within 2% of each
# other; a rehearsal speeding up 15% is a different reading, and each
# note's shift would say nothing useful).
TEMPO_TOLERANCE = 0.05


@dataclass(frozen=True)
class Pair:
    """One note of take A and its counterpart in take B.

    `reason` is the classification above; `shift_s` is the signed onset
    shift (B minus tempo-scaled A, seconds of B); `shift_beats` is the same shift in
    take B's quarter beats (the tempo-scaled view the singer reads).
    """

    a_index: int
    b_index: int
    midi_a: int
    midi_b: int
    reason: str
    shift_s: float
    shift_beats: float


@dataclass(frozen=True)
class PhraseComparison:
    """The full side-by-side of two takes, ready to print or archive.

    `paired` is every pairing (same + off1 + shifted + moved); the
    counts are derived views. `notes_a`/`notes_b` are the plain dicts
    the caller passed (for the drill-down: names, figures).
    """

    stem_a: str
    stem_b: str
    bpm_a: float
    bpm_b: float
    paired: list[Pair]
    missing: list[int]  # indexes into A: no B note near enough to pair
    added: list[int]  # indexes into B: no A note claimed them
    tempo_ratio: float  # bpm_b / bpm_a
    notes_a: list[dict]  # the plain report notes (the drill-down reads them)
    notes_b: list[dict]

    @property
    def n_same(self) -> int:
        return sum(1 for p in self.paired if p.reason == "same")

    @property
    def n_off1(self) -> int:
        return sum(1 for p in self.paired if p.reason == "off1")

    @property
    def n_shifted(self) -> int:
        return sum(1 for p in self.paired if p.reason == "shifted")

    @property
    def n_moved(self) -> int:
        return sum(1 for p in self.paired if p.reason == "moved")

    @property
    def stable(self) -> bool:
        """True when the two takes read as the same performance.

        The ±1 family is tolerated (a rounding, not a musical fact); a
        real time shift or pitch change is not — the singer re-sang
        something, and the verdict must say so. The counts only have to
        agree: an absorbed glide on one side lands as missing/added and
        fails the verdict honestly.
        """
        return not self.missing and not self.added and self.n_moved == 0 and self.n_shifted == 0


def _bpm_of(report: dict, document: ReadingDocument | None = None) -> float:
    """The report's BPM, through the one frozen-document reader.

    The reader owns the fallback too: an absent or unusable tempo is 120.0,
    the same value `BeatGrid` applies to a tempo-less result. A caller that
    already validated the document passes it, so the rows are read once.
    """
    if document is not None:
        return document.bpm
    try:
        return read_reading_document(report).bpm
    except InvalidReading:
        return DEFAULT_BPM


def _note_list(report: dict, document: ReadingDocument | None = None) -> list[dict]:
    """The report's accepted note dicts, in singing order.

    The lines stay DICTS: the comparison's drill-down reads `start_s` and
    `midi`, and the archive/JSON output keeps its existing shape. The shared
    reader decides whether the document is readable at all; when it refuses
    one row, the whole side has no lines (a silently thinned report would
    claim differences the document never described). A validated document
    skips the second read without changing that verdict.
    """
    if document is None:
        try:
            read_reading_document(report)
        except InvalidReading:
            return []
    # the reader accepted every row, so the caller's dicts are the lines:
    # they carry the figure the comparison drills into, which a Note does not
    rows = list(report["notes"])
    rows.sort(key=lambda item: float(item["start_s"]))
    return rows


def _pairing_window(grid_bpm: float) -> float:
    """The pairing tolerance: the same max(sixteenth, dating lead) rule as
    the live/final net (`core.compare.match_window`) — a time-shifted
    label under one sixteenth of take B is the same reading, not a move;
    the lead is the segmenter's dating (the measured tens of ms)."""
    return max(60.0 / grid_bpm / 4.0, LIVE_DATING_LEAD_S)


def compare_reports(
    a: dict,
    b: dict,
    stem_a: str = "A",
    stem_b: str = "B",
) -> PhraseComparison:
    """Compare two exported reports of the same phrase, side by side.

    Each side is validated by the shared reader once; the comparison below
    works from that verdict rather than re-reading the document.
    """
    return _compare_documents(a, b, stem_a, stem_b, None, None)


def _compare_documents(
    a: dict,
    b: dict,
    stem_a: str,
    stem_b: str,
    document_a: ReadingDocument | None,
    document_b: ReadingDocument | None,
) -> PhraseComparison:
    """Compare two reports whose documents may already be validated.

    The matching is `compare.chronological_pairs` over both onsets at
    once (tempo-scaled to take B): a chronological dynamic program with
    an explicit cost per association, missing note and added note. One-to-
    one is what the COUNTS mean: a missing note is one the singer did not
    re-sing, and a shared note would hide it — the extra A notes would read
    as bogus `moved` pairs against the wrong B note instead of `missing`.
    No association is ever formed beyond ONE BEAT of take B (`60 / bpm_b`,
    the bound CONTEXT.md publishes): past it the two notes are not the
    same sung event, and an unpaired note costs one beat while an
    association costs its shift — so the program keeps every pairing that
    exists instead of letting a nearest-first choice spend a partner a
    later note needed (the reading-diff case: before 0.4/0.7 s, after
    0/0.5 s at a 0.5 s beat pairs both ways only globally). The pairs then
    classify per the policy above, onsets judged at take B's tempo
    (beats), so a slightly different tempo does not read as a time shift.
    """
    if document_a is None or document_b is None:
        try:
            if document_a is None:
                document_a = read_reading_document(a)
            if document_b is None:
                document_b = read_reading_document(b)
        except InvalidReading:
            document_a = document_b = None
    notes_a = _note_list(a, document_a)
    notes_b = _note_list(b, document_b)
    bpm_a, bpm_b = _bpm_of(a, document_a), _bpm_of(b, document_b)
    scale_a = bpm_a / bpm_b
    tol = _pairing_window(bpm_b)
    beats_s = 60.0 / bpm_b  # one quarter beat of take B, in seconds

    # the onsets both sides are judged on: A tempo-scaled to B, then ONE
    # chronological alignment (a phrase has tens of notes, not thousands)
    starts_a = [float(na["start_s"]) * scale_a for na in notes_a]
    starts_b = [float(nb["start_s"]) for nb in notes_b]
    matches, missing, added = chronological_pairs(starts_a, starts_b, beats_s)
    pairs: dict[int, tuple[int, float]] = {
        ia: (ib, starts_b[ib] - starts_a[ia]) for ia, ib in matches
    }

    paired: list[Pair] = []
    for ia, na in enumerate(notes_a):
        if ia not in pairs:
            continue  # nothing of B inside one beat: not re-sung
        ib, shift = pairs[ia]
        nb = notes_b[ib]
        same_pitch = int(nb["midi"]) == int(na["midi"])
        if same_pitch and abs(shift) <= tol:
            reason = "same"
        elif abs(int(nb["midi"]) - int(na["midi"])) == 1:
            reason = "off1"  # the rounding family: the onset is absorbed
        elif same_pitch:
            reason = "shifted"
        else:
            reason = "moved"
        paired.append(
            Pair(
                a_index=ia,
                b_index=ib,
                midi_a=int(na["midi"]),
                midi_b=int(nb["midi"]),
                reason=reason,
                shift_s=round(shift, 4),
                shift_beats=round(shift / beats_s, 3) if beats_s else 0.0,
            )
        )
    # the reverse coverage: a B note the matching did not claim is one
    # take B sang that take A has nothing at that moment for
    return PhraseComparison(
        stem_a=stem_a,
        stem_b=stem_b,
        bpm_a=bpm_a,
        bpm_b=bpm_b,
        paired=paired,
        missing=missing,
        added=added,
        tempo_ratio=round(bpm_b / bpm_a, 4) if bpm_a else 1.0,
        notes_a=notes_a,
        notes_b=notes_b,
    )


def compare_take_files(
    path_a: str | Path,
    path_b: str | Path,
) -> PhraseComparison | None:
    """Read both reports, then compare; None when either is unreadable.

    The adapter's one call: it names the tempo drift in the result
    (`tempo_ratio` against `TEMPO_TOLERANCE`) but never decides for the
    caller — the printed table is the product.
    """
    ra, rb = read_report(path_a), read_report(path_b)
    if ra is None or rb is None:
        return None
    # a document with one unfrozen row is as unreadable as a missing file:
    # the CLI names the take instead of comparing a silently thinned side
    try:
        document_a = read_reading_document(ra)
        document_b = read_reading_document(rb)
    except InvalidReading:
        return None
    return _compare_documents(
        ra,
        rb,
        Path(path_a).stem,
        Path(path_b).stem,
        document_a,
        document_b,
    )

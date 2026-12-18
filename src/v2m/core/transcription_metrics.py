"""COn, COnP and COnPOff: the note-level singing-transcription metrics.

The definitions are the MIREX / Molina et al. 2014 ones, not a local score:

- COn    : the onset is within ``onset_tol_s``;
- COnP   : COn plus the pitch within ``pitch_tol_cents``;
- COnPOff: COnP plus the offset within ``max(offset_tol_s,
  offset_ratio * reference duration)``.

Each metric is a maximum one-to-one matching, as in MIREX note tracking:
one reference note pairs with at most one estimated note. Matching each
metric separately matters: a note with the right onset but the wrong pitch
still counts for COn, as the published metric defines it.

The module is measurement-only. It reads plain ``MetricNote`` values and
never imports the pipeline, so production thresholds and decisions cannot
move because a harness was added. It also owns the ``MetricNote``
conversions and the PROVISIONAL E1 2x2 policy (attack evidence x key snap):
the E1 journal that would fix those axes is not in this repository.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from v2m.core.music import PIANO_MAX_MIDI, PIANO_MIN_MIDI
from v2m.core.truth import TruthTake


@dataclass(frozen=True)
class MetricNote:
    """One note in the metric's own frame: pitch, onset, duration.

    ``midi`` is the integer label the project publishes. Keeping the frame
    independent of ``pipeline.Note`` and ``truth.SungNote`` lets the harness
    score a fresh analysis, an exported reading and an ear-verified truth
    through the same measurement.
    """

    midi: int
    start_s: float
    dur_s: float

    @property
    def end_s(self) -> float:
        return self.start_s + self.dur_s


@dataclass(frozen=True)
class MatchScore:
    """One metric's matched count and the precision/recall/F1 it implies."""

    matched: int
    reference_n: int
    estimate_n: int

    @property
    def precision(self) -> float:
        return self.matched / self.estimate_n if self.estimate_n else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.reference_n if self.reference_n else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2.0 * p * r / (p + r) if p + r else 0.0


@dataclass(frozen=True)
class TranscriptionScore:
    """The three published metrics for one reference/estimate pair."""

    c_on: MatchScore
    c_on_p: MatchScore
    c_on_p_off: MatchScore

    def rows(self) -> tuple[tuple[str, MatchScore], ...]:
        return (
            ("COn", self.c_on),
            ("COnP", self.c_on_p),
            ("COnPOff", self.c_on_p_off),
        )


def metric_notes_from_prediction(notes: Iterable[Any]) -> list[MetricNote]:
    """Convert pipeline notes (``start``/``end``/``midi``) to metric notes."""
    converted: list[MetricNote] = []
    for note in notes:
        start = float(note.start)
        end = float(note.end)
        converted.append(MetricNote(midi=int(note.midi), start_s=start, dur_s=end - start))
    return converted


def metric_notes_from_truth(truth: TruthTake) -> list[MetricNote]:
    """Convert the validated truth's ``SungNote`` values to metric notes."""
    return [
        MetricNote(midi=note.midi, start_s=note.start_s, dur_s=note.dur_s) for note in truth.notes
    ]


def metric_notes_from_reading(payload: object) -> list[MetricNote]:
    """Read an exported reading, accepting both the report and take spellings.

    `score_accuracy.py --json` writes ``start``/``duration``; the take's own
    JSON writes ``start_s``/``end_s``/``duration_s``. Both are real outputs,
    so the harness accepts either instead of forcing a rewrite of an archive.
    """
    notes_obj: object
    if isinstance(payload, list):
        notes_obj = payload
    elif isinstance(payload, dict):
        notes_obj = payload.get("notes")
    else:
        raise ValueError("a reading must be a JSON list or an object with 'notes'")
    if not isinstance(notes_obj, list):
        raise ValueError("a reading needs a 'notes' list")

    converted: list[MetricNote] = []
    for index, raw in enumerate(notes_obj):
        if not isinstance(raw, dict):
            raise ValueError(f"reading note {index} is not an object")
        try:
            midi = _reading_midi(raw)
            start = _reading_number(raw, "start_s" if "start_s" in raw else "start")
            end = _reading_end(raw, start)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"reading note {index}: {exc}") from exc
        if end <= start:
            raise ValueError(f"reading note {index}: end must be after start")
        converted.append(MetricNote(midi=midi, start_s=start, dur_s=end - start))
    return converted


def _reading_midi(raw: dict[str, Any]) -> int:
    value = raw.get("midi")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("midi must be an integer")
    if not PIANO_MIN_MIDI <= value <= PIANO_MAX_MIDI:
        raise ValueError(f"midi must be in {PIANO_MIN_MIDI}..{PIANO_MAX_MIDI}, got {value}")
    return value


def _reading_number(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite")
    return number


def _reading_end(raw: dict[str, Any], start: float) -> float:
    if "end_s" in raw:
        return _reading_number(raw, "end_s")
    if "end" in raw:
        return _reading_number(raw, "end")
    for key in ("duration_s", "duration"):
        if key in raw:
            return start + _reading_number(raw, key)
    raise ValueError("missing end_s/end/duration")


@dataclass(frozen=True)
class E1Cell:
    """One cell of the 2x2: attack evidence and key snap, each on or off."""

    key: str
    attacks: bool
    snap: bool


E1_CELLS = (
    E1Cell("geometry", False, False),
    E1Cell("geometry_snap", False, True),
    E1Cell("attacks", True, False),
    E1Cell("attacks_snap", True, True),
)


@dataclass(frozen=True)
class E1CellScore:
    """One take's score in one cell."""

    cell: E1Cell
    score: TranscriptionScore


@dataclass(frozen=True)
class E1Aggregate:
    """A cell's per-take scores, with micro counts and macro F1."""

    cell: E1Cell
    c_on: MatchScore
    c_on_p: MatchScore
    c_on_p_off: MatchScore
    macro_c_on: float
    macro_c_on_p: float
    macro_c_on_p_off: float
    takes: int


def measure_transcription(
    reference: Sequence[MetricNote],
    estimate: Sequence[MetricNote],
    *,
    onset_tol_s: float = 0.05,
    pitch_tol_cents: float = 50.0,
    offset_tol_s: float = 0.05,
    offset_ratio: float = 0.2,
) -> TranscriptionScore:
    """Score one estimate against one reference with the three metrics.

    The thresholds are the published defaults (50 ms, 50 cents, 50 ms or
    20 % of the reference duration). Every metric is matched independently
    and optimally; a greedy nearest-first pairing is refused because it can
    leave a valid pair unmatched.

    Raises ``ValueError`` for a negative or non-finite duration/threshold:
    silently coercing bad reference data would make a corpus look measured
    when it is not.
    """
    _validate(reference, "reference")
    _validate(estimate, "estimate")
    _validate_tolerance(onset_tol_s, "onset_tol_s")
    _validate_tolerance(pitch_tol_cents, "pitch_tol_cents")
    _validate_tolerance(offset_tol_s, "offset_tol_s")
    if offset_ratio < 0 or not math.isfinite(offset_ratio):
        raise ValueError("offset_ratio must be finite and >= 0")

    onset_edges: list[list[int]] = []
    pitch_edges: list[list[int]] = []
    full_edges: list[list[int]] = []
    for ref in reference:
        onset_hits: list[int] = []
        pitch_hits: list[int] = []
        full_hits: list[int] = []
        offset_limit = max(offset_tol_s, offset_ratio * ref.dur_s)
        for j, est in enumerate(estimate):
            onset_ok = _within(abs(ref.start_s - est.start_s), onset_tol_s)
            pitch_ok = _within(100.0 * abs(ref.midi - est.midi), pitch_tol_cents)
            offset_ok = _within(abs(ref.end_s - est.end_s), offset_limit)
            if onset_ok:
                onset_hits.append(j)
                if pitch_ok:
                    pitch_hits.append(j)
                if pitch_ok and offset_ok:
                    full_hits.append(j)
        onset_edges.append(onset_hits)
        pitch_edges.append(pitch_hits)
        full_edges.append(full_hits)

    reference_n = len(reference)
    estimate_n = len(estimate)
    return TranscriptionScore(
        c_on=MatchScore(_maximum_matching(onset_edges, estimate_n), reference_n, estimate_n),
        c_on_p=MatchScore(_maximum_matching(pitch_edges, estimate_n), reference_n, estimate_n),
        c_on_p_off=MatchScore(_maximum_matching(full_edges, estimate_n), reference_n, estimate_n),
    )


class _Reading(Protocol):
    """The two note streams an analysis exposes to the E1 cells."""

    @property
    def notes(self) -> Iterable[Any]: ...

    @property
    def raw_notes(self) -> Iterable[Any] | None: ...


def score_pipeline_notes(
    truth: TruthTake,
    notes: Iterable[Any],
) -> TranscriptionScore:
    """Score pipeline notes against a truth."""
    return measure_transcription(
        metric_notes_from_truth(truth), metric_notes_from_prediction(notes)
    )


def score_e1_take(
    result_by_attacks: Mapping[bool, _Reading], truth: TruthTake
) -> list[E1CellScore]:
    """Score one take in the four provisional E1 cells.

    The attack-evidence axis selects which analysis result is read; the snap
    axis selects pre-snap ``raw_notes`` or post-snap ``notes``. When an
    analysis exposes no ``raw_notes``, both snap states read ``notes``.
    """
    scored: list[E1CellScore] = []
    for cell in E1_CELLS:
        result = result_by_attacks[cell.attacks]
        raw = result.raw_notes
        notes = result.notes if cell.snap else (raw if raw is not None else result.notes)
        scored.append(E1CellScore(cell=cell, score=score_pipeline_notes(truth, notes)))
    return scored


def aggregate_e1(rows: Sequence[E1CellScore]) -> list[E1Aggregate]:
    """Aggregate the four cells micro (pooled counts) and macro (mean F1).

    The published MIREX figure is the mean per-song F1; the pooled counts
    are kept as well because a corpus of short phrases can hide a take that
    scores zero when only the mean is printed.
    """
    out: list[E1Aggregate] = []
    for cell in E1_CELLS:
        scores = [row.score for row in rows if row.cell == cell]
        if not scores:
            continue
        out.append(
            E1Aggregate(
                cell=cell,
                c_on=_pooled(score.c_on for score in scores),
                c_on_p=_pooled(score.c_on_p for score in scores),
                c_on_p_off=_pooled(score.c_on_p_off for score in scores),
                macro_c_on=_mean(score.c_on.f1 for score in scores),
                macro_c_on_p=_mean(score.c_on_p.f1 for score in scores),
                macro_c_on_p_off=_mean(score.c_on_p_off.f1 for score in scores),
                takes=len(scores),
            )
        )
    return out


def _pooled(scores: Iterable[MatchScore]) -> MatchScore:
    rows = list(scores)
    return MatchScore(
        matched=sum(score.matched for score in rows),
        reference_n=sum(score.reference_n for score in rows),
        estimate_n=sum(score.estimate_n for score in rows),
    )


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def _maximum_matching(edges: Sequence[Sequence[int]], right_n: int) -> int:
    """Maximum bipartite cardinality, deterministic and dependency-free.

    The left side is the reference notes, the right side the estimates.
    Augmenting paths are enough: the corpus phrases are short, and a
    hand-written matching keeps this module free of SciPy's versioned
    sparse-graph API.
    """
    owner = [-1] * right_n

    def augment(left: int, seen: list[bool]) -> bool:
        for right in edges[left]:
            if seen[right]:
                continue
            seen[right] = True
            if owner[right] == -1 or augment(owner[right], seen):
                owner[right] = left
                return True
        return False

    matched = 0
    for left in range(len(edges)):
        if augment(left, [False] * right_n):
            matched += 1
    return matched


def _within(distance: float, tolerance: float) -> bool:
    """Inclusive threshold, rounded like mir_eval's distance checks.

    Binary subtraction makes an exact 50 ms boundary read as
    0.05000000000000071; rounding to four decimals keeps the inclusive
    contract the published metric states.
    """
    return round(distance, 4) <= tolerance


def _validate(notes: Sequence[MetricNote], label: str) -> None:
    for index, note in enumerate(notes):
        if not isinstance(note.midi, int):
            raise ValueError(f"{label}[{index}].midi must be an int")
        if not math.isfinite(note.start_s) or note.start_s < 0:
            raise ValueError(f"{label}[{index}].start_s must be finite and >= 0")
        if not math.isfinite(note.dur_s) or note.dur_s <= 0:
            raise ValueError(f"{label}[{index}].dur_s must be finite and > 0")


def _validate_tolerance(value: float, label: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and >= 0")

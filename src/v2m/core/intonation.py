"""The singer's intonation profile: per-note deviation, and what is systematic.

The report prefers `Note.fine_deviation`, the residual measured on the
high-resolution YIN curve (parabolic interpolation, far below pYIN's 10-cent
bins). `Note.deviation` remains the pYIN-grid measurement used by the key
snap and the labels; when a plateau has no fine reading, the report falls
back to it rather than inventing a measurement. The offset separates "she
sits flat" from "she sang that one note flat" wherever it was absorbed.

A summary is only useful if it tells a HABIT from noise, so every tendency
below is announced only when the evidence supports it: enough notes AND a big
enough mean. Otherwise the field is None — the same right to say nothing the
chords have (`chords.detect_chords`), and the same refusal to describe noise.
The DRIFT is a REPORTING measurement of the same kind: a robust slope through
the two halves' medians, announced only when each half holds MIN_NOTES
measured notes and the two medians move by at least MIN_CENTS over at least
MIN_DRIFT_SPAN_S. It never corrects a note or a label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .liveseg import LiveNote

# Fewer notes than this in a group: nothing is systematic, say nothing.
MIN_NOTES = 4
# A mean smaller than this (in cents) is intonation, not a habit.
MIN_CENTS = 12.0
# |cents| at or under this counts as ON the note. The GUI's tuning meter uses
# the same scale (it reads THIS constant), so the report and the live feedback
# can never disagree about what "in tune" means.
IN_TUNE_CENTS = 10.0
# Relative registers divide the take's MIDI extent, never its note count.
BANDS = ("low", "mid", "high")
# A drift needs time to show: with the halves' median starts closer than this,
# a 12-cent swing is a waver, not a drift.
MIN_DRIFT_SPAN_S = 1.0


class _Measured(Protocol):
    """What a summary reads from a note: the pitch sung, and its own reading.

    `start` is NOT required: a hand-built note may carry no time, and the
    drift then stays silent instead of inventing a position for it.
    """

    midi: int
    deviation: float | None


def deviation_cents(note) -> float | None:
    """One note's signed deviation in cents, or None when it has no reading.

    The fine measurement wins when the note carries one; the pYIN-grid
    deviation is the fallback, so an older or hand-built note keeps working.
    A note nobody measured is NOT evidence of being in tune: counting it as
    0.0 would report a perfect take from notes with no measurement — the rule
    the page's port already applies (`cents.js` answers null).
    """
    deviation = getattr(note, "fine_deviation", None)
    if deviation is None or (isinstance(deviation, float) and math.isnan(deviation)):
        deviation = getattr(note, "deviation", None)
    if deviation is None:
        return None
    cents = 100.0 * float(deviation)
    return None if math.isnan(cents) else cents


def reported_tuning_offset_st(result) -> float:
    """The take's offset in semitones as every report surface prints it.

    The high-resolution estimate wins when the observation carries one; the
    pYIN-grid estimate is the fallback. Keeping the choice here means the
    JSON report, the GUI panel and `score_accuracy` cannot drift apart.
    """
    fine = getattr(result, "tuning_offset_fine_st", None)
    if fine is not None:
        return float(fine)
    return float(getattr(result, "tuning_offset_st", 0.0))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _start_s(note) -> float | None:
    """The note's onset in seconds, or None when it cannot be timed.

    The drift is the only summary that needs the clock, so a note built
    without a time still counts in every other number; it only keeps the
    slope silent, because a median time over a subset would describe a
    different half.
    """
    value = getattr(note, "start", None)
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) else None


def _half_median_time(half: list[tuple[_Measured, float, float | None]]) -> float | None:
    """One half's median onset, or None when any note in it has no time."""
    times = []
    for _, _, start in half:
        if start is None:
            return None
        times.append(start)
    return _median(times)


def _drift(
    start_half: list[tuple[_Measured, float, float | None]],
    end_half: list[tuple[_Measured, float, float | None]],
    n: int,
) -> dict | None:
    """The take's robust drift, or None when the halves do not back one.

    The GATE and the reported endpoints are the SAME statistic: each half
    holds MIN_NOTES measured notes, and their medians move by at least
    MIN_CENTS over at least MIN_DRIFT_SPAN_S. A gate read on the halves'
    means could announce a 10-cent median change or hide a 35-cent one.
    The medians also keep one stray note from dragging the rate, which is
    why this is not a slope through every pair (Theil-Sen) on a short take.
    It reports; it never corrects a note, and no label reads it.
    """
    if len(start_half) < MIN_NOTES or len(end_half) < MIN_NOTES:
        return None
    t0 = _half_median_time(start_half)
    t1 = _half_median_time(end_half)
    if t0 is None or t1 is None:
        return None
    span = t1 - t0
    if span < MIN_DRIFT_SPAN_S:
        return None
    first = _median([cents for _, cents, _ in start_half])
    last = _median([cents for _, cents, _ in end_half])
    if abs(last - first) < MIN_CENTS:
        return None
    return {
        "n": n,
        "start_cents": round(first, 1),
        "end_cents": round(last, 1),
        "span_s": round(span, 2),
        "slope_cents_per_s": round((last - first) / span, 2),
    }


def _tendency(values: list[float]) -> dict | None:
    """A group's systematic lean, or None when it is not one.

    Returned shape: `{"n": k, "mean_cents": -21.4}`. Both conditions are
    required — a group of two notes leans however those two notes leaned.
    """
    if len(values) < MIN_NOTES:
        return None
    mean = _mean(values)
    if abs(mean) < MIN_CENTS:
        return None
    return {"n": len(values), "mean_cents": round(mean, 1)}


def summarize(notes) -> dict:
    """The take's intonation: one line per habit, nothing invented.

    `by_register` uses equal-width MIDI bands over the take's extent;
    `by_position` uses note-count halves (first half / second half).
    `drift` turns those halves into a robust rate when each half holds
    MIN_NOTES measured notes and their medians move by MIN_CENTS over
    MIN_DRIFT_SPAN_S: a singer drifting flat may show up there, not in the
    take-wide mean.
    A note without a measurement is not counted at all: no reading is not
    evidence of being in tune, so it cannot fill a share or a band.
    """
    measured: list[tuple[_Measured, float, float | None]] = []
    for note in notes:
        cents = deviation_cents(note)
        if cents is not None:
            measured.append((note, cents, _start_s(note)))
    devs = [cents for _, cents, _ in measured]
    n = len(devs)
    empty = {
        "n_notes": n,
        "mean_cents": None,
        "median_cents": None,
        "abs_mean_cents": None,
        "in_tune_share": None,
        "sharp_share": None,
        "flat_share": None,
        "tendency": None,
        "by_register": None,
        "by_position": None,
        "drift": None,
    }
    if not devs:
        return empty
    mean = _mean(devs)
    on_note = sum(1 for d in devs if abs(d) <= IN_TUNE_CENTS)
    sharp = sum(1 for d in devs if d > IN_TUNE_CENTS)
    flat = n - on_note - sharp
    # the take-wide lean needs the same evidence as a group's: with two or
    # three notes there is no habit to name, only those notes
    tendency: str | None = None
    if n >= MIN_NOTES:
        tendency = "even"
        if abs(mean) >= MIN_CENTS:
            tendency = "sharp" if mean > 0 else "flat"

    # Identical pitches belong together regardless of repetitions or order.
    lowest = min(note.midi for note, _, _ in measured)
    highest = max(note.midi for note, _, _ in measured)
    values: list[list[float]] = [[], [], []]
    if highest > lowest:
        for note, deviation, _ in measured:
            index = min(2, int(3 * (note.midi - lowest) / (highest - lowest)))
            values[index].append(deviation)
    bands = {name: _tendency(group) for name, group in zip(BANDS, values, strict=True)}

    # position: the first half of the take against the second (a drift)
    half = n // 2
    by_position = {
        "start": _tendency(devs[:half]),
        "end": _tendency(devs[half:]),
    }
    drift = _drift(measured[:half], measured[half:], n)

    return {
        "n_notes": n,
        "mean_cents": round(mean, 1),
        "median_cents": round(_median(devs), 1),
        "abs_mean_cents": round(_mean([abs(d) for d in devs]), 1),
        "in_tune_share": round(on_note / n, 2),
        "sharp_share": round(sharp / n, 2),
        "flat_share": round(flat / n, 2),
        "tendency": tendency,
        "by_register": bands,
        "by_position": by_position,
        "drift": drift,
    }


@dataclass(frozen=True)
class _LiveNoteView:
    """The three note facts read by `intonation.summarize`."""

    midi: int
    deviation: float
    start: float


@dataclass
class LiveIntonation:
    """Own the closed-note snapshots for one live take."""

    _notes: list[_LiveNoteView] = field(default_factory=list)

    def add(self, note: LiveNote) -> None:
        """Snapshot a closed note as the report's summary input."""
        self._notes.append(
            _LiveNoteView(midi=note.midi, deviation=float(note.dev), start=float(note.start))
        )

    def reset(self) -> None:
        """Forget evidence when the page starts a new take."""
        self._notes.clear()

    def summary(self) -> dict:
        """Summarize the take-so-far using the report's policy."""
        return summarize(self._notes)

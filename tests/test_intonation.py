"""The intonation summary (workstream 5).

`Note.deviation` is the RESIDUAL deviation (signed semitones) left after
absorbing the take's global offset. This module has a single design
rule: a tendency is only announced if the evidence carries it. An
alternation of opposite deviations is not a singer "accidentally in
tune" — it is noise, and the right answer is to claim nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from v2m.core.intonation import (
    IN_TUNE_CENTS,
    MIN_CENTS,
    MIN_NOTES,
    LiveIntonation,
    deviation_cents,
    summarize,
)
from v2m.core.liveseg import LiveNote
from v2m.core.notes import Note
from v2m.core.pipeline import analyze_signal
from v2m.core.report import report_dict

SR = 22_050


def _harmonic_note(hz: float, dur_s: float = 0.55) -> np.ndarray:
    """A voice-like harmonic plate: a stable fundamental plus 11 partials."""
    t = np.arange(int(dur_s * SR)) / SR
    env = np.minimum(1.0, np.minimum(t / 0.02, (dur_s - t) / 0.04))
    return (
        sum(np.sin(2 * np.pi * k * hz * t) / k**1.4 for k in range(1, 12)) / 6 * env * 0.35
    ).astype(np.float32)


def _notes(deviations_st: list[float], start_midi: int = 60) -> list[Note]:
    """One note per deviation: `start` ascends so the time order is explicit."""
    return [
        Note(start=i * 0.5, end=i * 0.5 + 0.4, midi=start_midi + i, confidence=0.9, deviation=d)
        for i, d in enumerate(deviations_st)
    ]


def test_a_systematically_flat_take_is_named():
    """Five notes 25 cents flat: the tendency is "flat", and nothing else.

    The (register, position) groups lack the notes to conclude: the
    honest answer there is None, not a mean over two notes.
    """
    report = summarize(_notes([-0.25] * 5))
    assert report["n_notes"] == 5
    assert report["tendency"] == "flat"
    assert report["mean_cents"] == -25.0
    assert report["abs_mean_cents"] == 25.0
    assert report["flat_share"] == 1.0
    assert report["in_tune_share"] == 0.0
    assert report["sharp_share"] == 0.0
    assert all(v is None for v in report["by_register"].values())
    assert report["by_position"]["start"] is None


def test_alternating_deviations_claim_nothing():
    """A back-and-forth of ±30 cents: zero mean, hence NO tendency."""
    report = summarize(_notes([-0.30, 0.30] * 4))
    assert report["tendency"] == "even"
    assert report["mean_cents"] == 0.0
    assert report["sharp_share"] == 0.5
    assert report["flat_share"] == 0.5
    assert report["in_tune_share"] == 0.0
    # ...and no group lean survives either: a group of four alternating
    # notes has enough NOTES but its mean is still zero, so it is silent too
    assert report["by_position"]["start"] is None
    assert report["by_position"]["end"] is None
    assert report["by_register"]["low"] is None


def test_too_few_notes_and_no_notes_are_both_silent():
    """Three notes do not make a habit; zero notes say nothing at all."""
    few = summarize(_notes([-0.30, -0.30, -0.30]))
    assert few["tendency"] is None
    assert few["mean_cents"] == -30.0  # the number is still published...
    assert few["by_register"]["low"] is None  # ...but no habit is claimed
    assert MIN_NOTES > 3

    empty = summarize([])
    assert empty["n_notes"] == 0
    assert empty["mean_cents"] is None
    assert empty["tendency"] is None
    assert empty["by_register"] is None


def test_register_and_position_tendencies_are_read_separately():
    """A low register flat and a high one sharp, then a mid-take drift.

    The register is read by PITCH THIRDS (4/4/4 here), the position by
    time halves: the two habits coexist without merging.
    """
    by_register = summarize(_notes([-0.30] * 4 + [0.0] * 4 + [0.30] * 4))
    assert by_register["by_register"]["low"]["mean_cents"] == -30.0
    assert by_register["by_register"]["high"]["mean_cents"] == 30.0
    # the middle third averages out: no habit named there
    assert by_register["by_register"]["mid"] is None
    # the take-wide mean is zero, so nothing is claimed about the whole take
    assert by_register["tendency"] == "even"

    drifting = summarize(_notes([-0.30] * 6 + [0.30] * 6))
    assert drifting["by_position"]["start"]["mean_cents"] == -30.0
    assert drifting["by_position"]["end"]["mean_cents"] == 30.0


def test_a_monotone_drift_gets_a_robust_rate_and_its_two_end_medians():
    """-30 -> +30 cents over 13 notes: the slope reads 10 cents per second.

    The gate is the halves' own leans (both announced, opposite signs); the
    rate is a slope through their MEDIANS, so it is a reading of the measured
    cents, never a correction and never a new label.
    """
    notes = _notes([(index - 6) * 0.05 for index in range(13)])
    report = summarize(notes)
    assert report["by_position"]["start"] is not None
    assert report["by_position"]["end"] is not None
    assert report["drift"] == {
        "n": 13,
        "start_cents": -17.5,
        "end_cents": 15.0,
        "span_s": 3.25,
        "slope_cents_per_s": 10.0,
    }
    # a reading of the existing notes: every label and its own measurement stay
    assert [note.midi for note in notes] == list(range(60, 73))
    assert all(note.deviation is not None for note in notes)


def test_one_stray_note_does_not_move_the_drift():
    """The median halves ignore a last note a third of a semitone high.

    The stray note moves the take-wide mean; it must not own the rate, which
    is why the slope reads the halves' medians instead of every pair.
    """
    clean = summarize(_notes([(index - 6) * 0.05 for index in range(13)]))
    stray = summarize(_notes([(index - 6) * 0.05 for index in range(13)] + [0.95]))
    assert clean["drift"]["slope_cents_per_s"] == 10.0
    assert stray["drift"]["slope_cents_per_s"] == 10.0
    assert stray["mean_cents"] > clean["mean_cents"]


def test_drift_stays_silent_without_both_backed_halves_or_times():
    """Alternation, a flat take, too few notes, no time or no span: no drift."""
    assert summarize(_notes([-0.25] * 5))["drift"] is None
    assert summarize(_notes([-0.30, 0.30] * 4))["drift"] is None
    assert summarize(_notes([-0.30] * 3))["drift"] is None
    assert summarize([])["drift"] is None

    # the two halves lean opposite, but one measured note has no usable time
    timed = _notes([-0.30] * 4 + [0.30] * 4)
    timed[-1].start = float("nan")
    assert summarize(timed)["drift"] is None

    # the two halves lean opposite, but their median starts are 0.2 s apart:
    # a waver, not a drift
    tight = _notes([-0.30] * 4 + [0.30] * 4)
    for index, note in enumerate(tight):
        note.start = index * 0.05
    assert summarize(tight)["drift"] is None


def test_a_ten_cent_median_change_is_not_a_drift():
    """The mean gate would announce this 10-cent change; the median gate does not.

    The two halves' MEANS are -17.5 and +40 cents (both announced, opposite
    signs), but the halves' MEDIANS are +10 and +20: the gate and the output
    must be the same statistic.
    """
    report = summarize(_notes([-1.00, 0.10, 0.10, 0.10, 1.00, 0.20, 0.20, 0.20]))
    assert report["by_position"]["start"] is not None
    assert report["by_position"]["end"] is not None
    assert report["drift"] is None


def test_a_real_drift_is_read_even_when_the_end_mean_is_under_the_bar():
    """-30 -> +5 cents: the end mean is quiet, the half medians move 20 cents."""
    notes = _notes([(index - 6) * 0.05 for index in range(8)])
    report = summarize(notes)
    assert report["by_position"]["start"] is not None
    assert report["by_position"]["end"] is None
    assert report["drift"] == {
        "n": 8,
        "start_cents": -22.5,
        "end_cents": -2.5,
        "span_s": 2.0,
        "slope_cents_per_s": 10.0,
    }


def test_the_drift_bars_are_inclusive():
    """Exactly 12 cents of median change, and exactly 1.0 s of span, count."""
    change = summarize(_notes([-0.06] * 4 + [0.06] * 4))
    assert change["drift"]["start_cents"] == -6.0
    assert change["drift"]["end_cents"] == 6.0
    assert change["drift"]["slope_cents_per_s"] == 6.0

    span = _notes([-0.30] * 4 + [0.30] * 4)
    for index, note in enumerate(span):
        note.start = 0.0 if index < 4 else 1.0
    drift = summarize(span)["drift"]
    assert drift["span_s"] == 1.0
    assert drift["slope_cents_per_s"] == 60.0


def test_one_pitch_never_invents_several_registers():
    notes = _notes([-0.2] * 4 + [0.2] * 8)
    for note in notes:
        note.midi = 60
    assert all(value is None for value in summarize(notes)["by_register"].values())


def test_register_bands_depend_on_pitch_not_repetition_count_or_order():
    notes = _notes([-0.2] * 12 + [0.2] * 4)
    for index, note in enumerate(notes):
        note.midi = 60 if index < 12 else 72
    bands = summarize(notes)["by_register"]
    assert bands["low"] == {"n": 12, "mean_cents": -20.0}
    assert bands["mid"] is None
    assert bands["high"] == {"n": 4, "mean_cents": 20.0}
    assert summarize(list(reversed(notes)))["by_register"] == bands


def test_the_in_tune_band_is_the_one_the_gui_meter_uses():
    """One scale for the report and the live visual feedback."""
    from v2m.gui.widgets import CENTER_CENTS

    assert CENTER_CENTS == IN_TUNE_CENTS
    report = summarize(_notes([0.05] * 5))  # 5 cents: on the note
    assert report["in_tune_share"] == 1.0
    assert report["tendency"] == "even"
    assert abs(report["mean_cents"]) < MIN_CENTS


def test_a_note_without_a_measurement_is_not_counted_as_in_tune():
    """No reading is not evidence of being on pitch, and not a note either.

    The page's port skips such a note (`centsOf` answers null); counting it as
    0.0 here would report an in-tune share from notes nobody measured.
    """
    from types import SimpleNamespace

    measured = _notes([-0.30] * 4)
    unread = [SimpleNamespace(midi=72), SimpleNamespace(midi=64, deviation=None)]
    report = summarize([*measured, *unread])
    assert report["n_notes"] == 4
    assert report["mean_cents"] == -30.0
    assert report["in_tune_share"] == 0.0
    assert summarize([SimpleNamespace(midi=60)])["n_notes"] == 0
    assert summarize([])["n_notes"] == 0


def test_the_summary_prefers_the_fine_measurement_when_one_covers_the_note():
    """The report reads fine_deviation; the note's label measurement survives."""
    notes = _notes([-0.30] * 4)
    for note in notes:
        note.fine_deviation = -0.12
    report = summarize(notes)
    assert report["mean_cents"] == -12.0
    assert report["tendency"] == "flat"
    assert all(note.deviation == -0.30 for note in notes)


def test_a_missing_fine_reading_falls_back_per_note_to_the_pyin_grid():
    """The fine layer is per plateau: one unread note does not lose its pYIN value."""
    notes = _notes([-0.30] * 4)
    notes[0].fine_deviation = -0.05
    assert deviation_cents(notes[0]) == -5.0
    assert deviation_cents(notes[1]) == -30.0
    report = summarize(notes)
    assert report["n_notes"] == 4
    assert report["mean_cents"] == -23.8  # (-5 + 3 * -30) / 4


@pytest.mark.parametrize("cents", [0.0, 7.0])
def test_a_440_plateau_is_reported_off_the_pyin_grid(cents):
    """YIN's parabolic read resolves a single Hz, not pYIN's 10-cent bins.

    The take-wide offset is reported at the fine resolution. The residual
    stays zero because a single-note take IS its own reference, which is the
    existing offset semantics; the mixed test below exercises a note inside
    a wider take, where the fine residual is the audible 7 cents.
    """
    result = analyze_signal(_harmonic_note(440.0 * 2.0 ** (cents / 1200.0)), SR)
    assert [note.midi for note in result.notes] == [69]
    assert result.tuning_offset_fine_st is not None
    assert abs(100.0 * result.tuning_offset_fine_st - cents) < 1.0
    assert abs(100.0 * (result.tuning_offset_fine_st - result.tuning_offset_st)) > 1.0

    report = report_dict(result)
    assert abs(report["tuning_offset_cents"] - cents) < 1.0
    assert abs(report["notes"][0]["deviation_cents"]) < 0.5


def test_a_seven_cent_note_inside_a_440_take_keeps_its_fine_mistune():
    """The third plateau is +7 c; the pYIN report would print its 10 c bin.

    Labels and the coarse `Note.deviation` are untouched: the fine reading
    is a reporting layer, not a new segmentation. Only the report's per-note
    cents and its offset move, and they move off the 10-cent grid.
    """
    gap = np.zeros(int(0.18 * SR), dtype=np.float32)
    signal_7c = _harmonic_note(440.0 * 2.0 ** (7.0 / 1200.0))
    y = np.concatenate([_harmonic_note(440.0), gap, _harmonic_note(440.0), gap, signal_7c])
    result = analyze_signal(y, SR)

    assert [note.midi for note in result.notes] == [69, 69, 69]
    coarse_cents = 100.0 * result.notes[2].deviation
    assert abs(coarse_cents - 10.0) < 1.0

    report = report_dict(result)
    fine_cents = report["notes"][2]["deviation_cents"]
    assert abs(fine_cents - 7.0) < 1.0
    assert abs(fine_cents - coarse_cents) > 1.0  # the grid's step is gone
    assert abs(report["notes"][0]["deviation_cents"]) < 0.5
    assert report["intonation"]["median_cents"] == 0.0


# --- the live accumulator: closed notes on the report's own scale ----------


def _note(midi: int, dev_st: float, start: float = 0.0) -> LiveNote:
    return LiveNote(start=start, end=start + 0.3, midi=midi, dev=dev_st)


def test_the_share_counts_closed_notes_only():
    """The summary counts in-tune CLOSED notes on the report's scale.

    |dev| at the IN_TUNE_CENTS boundary counts as in tune (the same
    inclusive band the GUI meter paints green).
    """
    feed = LiveIntonation()
    assert feed.summary()["n_notes"] == 0  # no closed notes yet
    feed.add(_note(60, 0.0))
    feed.add(_note(62, IN_TUNE_CENTS / 100.0))
    feed.add(_note(64, 0.30))
    summary = feed.summary()
    assert summary["n_notes"] == 3
    assert summary["in_tune_share"] == round(2.0 / 3.0, 2)
    assert summary["tendency"] is None  # 3 notes: no habit to name yet


def test_a_cumulative_flat_lean_is_named_once_backed():
    """Four notes 25 cents flat: the tendency arrives and stays flat.

    Before MIN_NOTES the summary carries no tendency — the same right to
    say nothing the report has.
    """
    feed = LiveIntonation()
    for i in range(3):
        feed.add(_note(60, -0.25, start=i * 0.4))
        assert feed.summary()["tendency"] is None
    feed.add(_note(60, -0.25, start=1.2))
    summary = feed.summary()
    assert summary["tendency"] == "flat"
    assert summary["mean_cents"] == -25.0
    # a later well-sung note pulls the mean back: still flat, weaker
    feed.add(_note(64, 0.0, start=1.6))
    summary = feed.summary()
    assert summary["tendency"] == "flat"
    assert abs(summary["mean_cents"]) < 25.0


def test_alternating_deviations_read_even_not_sharp():
    """A back-and-forth of ±30 cents: zero mean, announced "even"."""
    feed = LiveIntonation()
    for i, d in enumerate((-0.30, 0.30) * 3):
        feed.add(_note(60 + i, d, start=i * 0.4))
    summary = feed.summary()
    assert summary["tendency"] == "even"
    assert summary["in_tune_share"] == 0


def test_reset_starts_a_fresh_take():
    """A new take must not inherit the previous one's history."""
    feed = LiveIntonation()
    feed.add(_note(60, 0.30))
    feed.reset()
    assert feed.summary()["n_notes"] == 0


def test_the_summary_is_the_report_its_own_shape():
    """summary() IS intonation.summarize's output (one evidence table)."""
    feed = LiveIntonation()
    for i, d in enumerate((-0.25,) * 5):
        feed.add(_note(60, d, start=i * 0.4))
    report = feed.summary()
    expected = summarize([Note(0.0, 0.3, 60, 0.9, deviation=-0.25) for _ in range(5)])
    assert report["tendency"] == expected["tendency"] == "flat"
    assert report["mean_cents"] == expected["mean_cents"] == -25.0

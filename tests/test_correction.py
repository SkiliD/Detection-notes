"""The correction plan, on synthetic notes only: no audio, labels or MIDI.

Every test pins one of the planner's three facts: an explicit target moves a
note to THAT target, the drift is a per-measure shared statistic that only
`keep` notes apply, and a `freeze` note never moves. The notes are built by
hand so every expected cent value is exact. The statuses are the render plan's
five: applied, kept, frozen, unmatched, refused.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from v2m.core.correction import NoteTarget, plan_correction
from v2m.core.grid import BeatGrid
from v2m.core.notes import Note


def _grid() -> BeatGrid:
    """120 BPM in 4/4: one measure is exactly 2 s."""
    return BeatGrid(120.0)


def _note(
    deviation_st: float,
    start: float,
    *,
    midi: int = 60,
    fine: float | None = None,
) -> Note:
    return Note(
        start=start,
        end=start + 0.4,
        midi=midi,
        confidence=0.9,
        deviation=deviation_st,
        fine_deviation=fine,
    )


def test_an_explicit_target_moves_the_note_to_that_target():
    """20 cents flat, target +10: the shift is +30, not +20 and not a snap."""
    note = _note(-0.20, 0.1)
    plan = plan_correction([note], {0: NoteTarget(0, 10.0)})
    [shift] = plan.shifts
    assert shift.status == "applied"
    assert shift.action == "correct"
    assert shift.target_cents == 10.0
    assert shift.measured_cents == pytest.approx(-20.0)
    assert shift.shift_cents == pytest.approx(30.0)
    assert shift.measured_cents + shift.shift_cents == pytest.approx(10.0)
    assert shift.drift_cents == pytest.approx(-30.0)
    assert shift.local_cents == pytest.approx(0.0)
    assert shift.shift_cents == pytest.approx(-(shift.drift_cents + shift.local_cents))
    # the plan only reads the note: no label, no measurement is rewritten
    assert (note.midi, note.deviation, note.fine_deviation) == (60, -0.20, None)


def test_a_note_already_on_its_target_gets_a_zero_shift():
    """The render contract's first invariant: 0/0 stays 0/0."""
    note = _note(0.0, 0.1)
    plan = plan_correction([note], {0: NoteTarget(0, 0.0)})
    [shift] = plan.shifts
    assert shift.status == "applied"
    assert shift.drift_cents == 0.0
    assert shift.local_cents == 0.0
    assert shift.shift_cents == 0.0


def test_the_fine_reading_is_the_measurement_the_plan_uses():
    """The report's high-resolution value wins over the pYIN-grid value."""
    note = _note(-0.30, 0.1, fine=-0.05)
    plan = plan_correction([note], {0: NoteTarget(0, 0.0)})
    [shift] = plan.shifts
    assert shift.measured_cents == pytest.approx(-5.0)
    assert shift.shift_cents == pytest.approx(5.0)
    assert note.deviation == -0.30  # the coarse value survives


def test_no_target_means_no_shift_and_no_invented_drift():
    note = _note(-0.20, 0.1)
    plan = plan_correction([note], {})
    [shift] = plan.shifts
    assert shift.action is None
    assert shift.status == "unmatched"
    assert shift.shift_cents == 0.0
    assert shift.drift_cents == 0.0
    assert shift.target_cents is None
    assert any("no measured target note" in warning for warning in plan.warnings)


def test_a_keep_note_applies_the_shared_drift_but_not_its_local_residual():
    """The keep note keeps its +40 local; only the -40 drift is removed."""
    notes = [_note(-0.40, 0.1), _note(0.30, 0.6, midi=62)]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, 30.0, "keep")}
    plan = plan_correction(notes, targets, grid=_grid())
    correct, kept = plan.shifts
    assert correct.drift_cents == pytest.approx(-40.0)
    assert correct.shift_cents == pytest.approx(40.0)
    assert kept.status == "kept"
    assert kept.action == "keep"
    assert kept.measured_cents == pytest.approx(30.0)
    assert kept.target_cents == 30.0
    assert kept.drift_cents == pytest.approx(-40.0)
    assert kept.local_cents == pytest.approx(40.0)  # named, never applied
    assert kept.shift_cents == pytest.approx(40.0)  # only -drift


def test_a_drift_override_holds_the_drift_when_the_target_changes():
    """The study's C changes the target alone: B's -50 drift still applies.

    Estimating the drift again under semitone targets would read -20, so the
    keep note would move by only 20 cents and the B/C pair would change two
    factors at once. The override is what keeps the comparison to one.
    """
    notes = [_note(-0.20, 0.1), _note(0.00, 0.6, midi=62)]
    targets = {0: NoteTarget(0, 30.0), 1: NoteTarget(1, None, "keep")}
    b = plan_correction(notes, targets, grid=_grid())
    drift = {shift.group: shift.drift_cents for shift in b.shifts}
    semitone = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, None, "keep")}
    c = plan_correction(notes, semitone, grid=_grid(), drift_by_group=drift)
    assert b.shifts[1].shift_cents == pytest.approx(50.0)
    assert c.shifts[1].drift_cents == pytest.approx(-50.0)
    assert c.shifts[1].shift_cents == pytest.approx(50.0)
    assert c.shifts[0].shift_cents == pytest.approx(20.0)


def test_a_drift_override_is_validated_and_not_taken_without_drift():
    notes = [_note(-0.20, 0.1)]
    with pytest.raises(ValueError, match="does not take a drift estimate"):
        plan_correction(
            notes, {0: NoteTarget(0, 0.0)}, drift="none", drift_by_group={0: 1.0}
        )
    with pytest.raises(ValueError, match="zero-or-positive integer"):
        plan_correction(notes, {0: NoteTarget(0, 0.0)}, drift_by_group={-1: 1.0})
    with pytest.raises(ValueError, match="must be finite"):
        plan_correction(
            notes, {0: NoteTarget(0, 0.0)}, drift_by_group={0: float("nan")}
        )


def test_a_keep_note_without_a_target_still_follows_the_drift():
    notes = [_note(-0.40, 0.1), _note(0.30, 0.6, midi=62)]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, None, "keep")}
    plan = plan_correction(notes, targets, grid=_grid())
    kept = plan.shifts[1]
    assert kept.target_cents is None
    assert kept.local_cents is None
    assert kept.drift_cents == pytest.approx(-40.0)
    assert kept.shift_cents == pytest.approx(40.0)


def test_a_freeze_note_never_moves_even_with_a_numeric_target():
    notes = [_note(-0.40, 0.1), _note(0.30, 0.6, midi=62)]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, 0.0, "freeze")}
    plan = plan_correction(notes, targets, grid=_grid())
    frozen = plan.shifts[1]
    assert frozen.status == "frozen"
    assert frozen.action == "freeze"
    assert frozen.target_cents == 0.0
    assert frozen.shift_cents == 0.0
    assert frozen.drift_cents == pytest.approx(-40.0)  # reported, not applied
    assert frozen.local_cents is None


def test_the_measure_drift_is_a_median_not_a_mean():
    """-50, -10, +80: the median is -10; the mean would be +6.7."""
    notes = [
        _note(-0.50, 0.1),
        _note(-0.10, 0.5, midi=62),
        _note(0.80, 0.9, midi=64),
        _note(0.00, 1.3, midi=66),
    ]
    targets = {
        0: NoteTarget(0, 0.0),
        1: NoteTarget(1, 0.0),
        2: NoteTarget(2, 0.0),
        3: NoteTarget(3, None, "keep"),
    }
    plan = plan_correction(notes, targets, grid=_grid())
    kept = plan.shifts[3]
    assert kept.drift_cents == pytest.approx(-10.0)
    assert kept.shift_cents == pytest.approx(10.0)


def test_the_drift_is_median_per_measure_then_smoothed():
    """Raw medians -40/-10/+20/+50 become -25/-10/+20/+35 with a 3-window.

    The window is centred; at the first and last measure it shrinks to the
    two groups that exist, which is why the edge values are not the three-way
    medians. A middle measure sees all three neighbours.
    """
    deviations = [-0.50, -0.30, -0.20, 0.00, 0.10, 0.30, 0.40, 0.60]
    starts = [0.1, 0.6, 2.1, 2.6, 4.1, 4.6, 6.1, 6.6]
    notes = [
        _note(deviation, start, midi=60 + index)
        for index, (deviation, start) in enumerate(zip(deviations, starts, strict=True))
    ]
    notes.append(_note(0.30, 0.9, midi=70))  # keep, measure 1
    notes.append(_note(0.30, 6.9, midi=71))  # keep, measure 4
    targets = {index: NoteTarget(index, 0.0) for index in range(8)}
    targets[8] = NoteTarget(8, None, "keep")
    targets[9] = NoteTarget(9, None, "keep")

    plan = plan_correction(notes, targets, grid=_grid())
    first_keep, last_keep = plan.shifts[8], plan.shifts[9]
    assert first_keep.drift_cents == pytest.approx(-25.0)
    assert first_keep.shift_cents == pytest.approx(25.0)
    assert last_keep.drift_cents == pytest.approx(35.0)
    assert last_keep.shift_cents == pytest.approx(-35.0)
    # a correct note still lands on its target; the split only names the parts
    applied = plan.shifts[0]
    assert applied.drift_cents == pytest.approx(-25.0)
    assert applied.local_cents == pytest.approx(-25.0)
    assert applied.shift_cents == pytest.approx(50.0)
    assert applied.shift_cents == pytest.approx(
        -(applied.drift_cents + applied.local_cents)
    )


def test_an_empty_measure_is_filled_between_its_neighbours():
    """M1 -40, M2 no correct note, M3 +40: M2 reads 0; M4 carries +40."""
    notes = [
        _note(-0.40, 0.1),
        _note(0.00, 2.1, midi=62),
        _note(0.40, 4.1, midi=64),
        _note(0.00, 6.1, midi=66),
    ]
    targets = {
        0: NoteTarget(0, 0.0),
        1: NoteTarget(1, None, "keep"),
        2: NoteTarget(2, 0.0),
        3: NoteTarget(3, None, "keep"),
    }
    plan = plan_correction(notes, targets, grid=_grid())
    assert plan.shifts[1].drift_cents == pytest.approx(0.0)
    assert plan.shifts[1].shift_cents == pytest.approx(0.0)
    assert plan.shifts[3].drift_cents == pytest.approx(40.0)
    assert plan.shifts[3].shift_cents == pytest.approx(-40.0)


def test_without_a_grid_the_drift_uses_two_second_windows():
    notes = [
        _note(-0.30, 0.1),
        _note(-0.10, 2.1, midi=62),
        _note(0.10, 4.1, midi=64),
        _note(0.30, 6.1, midi=66),
        _note(0.00, 0.9, midi=68),  # keep, window 0
    ]
    targets = {index: NoteTarget(index, 0.0) for index in range(4)}
    targets[4] = NoteTarget(4, None, "keep")
    plan = plan_correction(notes, targets)
    assert plan.drift_group == "window"
    assert plan.shifts[4].group == 0
    assert plan.shifts[4].drift_cents == pytest.approx(-20.0)
    assert plan.shifts[4].shift_cents == pytest.approx(20.0)


def test_a_correct_note_without_a_reading_is_refused():
    note = SimpleNamespace(
        start=0.1, end=0.5, midi=60, deviation=None, fine_deviation=None
    )
    plan = plan_correction([note], {0: NoteTarget(0, 0.0)})
    [shift] = plan.shifts
    assert shift.status == "refused"
    assert shift.shift_cents == 0.0
    assert shift.measured_cents is None
    assert shift.local_cents is None
    assert any("no pitch measurement" in warning for warning in plan.warnings)
    assert any("drift is 0" in warning for warning in plan.warnings)


def test_a_target_past_fifty_cents_is_applied_and_flagged():
    plan = plan_correction([_note(0.0, 0.1)], {0: NoteTarget(0, 60.0)})
    assert plan.shifts[0].status == "applied"
    assert plan.shifts[0].shift_cents == pytest.approx(60.0)
    assert any("beyond ±50" in warning for warning in plan.warnings)


def test_a_shift_is_warned_past_fifty_and_refused_past_one_hundred():
    """80 applied, 100 applied, 150 refused; 99.9 + 1 c flat gives 100.9 refused."""
    flat80 = plan_correction([_note(-0.80, 0.1)], {0: NoteTarget(0, 0.0)})
    assert flat80.shifts[0].status == "applied"
    assert flat80.shifts[0].shift_cents == pytest.approx(80.0)
    assert any("beyond ±50" in warning for warning in flat80.warnings)

    edge100 = plan_correction([_note(-1.00, 0.1)], {0: NoteTarget(0, 0.0)})
    assert edge100.shifts[0].status == "applied"  # 100 is not beyond ±100
    assert edge100.shifts[0].shift_cents == pytest.approx(100.0)

    flat150 = plan_correction([_note(-1.50, 0.1)], {0: NoteTarget(0, 0.0)})
    assert flat150.shifts[0].status == "refused"
    assert flat150.shifts[0].shift_cents == 0.0
    assert flat150.shifts[0].local_cents is None
    assert any("beyond ±100" in warning for warning in flat150.warnings)

    # a target inside ±99.9 can still ask for a shift beyond 100
    over = plan_correction([_note(-0.01, 0.1)], {0: NoteTarget(0, 99.9)})
    assert over.shifts[0].status == "refused"
    assert over.shifts[0].shift_cents == 0.0
    assert any("beyond ±100" in warning for warning in over.warnings)


def test_a_keep_shift_is_bounded_like_a_correct_shift():
    notes = [_note(-0.80, 0.1), _note(0.00, 0.5, midi=62)]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, None, "keep")}
    warned = plan_correction(notes, targets, grid=_grid())
    assert warned.shifts[1].status == "kept"
    assert warned.shifts[1].shift_cents == pytest.approx(80.0)
    assert any(
        "keep shift" in warning and "beyond ±50" in warning
        for warning in warned.warnings
    )

    large = [_note(-1.50, 0.1), _note(0.00, 0.5, midi=62)]
    plan = plan_correction(large, targets, grid=_grid())
    assert plan.shifts[0].status == "refused"
    assert plan.shifts[1].status == "refused"
    assert plan.shifts[1].drift_cents == pytest.approx(-150.0)
    assert plan.shifts[1].shift_cents == 0.0
    assert any("keep shift" in warning for warning in plan.warnings)


def test_the_target_limits_are_inclusive():
    assert NoteTarget(0, 99.9).target_cents == pytest.approx(99.9)
    plan = plan_correction([_note(0.0, 0.1)], {0: NoteTarget(0, 50.0)})
    assert plan.shifts[0].shift_cents == pytest.approx(50.0)
    assert not any("beyond" in warning for warning in plan.warnings)

    high = plan_correction([_note(0.0, 0.1)], {0: NoteTarget(0, 99.9)})
    assert high.shifts[0].status == "applied"
    assert high.shifts[0].shift_cents == pytest.approx(99.9)
    assert any("beyond ±50" in warning for warning in high.warnings)


def test_a_target_that_is_not_a_correction_is_refused():
    with pytest.raises(ValueError):
        NoteTarget(0, None)  # correct without a target
    with pytest.raises(ValueError):
        NoteTarget(0, 99.91)
    with pytest.raises(ValueError):
        NoteTarget(0, float("nan"))
    with pytest.raises(ValueError):
        NoteTarget(0, float("inf"))
    with pytest.raises(ValueError):
        NoteTarget(-1, 0.0)
    with pytest.raises(ValueError):
        NoteTarget(1.5, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NoteTarget(0, "10")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NoteTarget(0, 0.0, "snap")  # type: ignore[arg-type]


def test_a_target_must_name_an_existing_note_and_its_own_index():
    notes = [_note(0.0, 0.1)]
    with pytest.raises(ValueError):
        plan_correction(notes, {1: NoteTarget(1, 0.0)})
    with pytest.raises(ValueError):
        plan_correction(notes, {0: NoteTarget(1, 0.0)})


def test_the_window_is_validated_only_without_a_grid():
    with pytest.raises(ValueError):
        plan_correction([], {}, window_s=0.0)
    with pytest.raises(ValueError):
        plan_correction([], {}, window_s=float("nan"))
    plan = plan_correction([], {}, grid=_grid(), window_s=0.0)
    assert plan.drift_group == "measure"


def test_an_empty_take_has_an_empty_plan_and_no_warning():
    plan = plan_correction([], {})
    assert plan.shifts == ()
    assert plan.warnings == ()
    assert plan.drift_group == "window"
    assert plan.shift_for(0) is None


def test_one_entry_per_note_in_the_input_order():
    notes = [_note(-0.10, 0.1), _note(0.10, 0.6, midi=62)]
    plan = plan_correction(notes, {1: NoteTarget(1, 0.0)})
    assert [shift.index for shift in plan.shifts] == [0, 1]
    assert plan.shifts[0].status == "unmatched"
    assert plan.shifts[0].shift_cents == 0.0
    assert plan.shifts[1].status == "applied"
    assert plan.shift_for(1) == pytest.approx(-10.0)

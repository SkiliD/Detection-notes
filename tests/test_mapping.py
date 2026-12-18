"""The truth-to-analysis pairing: one partner, half the shorter span, one label.

The cases are the render contract's, not a scoring metric: a truth note binds
to at most one analysis note, the overlap must reach half of the shorter
duration, and a different label is reported, never corrected. The last test
runs the whole seam: targets -> mapping -> planner.
"""

from __future__ import annotations

import pytest

from v2m.core.correction import plan_correction
from v2m.core.mapping import map_truth_to_analysis, to_plan_targets
from v2m.core.notes import Note
from v2m.core.targets import Reference, TargetNote, TargetTake, Vibrato
from v2m.core.truth import SungNote


def _truth_note(midi: int = 60, start: float = 0.0, dur: float = 0.5) -> SungNote:
    return SungNote(midi, start, dur)


def _analysis_note(
    midi: int = 60, start: float = 0.0, end: float = 0.5, confidence: float = 0.9
) -> Note:
    return Note(start=start, end=end, midi=midi, confidence=confidence)


def _take(notes: tuple[TargetNote, ...]) -> TargetTake:
    return TargetTake(
        take="take.wav",
        take_sha256="a" * 64,
        truth="take.truth.json",
        truth_sha256="b" * 64,
        reference=Reference(440.0, "supplied", 0.0),
        notes=notes,
        warnings=(),
    )


def _target(index: int, cents: float | None, action="correct") -> TargetNote:
    return TargetNote(
        index=index,
        start=index * 0.5,
        end=index * 0.5 + 0.5,
        label_midi=60 + index,
        source="score",
        target_cents=cents,
        action=action,
        reason="" if action == "correct" else "expressive",
        confidence="high",
        vibrato=Vibrato(False, 0.0, None, "none"),
    )


def test_an_exact_pair_binds_with_full_coverage():
    mapping = map_truth_to_analysis(
        [_truth_note()], [_analysis_note()], fingerprint="fp-1"
    )
    [entry] = mapping.entries
    assert entry.truth_index == 0
    assert entry.analysis_index == 0
    assert entry.reason is None
    assert entry.coverage == pytest.approx(1.0)
    assert mapping.unmatched_analysis == ()
    assert mapping.fingerprint == "fp-1"
    assert mapping.analysis_index(0) == 0


def test_half_the_shorter_span_is_the_floor():
    """A note starting halfway through is 50 %; one starting later is not."""
    at_half = map_truth_to_analysis(
        [_truth_note(dur=1.0)], [_analysis_note(start=0.5, end=1.5)]
    )
    assert at_half.entries[0].analysis_index == 0
    assert at_half.entries[0].coverage == pytest.approx(0.5)

    before = map_truth_to_analysis(
        [_truth_note(dur=1.0)], [_analysis_note(start=0.51, end=1.51)]
    )
    assert before.entries[0].reason == "unmatched_truth"
    assert before.entries[0].analysis_index is None
    assert before.unmatched_analysis == (0,)


def test_a_different_label_is_a_mismatch_not_a_correction():
    mapping = map_truth_to_analysis(
        [_truth_note(midi=60)], [_analysis_note(midi=61)]
    )
    [entry] = mapping.entries
    assert entry.reason == "label_mismatch"
    assert entry.analysis_index == 0
    assert entry.coverage == pytest.approx(1.0)


def test_one_analysis_note_serves_one_truth_note():
    mapping = map_truth_to_analysis(
        [_truth_note(midi=60), _truth_note(midi=62)],
        [_analysis_note(midi=60)],
    )
    assert [entry.analysis_index for entry in mapping.entries] == [0, None]
    assert [entry.reason for entry in mapping.entries] == [None, "unmatched_truth"]
    assert mapping.unmatched_analysis == ()


def test_the_nearer_start_wins_a_full_coverage_tie():
    """Both halves cover the truth fully; the nearer start is the partner."""
    mapping = map_truth_to_analysis(
        [_truth_note(dur=1.0)],
        [_analysis_note(start=0.0, end=0.5), _analysis_note(start=0.5, end=1.0)],
    )
    assert mapping.entries[0].analysis_index == 0
    assert mapping.unmatched_analysis == (1,)


def test_coverage_outranks_the_earliest_index():
    """Equal start distance, unequal overlap: the larger overlap is the partner."""
    mapping = map_truth_to_analysis(
        [_truth_note(start=1.0, dur=1.0)],
        [
            _analysis_note(start=0.9, end=1.5),  # 0.5 / 0.6
            _analysis_note(start=1.1, end=2.2),  # 0.9 / 1.0
        ],
    )
    assert mapping.entries[0].analysis_index == 1
    assert mapping.entries[0].coverage == pytest.approx(0.9)
    assert mapping.unmatched_analysis == (0,)


def test_a_longer_analysis_note_may_cover_a_short_truth_note():
    mapping = map_truth_to_analysis(
        [_truth_note(start=0.5, dur=0.2)],
        [_analysis_note(start=0.0, end=1.0)],
    )
    assert mapping.entries[0].analysis_index == 0
    assert mapping.entries[0].coverage == pytest.approx(1.0)


def test_an_unclaimed_analysis_note_is_listed():
    mapping = map_truth_to_analysis(
        [_truth_note()], [_analysis_note(), _analysis_note(start=2.0, end=2.5)]
    )
    assert mapping.unmatched_analysis == (1,)


def test_the_analysis_fingerprint_must_match_the_plan():
    with pytest.raises(ValueError, match="fingerprint"):
        map_truth_to_analysis([], [], fingerprint="new", expected_fingerprint="old")
    with pytest.raises(ValueError, match="fingerprint"):
        map_truth_to_analysis([], [], expected_fingerprint="old")
    assert (
        map_truth_to_analysis(
            [], [], fingerprint="same", expected_fingerprint="same"
        ).fingerprint
        == "same"
    )


def test_the_plan_targets_only_carry_clean_pairs():
    truth = [
        _truth_note(midi=60, start=0.0, dur=0.5),
        _truth_note(midi=62, start=0.6, dur=0.5),
    ]
    analysis = [
        _analysis_note(midi=60, start=0.0, end=0.5),
        _analysis_note(midi=61, start=0.6, end=1.1),  # wrong label
        _analysis_note(midi=67, start=2.0, end=2.5),  # no truth note
    ]
    take = _take((_target(0, 20.0), _target(1, 0.0)))
    mapping = map_truth_to_analysis(truth, analysis)

    targets = to_plan_targets(mapping, take)
    assert list(targets) == [0]
    assert targets[0].target_cents == 20.0

    plan = plan_correction(analysis, targets)
    assert [shift.status for shift in plan.shifts] == [
        "applied",
        "unmatched",
        "unmatched",
    ]
    assert plan.shifts[0].shift_cents == pytest.approx(20.0)
    assert plan.shifts[1].shift_cents == 0.0
    assert plan.shifts[2].shift_cents == 0.0


def test_an_a_freeze_target_never_becomes_a_shift():
    truth = [_truth_note(midi=60)]
    analysis = [_analysis_note(midi=60)]
    take = _take((_target(0, 0.0, "freeze"),))
    mapping = map_truth_to_analysis(truth, analysis)
    targets = to_plan_targets(mapping, take)
    plan = plan_correction(analysis, targets)
    assert plan.shifts[0].status == "frozen"
    assert plan.shifts[0].shift_cents == 0.0


def test_a_target_without_a_truth_note_is_refused_at_conversion():
    truth = [_truth_note(midi=60)]
    mapping = map_truth_to_analysis(truth, [_analysis_note(midi=60)])
    take = _take(())
    with pytest.raises(ValueError, match="truth index"):
        to_plan_targets(mapping, take)


def test_a_broken_analysis_span_is_refused():
    with pytest.raises(ValueError, match="ends before"):
        map_truth_to_analysis([], [_analysis_note(start=1.0, end=1.0)])
    with pytest.raises(ValueError, match="non-finite"):
        map_truth_to_analysis([], [_analysis_note(start=float("nan"))])

"""The global tuning estimator at the semitone cut.

A singer a little over 45 cents off sits on the OTHER side of the nearest
semitone. The estimator never clamps a measured offset: away from the cut
it keeps the ordinary median; near the cut a weighted circular median
reports the offset, and an ordinary median beyond the trust bound is
likewise ambiguous; the interpretation withholds it.

Every case below is synthetic and exact: pitch is float MIDI, so the
expected offsets need no audio, no pYIN and no tolerance beyond float
rounding.
"""

from __future__ import annotations

import pytest

from v2m.core.notes import (
    TUNING_OFFSET_MAX_ST,
    TuningOffset,
    TuningSample,
    _measure_tuning_offset,
)


def _sample(pitch: float, duration: float = 0.5, confidence: float = 0.9) -> TuningSample:
    return TuningSample(pitch, duration, confidence)


def test_a_flat_take_away_from_the_cut_keeps_the_ordinary_median():
    """Broad, mildly detuned material stays on the stable ordinary-median branch."""
    result = _measure_tuning_offset([_sample(60.04), _sample(60.06), _sample(60.05)])

    assert result.offset_st == pytest.approx(0.05, abs=1e-9)
    assert result.ambiguous is False


def test_a_45_cent_offset_is_reported_not_clamped():
    """+45 c is beyond the trust bound: keep the measured value, withhold it."""
    result = _measure_tuning_offset([_sample(60.45)] * 4)

    assert result.offset_st == pytest.approx(0.45, abs=1e-9)
    assert abs(result.offset_st) > TUNING_OFFSET_MAX_ST
    assert result.ambiguous is True


def test_a_52_cent_take_reads_the_smaller_representative():
    """+52 c is −48 c from the semitone above: report the smaller offset."""
    result = _measure_tuning_offset([_sample(60.52)] * 4)

    assert result.offset_st == pytest.approx(-0.48, abs=1e-6)
    assert result.ambiguous is True


def test_a_mixed_take_at_the_cut_prefers_the_offset_nearest_zero():
    """+45 c and +52 c describe the same mistune; the smaller offset wins."""
    result = _measure_tuning_offset([_sample(60.45), _sample(60.52)])

    assert result.offset_st == pytest.approx(0.45, abs=1e-6)
    assert result.ambiguous is True


def test_a_tiny_central_note_does_not_break_an_even_cut_split():
    """49/49 near-cut plus a 2 % central note is still one boundary mistune.

    The weighted near-cut majority ignores the 2 % central note: the 60.52
    reading stays the -48 c representative, not a 0.05 median.
    """
    result = _measure_tuning_offset(
        [
            _sample(60.45),
            _sample(60.52),
            _sample(60.05, duration=0.02, confidence=0.9),
        ]
    )

    assert result.offset_st == pytest.approx(0.45, abs=1e-6)
    assert result.ambiguous is True


def test_a_long_note_outvotes_a_short_neighbour_at_the_cut():
    """Duration weights decide a genuine tie between the two readings."""
    long_sharp = _measure_tuning_offset(
        [_sample(60.45, duration=2.0), _sample(60.52, duration=0.1)]
    )
    long_flat = _measure_tuning_offset(
        [_sample(60.45, duration=0.1), _sample(60.52, duration=2.0)]
    )

    assert long_sharp.offset_st == pytest.approx(0.45, abs=1e-6)
    assert long_flat.offset_st == pytest.approx(-0.48, abs=1e-6)
    assert long_sharp.ambiguous is True
    assert long_flat.ambiguous is True


def test_confidence_weights_the_cut_choice():
    """A sure short note can outvote a hesitant long one."""
    result = _measure_tuning_offset(
        [
            _sample(60.45, duration=1.0, confidence=0.2),
            _sample(60.52, duration=0.5, confidence=0.9),
        ]
    )

    assert result.offset_st == pytest.approx(-0.48, abs=1e-6)
    assert result.ambiguous is True


def test_a_minority_at_the_cut_does_not_move_the_median():
    """One near-cut note must not re-key a take that is otherwise settled."""
    result = _measure_tuning_offset([_sample(60.05)] * 29 + [_sample(60.45)])

    assert result.offset_st == pytest.approx(0.05, abs=1e-9)
    assert result.ambiguous is False


def test_an_ordinary_estimate_beyond_the_bound_is_ambiguous():
    """A median beyond the trust bound is withheld even off the near-cut gate.

    Three short +0.40 notes do not carry the near-cut share against two long
    +0.34 notes, so the ordinary median is +0.40; it is still beyond
    TUNING_OFFSET_MAX_ST and must be reported ambiguous, not clamped.
    """
    result = _measure_tuning_offset(
        [_sample(60.40, duration=0.01)] * 3 + [_sample(60.34, duration=10.0)] * 2
    )

    assert result.offset_st == pytest.approx(0.40, abs=1e-9)
    assert result.ambiguous is True


def test_a_spread_on_both_sides_of_zero_is_not_a_systematic_offset():
    """+0.4 and -0.4 are a melody's scatter, not a take at the cut.

    The near-cut sides carry equal weight, but a central +0.2 note is also
    present and the near-cut pitches are not one tight cluster: the stable
    +0.2 median is kept and the offset is not ambiguous.
    """
    result = _measure_tuning_offset([_sample(63.2), _sample(60.4), _sample(57.6)])

    assert result.offset_st == pytest.approx(0.2, abs=1e-9)
    assert result.ambiguous is False


def test_the_near_cut_gate_uses_duration_and_confidence():
    """One long confident near-cut note outweighs nine short unsure ones."""
    result = _measure_tuning_offset(
        [_sample(60.40, duration=2.0, confidence=0.9)]
        + [_sample(60.05, duration=0.05, confidence=0.2)] * 9
    )

    assert result.offset_st == pytest.approx(0.40, abs=1e-6)
    assert result.ambiguous is True


def test_an_even_split_across_two_notes_keeps_the_stable_median():
    """+0.4 and -0.4 on different notes are a spread, not one mistune."""
    result = _measure_tuning_offset([_sample(60.4), _sample(58.6)])

    assert result.offset_st == pytest.approx(0.0, abs=1e-12)
    assert result.ambiguous is False


def test_symmetric_deviations_on_two_different_notes_are_not_one_offset():
    """C4 +45 c and B-flat 3 -45 c are two mistunes, not a global offset.

    This is the case a wrapped-deviation span cannot see: both deviations
    lie 0.45 st from their own semitone, but the pitches are 1.9 st apart.
    The raw-pitch test keeps the stable 0 median instead of reporting one
    of the two notes as the take's tuning.
    """
    result = _measure_tuning_offset([_sample(60.45), _sample(58.55)])

    assert result.offset_st == pytest.approx(0.0, abs=1e-12)
    assert result.ambiguous is False


def test_the_even_split_spread_boundary_is_inclusive():
    """Pitches 0.15 st apart around the cut are still one boundary reading."""
    result = _measure_tuning_offset([_sample(60.425), _sample(60.575)])

    assert result.offset_st == pytest.approx(-0.425, abs=1e-6)
    assert result.ambiguous is True


def test_no_usable_evidence_never_absorbs_an_offset():
    assert _measure_tuning_offset([]) == TuningOffset(0.0, False)
    assert _measure_tuning_offset([_sample(60.45, duration=0.0, confidence=0.0)]) == (
        TuningOffset(0.0, True)
    )

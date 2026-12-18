"""Formant preservation measured on synthetic vowels.

The synthetic vowels have known formants and the current engine is a phase
vocoder: these tests pin both the measurement's ability to find the designed
formants and the engine's measured behaviour. The rule must also be able to
pass a preserving engine, so the zero-cent reading is checked.
"""

from __future__ import annotations

import pytest

from v2m.core.correction_formants import (
    MAX_MEASURED_SHIFT_CENTS,
    VOWELS,
    FormantReading,
    envelope_shift_cents,
    formant_peaks,
    measure_formant_preservation,
    synthetic_vowel,
)


def _reading(
    *,
    requested_cents: float = 50.0,
    after_hz: tuple[float | None, ...] = (800.0, 1200.0, 2500.0, 3500.0),
    envelope_cents: float = 0.0,
    envelope_correlation: float = 0.999,
) -> FormantReading:
    return FormantReading(
        vowel="a",
        f0_hz=220.0,
        requested_cents=requested_cents,
        before_hz=(800.0, 1200.0, 2500.0, 3500.0),
        after_hz=after_hz,
        envelope_cents=envelope_cents,
        envelope_correlation=envelope_correlation,
    )


def test_the_synthetic_vowels_lay_four_formants_near_the_design() -> None:
    for vowel, design in VOWELS.items():
        peaks = formant_peaks(synthetic_vowel(vowel))
        assert len(peaks) == len(design)
        for measured, wanted in zip(peaks, design, strict=True):
            # The low F1 sits on a broad shoulder; 25% admits that bias while
            # still rejecting a peak that belongs to another formant.
            assert measured == pytest.approx(wanted, rel=0.25)


def test_the_current_engine_moves_the_envelope_with_the_pitch() -> None:
    readings = measure_formant_preservation(("a",), (-50.0, 50.0))
    for reading in readings:
        assert reading.envelope_cents == pytest.approx(
            reading.requested_cents, abs=6.0
        )
        assert reading.envelope_correlation > 0.98
        assert reading.formant_shift_ratio == pytest.approx(1.0, abs=0.25)
        assert not reading.preserved


def test_every_vowel_follows_the_pitch_in_both_directions() -> None:
    readings = measure_formant_preservation(("a", "i", "u"), (-50.0, 50.0))
    assert len(readings) == 6
    for reading in readings:
        assert abs(reading.envelope_cents) >= 40.0
        assert abs(reading.formant_shift_ratio or 0.0) >= 0.60
        assert not reading.preserved


def test_the_rule_can_pass_a_preserving_engine() -> None:
    reading = measure_formant_preservation(("a",), (0.0,))[0]
    assert reading.envelope_cents == pytest.approx(0.0, abs=1.0)
    assert reading.formant_shift_ratio is None
    assert reading.preserved


def test_the_rule_rejects_a_destroyed_envelope_shape() -> None:
    assert not _reading(envelope_correlation=0.20).preserved


def test_the_rule_rejects_one_moved_formant() -> None:
    after = (800.0, 1200.0 * 2.0 ** (86.0 / 1200.0), 2500.0, 3500.0)
    assert not _reading(after_hz=after).preserved


def test_the_rule_accepts_a_fixed_formant_set() -> None:
    assert _reading().preserved


def test_a_pitch_change_with_fixed_formants_does_not_move_the_envelope() -> None:
    before = synthetic_vowel("a", f0_hz=220.0)
    after = synthetic_vowel("a", f0_hz=220.0 * 2.0 ** (50.0 / 1200.0))
    lag, correlation = envelope_shift_cents(before, after)
    assert lag == pytest.approx(0.0, abs=2.0)
    assert correlation > 0.99


def test_the_boundary_shift_is_measured_and_refused() -> None:
    readings = measure_formant_preservation(("a",), (-100.0, 100.0))
    for reading in readings:
        assert reading.envelope_cents == pytest.approx(
            reading.requested_cents, abs=15.0
        )
        assert not reading.preserved


def test_unknown_vowels_and_oversized_shifts_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown vowel"):
        synthetic_vowel("x")
    with pytest.raises(ValueError, match="within"):
        measure_formant_preservation(("a",), (MAX_MEASURED_SHIFT_CENTS + 1.0,))

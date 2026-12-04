"""`core/mic_cal` pins the evidence gates (pure, no Qt): enough rounds
AND a big enough mean, else nothing — and a missed target never counts.
"""

from __future__ import annotations

import pytest

from v2m.core import mic_cal
from v2m.core.intonation import MIN_CENTS, MIN_NOTES


def _rounds_at(offset_cents: float, n: int = mic_cal.ROUNDS) -> tuple[list[float], list[float]]:
    """Targets and heard pitches sitting `offset_cents` apart."""
    targets = [440.0 * (2.0 ** (r / 12.0)) for r in range(n)]
    heard = [t * (2.0 ** (offset_cents / 1200.0)) for t in targets]
    return targets, heard


def test_a_consistent_run_names_the_offset():
    targets, heard = _rounds_at(-30.0)
    verdict = mic_cal.collect(heard, targets)
    assert verdict.recordable
    assert verdict.offset_cents == pytest.approx(-30.0, abs=0.5)
    assert verdict.n_used == mic_cal.ROUNDS
    assert verdict.n_skipped == 0


def test_a_scattered_run_offers_nothing():
    """Noise never calibrates: the mean is inside MIN_CENTS."""
    targets, heard = _rounds_at(0.0)
    # nudge rounds in alternating directions a few cents apart
    heard = [t * (2.0 ** ((5.0 if r % 2 else -5.0) / 1200.0)) for r, t in enumerate(targets)]
    verdict = mic_cal.collect(heard, targets)
    assert not verdict.recordable
    assert verdict.offset_cents is None


def test_too_few_used_rounds_offer_nothing():
    targets, heard = _rounds_at(-30.0)
    used_sliced = heard[: MIN_NOTES - 1]  # one round wasted drops below the gate
    verdict = mic_cal.collect(used_sliced, targets[: len(used_sliced)])
    assert not verdict.recordable
    assert verdict.n_used == len(used_sliced)


def test_a_missed_target_is_not_evidence_about_the_device():
    """A half-semitone-off round measures the singer, never the mic."""
    targets, heard = _rounds_at(-30.0)
    heard[0] = targets[0] * 2.0  # an octave off: useless
    verdict = mic_cal.collect(heard, targets)
    assert verdict.n_used == mic_cal.ROUNDS - 1


def test_an_alternating_voice_never_averages_into_a_habit():
    """A ±0.18-st alternating voice passes TARGET_ST but fails MIN_CENTS:
    the mean's gate refuses the lean, nothing is recordable."""
    targets, heard = _rounds_at(18.0)
    heard = [t * (2.0 ** ((-18.0 if r % 2 else 18.0) / 1200.0)) for r, t in enumerate(targets)]
    verdict = mic_cal.collect(heard, targets)
    assert not verdict.recordable
    assert verdict.offset_cents is None
    assert verdict.n_used == mic_cal.ROUNDS


def test_the_thresholds_come_from_intonation():
    """The calibration subscribes to the report's own gates (no fork)."""
    assert mic_cal.ROUNDS >= MIN_NOTES
    targets, heard = _rounds_at(MIN_CENTS - 0.1)
    assert not mic_cal.collect(heard, targets).recordable
    targets, heard = _rounds_at(MIN_CENTS)
    assert mic_cal.collect(heard, targets).recordable


def test_the_persistence_round_trips_and_a_bad_file_is_nothing(tmp_path, monkeypatch):
    cal = tmp_path / "cal.json"
    monkeypatch.setattr(mic_cal, "CAL_FILE", cal)
    assert mic_cal.read() is None  # absent: no calibration

    targets, heard = _rounds_at(24.0)
    verdict = mic_cal.collect(heard, targets)
    assert mic_cal.write(verdict, targets)
    saved = mic_cal.read()
    assert saved is not None and saved["offset_cents"] == pytest.approx(24.0, abs=0.5)

    cal.write_text("not json", encoding="utf-8")
    assert mic_cal.read() is None  # corrupt: falls back silently

    assert mic_cal.clear()
    assert mic_cal.read() is None

    # a refused verdict writes nothing
    targets, heard = _rounds_at(0.0)
    scatter = [t * (2.0 ** ((3.0 if r % 2 else -3.0) / 1200.0)) for r, t in enumerate(targets)]
    assert not mic_cal.write(mic_cal.collect(scatter, targets), targets)


def test_heard_names_a_fresh_pitch_before_it_has_held():
    """The card shows a fresh pitch at once; only `held` is evidence."""
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    assert hold.heard(10.05) == 440.0
    assert hold.held(10.05) is None
    assert hold.held(10.101) == 440.0


def test_the_freshness_window_ends_after_a_quarter_second():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    assert hold.heard(10.25) == 440.0
    assert hold.heard(10.251) is None
    assert hold.held(10.251) is None


def test_the_hold_boundary_is_a_tenth_of_a_second():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 0.0)
    assert hold.held(0.099) is None
    assert hold.held(0.1) == 440.0


def test_a_jump_restarts_the_hold():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    jumped = 440.0 * 2.0 ** (25.1 / 1200.0)
    hold.observe(jumped, 10.20)
    assert hold.held(10.25) is None
    assert hold.held(10.30) == pytest.approx(jumped)


def test_a_step_inside_the_stable_band_keeps_the_run():
    """Vibrato moves a few cents; it is still the same held note."""
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    near = 440.0 * 2.0 ** (24.9 / 1200.0)
    hold.observe(near, 10.20)
    assert hold.held(10.20) == pytest.approx(near)


def test_an_invalid_pitch_is_not_heard():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    for bad in (float("nan"), 0.0, -1.0):
        hold.observe(bad, 10.05)
        assert hold.heard(10.05) is None
        assert hold.held(10.10) is None
    # a valid frame after the invalid one starts a NEW run: it cannot inherit
    # the hold the pre-invalid pitch had accumulated
    hold.observe(440.0, 10.20)
    assert hold.held(10.20) is None
    assert hold.held(10.31) == 440.0


def test_rearm_forgets_the_run():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    assert hold.held(10.20) == 440.0
    hold.rearm()
    assert hold.heard(10.20) is None
    assert hold.held(10.20) is None


def test_a_second_frame_inside_the_window_keeps_the_same_run():
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    hold.observe(440.0, 10.05)
    assert hold.held(10.101) == 440.0


def test_a_silent_gap_keeps_the_current_run():
    """A stale pitch is not heard; the next frame of the same pitch does
    not restart the hold, so a re-attack can count without a new hold."""
    hold = mic_cal.CalibrationHold()
    hold.observe(440.0, 10.0)
    assert hold.heard(10.30) is None
    hold.observe(440.0, 10.30)
    assert hold.held(10.30) == 440.0

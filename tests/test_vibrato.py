"""Vibrato measurement: a periodic wobble is read, a scoop and noise are not.

Every curve is synthetic and built at the analysis frame rate (43 Hz), so the
expected rate and peak-to-peak are exact. The tests pin the three refusals the
correction window cannot make: a slow drift, a weak wobble and a rate outside
the 4-8 Hz band.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from v2m.core.vibrato import (
    MIN_DURATION_S,
    RATE_MAX_HZ,
    RATE_MIN_HZ,
    measure_note_vibrato,
    measure_vibrato,
)

SR = 43.0  # the pYIN frame rate at 22.05 kHz with a 512-sample hop


def _wave(rate: float, amplitude: float, duration: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(int(round(duration * SR))) / SR
    cents = amplitude * np.sin(2.0 * np.pi * rate * times)
    return times, cents


def test_a_steady_five_hertz_vibrato_is_measured():
    times, cents = _wave(5.0, 30.0)
    measure = measure_vibrato(times, cents)
    assert measure.present
    assert measure.peak_to_peak_cents == pytest.approx(60.0, abs=1.0)
    assert measure.rate_hz == pytest.approx(5.0, abs=0.1)
    assert measure.cycles == pytest.approx(6.0, abs=0.2)
    assert measure.periodicity > 0.8


def test_a_faster_smaller_vibrato_is_measured():
    times, cents = _wave(6.5, 20.0)
    measure = measure_vibrato(times, cents)
    assert measure.present
    assert measure.peak_to_peak_cents == pytest.approx(40.0, abs=1.0)
    assert measure.rate_hz == pytest.approx(6.5, abs=0.15)


def test_a_steady_note_has_no_vibrato():
    times, _ = _wave(5.0, 0.0)
    measure = measure_vibrato(times, np.zeros_like(times))
    assert not measure.present
    assert measure.peak_to_peak_cents == 0.0
    assert measure.rate_hz is None
    assert measure.cycles == 0.0


def test_a_linear_drift_is_not_a_vibrato():
    """A 40-cent scoop is removed by the trend, so nothing periodic remains."""
    times, _ = _wave(5.0, 0.0)
    cents = np.linspace(-20.0, 20.0, times.size)
    measure = measure_vibrato(times, cents)
    assert not measure.present
    assert measure.peak_to_peak_cents < 1.0
    assert measure.rate_hz is None
    assert measure.cycles == 0.0


def test_ten_cents_peak_to_peak_is_present_at_the_floor():
    """The annotation's expected amplitude starts at 10 cents; 5 + 5 is that."""
    times, cents = _wave(5.0, 5.0)
    measure = measure_vibrato(times, cents)
    assert measure.present
    assert measure.peak_to_peak_cents == pytest.approx(10.0, abs=0.1)


def test_a_weak_wobble_stays_below_the_ten_cent_floor():
    times, cents = _wave(5.0, 3.0)
    measure = measure_vibrato(times, cents)
    assert not measure.present
    assert measure.peak_to_peak_cents == pytest.approx(6.0, abs=0.5)
    assert measure.rate_hz is None


def test_a_rate_outside_the_band_is_refused():
    times, cents = _wave(12.0, 30.0)
    measure = measure_vibrato(times, cents)
    assert not measure.present
    assert measure.rate_hz is None


def test_noise_is_not_a_vibrato():
    rng = np.random.default_rng(7)
    times, _ = _wave(5.0, 0.0)
    cents = rng.normal(0.0, 10.0, times.size)
    measure = measure_vibrato(times, cents)
    assert not measure.present
    assert measure.periodicity < 0.5


def test_a_note_shorter_than_two_cycles_is_refused():
    times, cents = _wave(5.0, 30.0, duration=0.2)
    assert times[-1] - times[0] < MIN_DURATION_S
    measure = measure_vibrato(times, cents)
    assert not measure.present
    assert measure.rate_hz is None


def test_non_finite_frames_are_skipped_not_counted():
    times, cents = _wave(5.0, 30.0)
    cents = cents.copy()
    cents[::7] = np.nan
    measure = measure_vibrato(times, cents)
    assert measure.present
    assert measure.rate_hz == pytest.approx(5.0, abs=0.15)


def test_a_note_is_measured_from_its_own_median():
    times, cents = _wave(5.0, 30.0, duration=1.0)
    hz = 220.0 * 2.0 ** (cents / 1200.0)
    note = SimpleNamespace(start=float(times[0]), end=float(times[-1]))
    track = SimpleNamespace(times=times, hz=hz, fine_hz=None)
    measure = measure_note_vibrato(note, track)
    assert measure.present
    assert measure.peak_to_peak_cents == pytest.approx(60.0, abs=1.5)
    assert measure.rate_hz == pytest.approx(5.0, abs=0.15)


def test_the_fine_curve_wins_over_the_coarse_one():
    times, cents = _wave(6.0, 25.0, duration=1.0)
    hz = np.full(times.size, 220.0)
    fine = 220.0 * 2.0 ** (cents / 1200.0)
    note = SimpleNamespace(start=float(times[0]), end=float(times[-1]))
    track = SimpleNamespace(times=times, hz=hz, fine_hz=fine)
    measure = measure_note_vibrato(note, track)
    assert measure.present
    assert measure.rate_hz == pytest.approx(6.0, abs=0.15)


def test_a_note_with_no_voiced_frame_is_absent():
    times, cents = _wave(5.0, 30.0)
    note = SimpleNamespace(start=5.0, end=6.0)
    track = SimpleNamespace(times=times, hz=220.0 * 2.0 ** (cents / 1200.0), fine_hz=None)
    measure = measure_note_vibrato(note, track)
    assert not measure.present
    assert measure.peak_to_peak_cents == 0.0
    assert measure.rate_hz is None


def test_the_band_and_the_duration_are_public_bounds():
    assert RATE_MIN_HZ < RATE_MAX_HZ
    assert MIN_DURATION_S > 0.0


def test_mismatched_curve_lengths_are_refused():
    with pytest.raises(ValueError, match="same length"):
        measure_vibrato([0.0, 0.1, 0.2], [0.0, 1.0])

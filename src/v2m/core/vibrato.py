"""Vibrato measurement: amplitude and rate from a pitch curve, in cents.

The correction reads a 2048-sample window (about 93 ms at the analysis rate),
which cannot resolve a 5-7 Hz modulation: the smoothing that makes a stable
plateau also hides the vibrato inside it. This module measures the modulation
on the curve itself, so the listening study can check that a constant cent
shift preserved the singer's vibrato instead of trusting the correction
window.

Two numbers are read from one spectral peak:

- the rate, the frequency of the strongest component between 3.5 and 8.5 Hz
  (the annotation's expected 4-8 Hz, with a margin for a fast or slow take);
- the peak-to-peak amplitude, 2*sqrt(2) times the RMS of the detrended curve:
  exact for a sine, and insensitive to a single stray frame.

A linear trend is removed first. A slow scoop or a drift is not a vibrato:
presence also needs a periodic peak (half of the detrended power within two
bins of the peak), at least two full cycles, and at least 10 cents peak to
peak. Anything weaker is reported as absent with its measured amplitude, so a
reader sees why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# A note shorter than this cannot hold two cycles even at the fast end.
MIN_DURATION_S = 0.30
MIN_SAMPLES = 8
MIN_CYCLES = 2.0
# The annotation's expected range starts at 10 cents peak to peak. The RMS of
# a finite window reads a nominal 10.0 as 9.9, so the floor has its own
# one-decimal tolerance: 9.9 is the same measurement written twice.
MIN_PEAK_TO_PEAK_CENTS = 10.0
PEAK_TO_PEAK_TOL_CENTS = 0.1
# 4-8 Hz expected, with a half-hertz margin on each side.
RATE_MIN_HZ = 3.5
RATE_MAX_HZ = 8.5
# Share of the detrended power that must sit at the peak for a periodic read.
MIN_PERIODICITY = 0.5
# Two bins each side cover a Hann window's main lobe.
_PEAK_BINS = 2


class _Span(Protocol):
    """What a note must expose: its time span."""

    start: float
    end: float


class _Curve(Protocol):
    """What a pitch track must expose: times and the two readings."""

    times: np.ndarray
    hz: np.ndarray
    fine_hz: np.ndarray | None


@dataclass(frozen=True)
class VibratoMeasure:
    """One note's modulation: present or not, how wide, how fast.

    `peak_to_peak_cents` is always the measured value, even when `present` is
    False (a weak 5-cent wobble reads 5, not 0). `rate_hz` is None unless the
    measurement is a vibrato; `cycles` and `periodicity` explain the verdict.
    """

    present: bool
    peak_to_peak_cents: float
    rate_hz: float | None
    cycles: float
    periodicity: float


def measure_vibrato(times, cents) -> VibratoMeasure:
    """Measure one note's curve, already centred on its own pitch."""
    t = np.asarray(times, dtype=float).reshape(-1)
    values = np.asarray(cents, dtype=float).reshape(-1)
    if t.shape != values.shape:
        raise ValueError("times and cents must have the same length")
    keep = np.isfinite(t) & np.isfinite(values)
    t, values = t[keep], values[keep]
    if t.size < MIN_SAMPLES:
        return _absent(0.0)
    order = np.argsort(t, kind="stable")
    t, values = t[order], values[order]
    span = float(t[-1] - t[0])
    residual = _detrend(t, values)
    peak_to_peak = round(_peak_to_peak(residual), 1)
    if (
        span < MIN_DURATION_S
        or peak_to_peak < MIN_PEAK_TO_PEAK_CENTS - PEAK_TO_PEAK_TOL_CENTS
    ):
        return _absent(peak_to_peak)

    rate, periodicity = _spectral_peak(t, residual, span)
    cycles = span * rate
    present = (
        RATE_MIN_HZ <= rate <= RATE_MAX_HZ
        and periodicity >= MIN_PERIODICITY
        and cycles >= MIN_CYCLES
    )
    return VibratoMeasure(
        present=present,
        peak_to_peak_cents=peak_to_peak,
        rate_hz=round(rate, 2) if present else None,
        cycles=round(cycles, 2) if present else 0.0,
        periodicity=round(periodicity, 3),
    )


def measure_note_vibrato(note: _Span, track: _Curve) -> VibratoMeasure:
    """Measure the frames of one note, from the fine curve when it exists.

    The fine curve is the reporting measurement the intonation report already
    prefers; the pYIN curve is the fallback. The note's own median is the
    centre, so the result does not depend on its label or on the take's tuning
    offset. A note with no voiced frame is absent, not an error.
    """
    times = np.asarray(track.times, dtype=float)
    hz = np.asarray(track.fine_hz if track.fine_hz is not None else track.hz, dtype=float)
    inside = (times >= note.start) & (times <= note.end) & np.isfinite(hz) & (hz > 0.0)
    selected = hz[inside]
    if selected.size == 0:
        return _absent(0.0)
    cents = 1200.0 * np.log2(selected / float(np.median(selected)))
    return measure_vibrato(times[inside], cents)


def _detrend(t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Remove the best straight line: a scoop, a drift, or a plain offset."""
    centred = t - float(t[0])
    design = np.column_stack([np.ones_like(centred), centred])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def _peak_to_peak(residual: np.ndarray) -> float:
    """A sine's peak-to-peak from its RMS; one stray frame cannot double it."""
    rms = float(np.sqrt(np.mean(np.square(residual))))
    return 2.0 * float(np.sqrt(2.0)) * rms


def _spectral_peak(
    t: np.ndarray, residual: np.ndarray, span: float
) -> tuple[float, float]:
    """The strongest 3.5-8.5 Hz component, and its share of the power."""
    dt = float(np.median(np.diff(t)))
    count = max(MIN_SAMPLES, int(round(span / dt)) + 1)
    uniform_t = np.linspace(float(t[0]), float(t[-1]), count)
    uniform = np.interp(uniform_t, t, residual)
    windowed = uniform * np.hanning(count)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(count, d=span / (count - 1))
    band = np.flatnonzero((freqs >= RATE_MIN_HZ) & (freqs <= RATE_MAX_HZ))
    if band.size == 0:
        return 0.0, 0.0
    total = float(np.sum(power[1:]))
    if total <= 0.0:
        return 0.0, 0.0
    peak = int(band[int(np.argmax(power[band]))])
    low = max(0, peak - _PEAK_BINS)
    high = min(power.size, peak + _PEAK_BINS + 1)
    periodicity = float(np.sum(power[low:high])) / total
    rate = _refine(freqs, power, peak)
    return rate, periodicity


def _refine(freqs: np.ndarray, power: np.ndarray, peak: int) -> float:
    """Parabolic interpolation around the peak bin, in hertz."""
    if peak <= 0 or peak >= power.size - 1:
        return float(freqs[peak])
    a = float(np.log(power[peak - 1] + 1e-20))
    b = float(np.log(power[peak] + 1e-20))
    c = float(np.log(power[peak + 1] + 1e-20))
    denominator = a - 2.0 * b + c
    if denominator == 0.0:
        return float(freqs[peak])
    offset = 0.5 * (a - c) / denominator
    step = float(freqs[1] - freqs[0])
    return float(freqs[peak]) + offset * step


def _absent(peak_to_peak: float) -> VibratoMeasure:
    return VibratoMeasure(
        present=False,
        peak_to_peak_cents=round(peak_to_peak, 1),
        rate_hz=None,
        cycles=0.0,
        periodicity=0.0,
    )


__all__ = [
    "MIN_DURATION_S",
    "MIN_PEAK_TO_PEAK_CENTS",
    "RATE_MAX_HZ",
    "RATE_MIN_HZ",
    "VibratoMeasure",
    "measure_note_vibrato",
    "measure_vibrato",
]

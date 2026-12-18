"""Formant preservation of the correction shifter, measured on synthetic vowels.

The render contract asks the engine to keep the singer's formants where they
were sung. A constant pitch shift through a phase vocoder moves the whole
spectral envelope by the shift ratio, so the formant pattern keeps its shape
but changes its absolute position. This module measures that movement, so the
study's engine choice rests on numbers, not on the shifter's name.

Three vowels (/a/, /i/, /u/) are built with a source-filter model: an impulse
train at F0 through a cascade of four two-pole resonators, then a lip-radiation
difference. The formants are read on a cepstral envelope (0.5-4 ms lifter),
not on the F0 harmonics, so a 220 Hz source does not fake a formant peak. The
envelope's best shift is the primary reading: it is one number per render and
does not depend on peak pairing. Per-formant peaks near their original
positions show the same movement in hertz.

A shifter preserves the formants when the envelope moves by at most a tenth of
the pitch shift (`PRESERVATION_RATIO_MAX`), its shape stays correlated
(`MIN_ENVELOPE_CORRELATION`), and no readable formant moves by more than
`max(FORMANT_TOLERANCE_CENTS, a tenth of the shift)`: 5 cents on a 50-cent
correction, the protocol's smallest non-empty pitch difference. The current
phase vocoder is far above that; the tests pin the measured ratio so a future
engine cannot silently inherit this result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, lfilter

from . import audio_io
from .playback import pitch_shift_signal

SR = audio_io.SR
F0_HZ = 220.0
DURATION_S = 1.0
# A four-formant female-ish vowel set, in hertz. The absolute values matter
# less than the contrast between the three vowels: the measurement follows
# each formant from before to after, not the design value.
VOWELS: dict[str, tuple[float, ...]] = {
    "a": (800.0, 1200.0, 2500.0, 3500.0),
    "i": (300.0, 2300.0, 3000.0, 3800.0),
    "u": (350.0, 800.0, 2400.0, 3400.0),
}
BANDWIDTHS_HZ = (80.0, 100.0, 120.0, 150.0)
# The study's shifts: the matrix's small and large moves, plus the ±100-cent
# refusal boundary. The render contract refuses beyond ±100, so the
# measurement does too.
STUDY_SHIFTS_CENTS = (-100.0, -50.0, -30.0, -20.0, 20.0, 30.0, 50.0, 100.0)
MAX_MEASURED_SHIFT_CENTS = 100.0
# The formant envelope lives between 0.5 and 4 ms in quefrency: shorter keeps
# the spectral tilt, longer keeps the F0 harmonics instead of the formants.
LIFTER_S = (0.0005, 0.004)
ENVELOPE_BAND_HZ = (100.0, 4000.0)
PEAK_FLOOR_HZ = 90.0
PEAK_CEILING_HZ = 5000.0
# A formant may move by a tenth of the pitch shift and still count as kept:
# 5 cents at 50 cents, the protocol's "non-empty trial" margin. The absolute
# floor covers the cepstral peak's own reading noise on a low, broad F1.
PRESERVATION_RATIO_MAX = 0.10
FORMANT_TOLERANCE_CENTS = 5.0
# A shifter that destroys the envelope shape must not pass on a zero lag.
MIN_ENVELOPE_CORRELATION = 0.95


@dataclass(frozen=True)
class FormantReading:
    """One vowel's formants before and after one constant shift.

    `before_hz` and `after_hz` pair by index; `after_hz` is None when the
    shifted envelope has no peak near that formant. `formant_cents` derives
    from the pairs, with None in the same position. `envelope_cents` is the
    best whole-envelope lag: it is positive when the formants moved up. The
    verdict needs the lag, the shape correlation and every readable formant.
    """

    vowel: str
    f0_hz: float
    requested_cents: float
    before_hz: tuple[float, ...]
    after_hz: tuple[float | None, ...]
    envelope_cents: float
    envelope_correlation: float

    def __post_init__(self) -> None:
        if self.vowel not in VOWELS:
            raise ValueError(f"unknown vowel: {self.vowel!r}")
        if (
            isinstance(self.f0_hz, bool)
            or not isinstance(self.f0_hz, (int, float))
            or not math.isfinite(float(self.f0_hz))
            or float(self.f0_hz) <= 0.0
        ):
            raise ValueError("f0_hz must be finite and positive")
        if (
            isinstance(self.requested_cents, bool)
            or not isinstance(self.requested_cents, (int, float))
            or not math.isfinite(float(self.requested_cents))
        ):
            raise ValueError("requested_cents must be finite")
        if len(self.after_hz) != len(self.before_hz):
            raise ValueError("before_hz and after_hz must pair by index")
        if not self.before_hz or any(
            not math.isfinite(value) or value <= 0.0 for value in self.before_hz
        ):
            raise ValueError("before_hz must hold finite positive frequencies")
        for value in self.after_hz:
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError("after_hz must hold finite positive frequencies")
        if not math.isfinite(self.envelope_cents):
            raise ValueError("envelope_cents must be finite")
        if not math.isfinite(self.envelope_correlation):
            raise ValueError("envelope_correlation must be finite")

    @property
    def formant_cents(self) -> tuple[float | None, ...]:
        """Each readable formant's movement, aligned with `before_hz`."""
        return tuple(
            1200.0 * math.log2(measured / reference)
            if measured is not None
            else None
            for reference, measured in zip(
                self.before_hz, self.after_hz, strict=True
            )
        )

    @property
    def median_formant_cents(self) -> float | None:
        """The typical movement of the readable formants, in cents.

        The median is used because a low, broad F1 can land on a shoulder and
        report an outlier; the other three formants stay clean.
        """
        readable = [value for value in self.formant_cents if value is not None]
        if not readable:
            return None
        ordered = sorted(readable)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return 0.5 * (ordered[middle - 1] + ordered[middle])

    @property
    def formant_shift_ratio(self) -> float | None:
        """The formant movement over the pitch shift; 0 is preserved, 1 follows."""
        median = self.median_formant_cents
        if median is None or self.requested_cents == 0.0:
            return None
        return median / self.requested_cents

    @property
    def preserved(self) -> bool:
        """True when the envelope and every readable formant stayed put.

        The envelope must move by at most a tenth of the shift, keep its shape
        (correlation at least `MIN_ENVELOPE_CORRELATION`), and no formant may
        move by more than `max(FORMANT_TOLERANCE_CENTS, a tenth of the shift)`.
        A reading with no readable formant cannot prove preservation.
        """
        if self.envelope_correlation < MIN_ENVELOPE_CORRELATION:
            return False
        readable = [value for value in self.formant_cents if value is not None]
        if not readable:
            return False
        allowed = max(
            FORMANT_TOLERANCE_CENTS,
            abs(self.requested_cents) * PRESERVATION_RATIO_MAX,
        )
        if any(abs(value) > allowed for value in readable):
            return False
        if self.requested_cents == 0.0:
            return abs(self.envelope_cents) <= 1.0
        return (
            abs(self.envelope_cents)
            <= abs(self.requested_cents) * PRESERVATION_RATIO_MAX
        )


def synthetic_vowel(
    vowel: str,
    *,
    f0_hz: float = F0_HZ,
    sr: int = SR,
    duration_s: float = DURATION_S,
) -> np.ndarray:
    """One vowel from an impulse train through four formant resonators.

    The 20 ms edge fades and the peak normalization keep the render's own
    fades and gain from entering the measurement. The returned signal is mono
    float32 at `sr`, one second by default.
    """
    if vowel not in VOWELS:
        raise ValueError(f"unknown vowel: {vowel!r}")
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError("sr must be a positive integer")
    if not math.isfinite(f0_hz) or f0_hz <= 0.0 or f0_hz >= sr / 3.0:
        raise ValueError("f0_hz must be finite, positive and below sr/3")
    if not math.isfinite(duration_s) or duration_s < 0.20:
        raise ValueError("duration_s must be at least 0.20 s")
    samples = int(round(duration_s * sr))
    source = np.zeros(samples, dtype=np.float64)
    period = sr / float(f0_hz)
    for position in np.arange(0.0, samples, period):
        index = int(round(position))
        if index < samples:
            source[index] = 1.0
    filtered = source
    for frequency, bandwidth in zip(VOWELS[vowel], BANDWIDTHS_HZ, strict=True):
        radius = math.exp(-math.pi * bandwidth / sr)
        angle = 2.0 * math.pi * frequency / sr
        filtered = lfilter(
            [1.0],
            [1.0, -2.0 * radius * math.cos(angle), radius * radius],
            filtered,
        )
    # Lip radiation: one difference removes the filter cascade's DC lift.
    signal = np.diff(filtered, prepend=0.0)
    fade = int(round(0.020 * sr))
    signal[:fade] *= np.linspace(0.0, 1.0, fade)
    signal[-fade:] *= np.linspace(1.0, 0.0, fade)
    peak = float(np.max(np.abs(signal)))
    if peak <= 0.0:
        raise ValueError("the synthetic vowel is silent")
    return (0.3 * signal / peak).astype(np.float32)


def log_envelope(
    signal: np.ndarray, sr: int = SR
) -> tuple[np.ndarray, np.ndarray]:
    """The cepstrally smoothed log spectrum of the signal's steady middle.

    The 0.5-4 ms lifter keeps the formant envelope and drops the F0 harmonics
    and the overall gain. Returns the frequency grid and the zero-mean log
    envelope, both from the same FFT length, so two signals can be compared.
    """
    data = np.asarray(signal, dtype=np.float64)
    if data.ndim != 1 or data.size < 64:
        raise ValueError("the formant reading needs one signal of 64 samples or more")
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError("sr must be a positive integer")
    start = int(0.2 * len(data))
    end = int(0.8 * len(data))
    segment = data[start:end]
    if len(segment) < 64:
        segment = data
    windowed = segment * np.hanning(len(segment))
    log_magnitude = np.log(np.maximum(np.abs(np.fft.rfft(windowed)), 1e-12))
    cepstrum = np.fft.irfft(log_magnitude, n=len(segment))
    low = max(1, int(round(LIFTER_S[0] * sr)))
    high = min(
        max(low + 1, int(round(LIFTER_S[1] * sr))),
        (len(cepstrum) - 1) // 2,
    )
    mask = np.zeros(len(cepstrum), dtype=bool)
    mask[low:high] = True
    mask[-high:-low] = True
    envelope = np.fft.rfft(cepstrum * mask).real
    frequencies = np.fft.rfftfreq(len(segment), 1.0 / sr)
    return frequencies, envelope


def formant_peaks(
    signal: np.ndarray,
    sr: int = SR,
    *,
    count: int = 4,
    prominence: float = 0.02,
) -> tuple[float, ...]:
    """The vowel's formant peaks, by prominence, sorted by frequency.

    Used on the unshifted reference. `prominence` is in the log envelope's
    units; 0.02 separates the four synthetic formants from the ripple between
    them.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    frequencies, envelope = log_envelope(signal, sr)
    found, properties = find_peaks(envelope, prominence=prominence)
    rows = [
        (float(frequencies[index]), float(properties["prominences"][position]))
        for position, index in enumerate(found)
        if PEAK_FLOOR_HZ <= frequencies[index] <= PEAK_CEILING_HZ
    ]
    rows.sort(key=lambda row: -row[1])
    return tuple(sorted(row[0] for row in rows[:count]))


def formants_near(
    signal: np.ndarray,
    targets: Sequence[float],
    sr: int = SR,
    *,
    tolerance_cents: float = 300.0,
) -> tuple[float | None, ...]:
    """The envelope peak nearest each target formant, within a cent window.

    The window is independent of the requested shift, so a formant that stayed
    put and a formant that followed the pitch are both read. The strongest
    local maximum is used; when the window holds no local maximum, the formant
    is unreadable and None is returned, rather than a shoulder.
    """
    if not math.isfinite(tolerance_cents) or tolerance_cents <= 0.0:
        raise ValueError("tolerance_cents must be finite and positive")
    frequencies, envelope = log_envelope(signal, sr)
    result: list[float | None] = []
    for target in targets:
        if not math.isfinite(target) or target <= 0.0:
            raise ValueError("targets must hold finite positive frequencies")
        low = target * 2.0 ** (-tolerance_cents / 1200.0)
        high = target * 2.0 ** (tolerance_cents / 1200.0)
        indices = np.where((frequencies >= low) & (frequencies <= high))[0]
        if indices.size == 0:
            result.append(None)
            continue
        local = [
            int(index)
            for index in indices
            if 0 < index < len(envelope) - 1
            and envelope[index] >= envelope[index - 1]
            and envelope[index] >= envelope[index + 1]
        ]
        if not local:
            result.append(None)
            continue
        best = max(local, key=lambda index: envelope[index])
        result.append(float(frequencies[best]))
    return tuple(result)


def envelope_shift_cents(
    before: np.ndarray,
    after: np.ndarray,
    sr: int = SR,
    *,
    max_cents: int = 150,
) -> tuple[float, float]:
    """The envelope's best lag from `before` to `after`, in cents.

    The after envelope is sampled at `f * ratio`; a positive reading means the
    formants moved up. The band is fixed (100-4000 Hz) for every candidate, so
    the search does not favour one direction. Returns the lag and the
    correlation at that lag.
    """
    if not isinstance(max_cents, int) or isinstance(max_cents, bool) or max_cents < 1:
        raise ValueError("max_cents must be a positive integer")
    first = np.asarray(before)
    second = np.asarray(after)
    if first.shape != second.shape:
        raise ValueError("the two envelopes need the same signal length")
    frequencies, reference = log_envelope(first, sr)
    _, shifted = log_envelope(second, sr)
    band = (frequencies >= ENVELOPE_BAND_HZ[0]) & (
        frequencies <= ENVELOPE_BAND_HZ[1]
    )
    x = reference[band]
    x = x - float(np.mean(x))
    best = -2.0
    best_cents = 0.0
    for cents in range(-max_cents, max_cents + 1):
        ratio = 2.0 ** (cents / 1200.0)
        sampled = np.interp(frequencies * ratio, frequencies, shifted)
        y = sampled[band]
        y = y - float(np.mean(y))
        denominator = math.sqrt(
            float(np.dot(x, x)) * float(np.dot(y, y))
        )
        if denominator <= 0.0:
            continue
        correlation = float(np.dot(x, y)) / denominator
        if correlation > best:
            best = correlation
            best_cents = float(cents)
    if best <= -2.0:
        raise ValueError("the envelope has no usable correlation")
    return best_cents, best


def measure_formant_preservation(
    vowels: Sequence[str] = tuple(VOWELS),
    shifts_cents: Sequence[float] = STUDY_SHIFTS_CENTS,
    *,
    f0_hz: float = F0_HZ,
    sr: int = SR,
) -> tuple[FormantReading, ...]:
    """Read every vowel at every shift through the current engine.

    The before formants come from the unshifted vowel; the after formants are
    searched near them, and the whole-envelope lag is measured independently.
    The engine is not changed: this is a reading of `pitch_shift_signal`.
    """
    checked_vowels = tuple(vowels)
    if not checked_vowels:
        raise ValueError("at least one vowel is required")
    if len(set(checked_vowels)) != len(checked_vowels):
        raise ValueError("vowels must be unique")
    checked_shifts = tuple(float(value) for value in shifts_cents)
    for value in checked_shifts:
        if not math.isfinite(value) or abs(value) > MAX_MEASURED_SHIFT_CENTS:
            raise ValueError(
                f"shifts must be finite and within ±{MAX_MEASURED_SHIFT_CENTS:.0f} cents"
            )
    readings: list[FormantReading] = []
    for vowel in checked_vowels:
        signal = synthetic_vowel(vowel, f0_hz=f0_hz, sr=sr)
        before = formant_peaks(signal, sr)
        for cents in checked_shifts:
            shifted = pitch_shift_signal(signal, cents / 100.0, sr)
            after = formants_near(shifted, before, sr)
            envelope_cents, correlation = envelope_shift_cents(
                signal, shifted, sr
            )
            readings.append(
                FormantReading(
                    vowel=vowel,
                    f0_hz=f0_hz,
                    requested_cents=cents,
                    before_hz=before,
                    after_hz=after,
                    envelope_cents=envelope_cents,
                    envelope_correlation=correlation,
                )
            )
    return tuple(readings)


__all__ = [
    "BANDWIDTHS_HZ",
    "F0_HZ",
    "FORMANT_TOLERANCE_CENTS",
    "FormantReading",
    "MAX_MEASURED_SHIFT_CENTS",
    "MIN_ENVELOPE_CORRELATION",
    "PRESERVATION_RATIO_MAX",
    "STUDY_SHIFTS_CENTS",
    "VOWELS",
    "envelope_shift_cents",
    "formant_peaks",
    "formants_near",
    "log_envelope",
    "measure_formant_preservation",
    "synthetic_vowel",
]

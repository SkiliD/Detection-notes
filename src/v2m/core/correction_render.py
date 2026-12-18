"""Render the listening study's five versions and check each trial's gap.

The protocol (`docs/project/correction-justesse-ecoute-abx.md`) compares five
versions of one take: A is the original, and B/C/D/E are the four cells of a
2x2 matrix (target: explicit or semitone; drift: smoothed or none). This
module turns one correction plan into those five renders and verifies, from
the rendered audio itself, that every pair of versions shows the cent gap the
plans asked for.

Rendering rules, all from the render contract:

- one CONSTANT shift per note, applied to the whole note; the vibrato is
  preserved by construction because every instant moves by the same value;
- a short fade (10-30 ms) at the EDGES of a run of shifted notes, so a
  corrected passage does not click against the original; the fade moves no
  start and no end;
- the same engine, the same duration and the same sample alignment for every
  version: only the plan changes;
- one gain per version, on the whole excerpt, so the versions of a trial sit
  within 0.5 LU of each other and under -1 dBFS peak.

The shifter is the project's existing `playback.pitch_shift_signal` (librosa
phase vocoder). It keeps pitch, duration and vibrato; it does NOT preserve
formants, so this is the interim engine the contract's open choice still
names. The check measures the audio, not the plan: it re-reads each rendered
version with the project's pitch tracker (`pitch.track_pitch_offline`) and
compares the median fine pitch inside each note. It also reads each version's
RMS-envelope lag against A with a 5 ms bar, so a time-shifted render fails. A
render that applied the wrong sign, the wrong amount or a time offset fails
`TrialCheck.ok`.

`write_render_artifacts` writes the study's paper trail: one
`v2m-correction-plan/1` document per correction (B to E), next to its WAV,
and one `v2m-render-checks/1` document per version (A included) under
`checks/`. The plan carries both note indices, the unpaired notes, the
warnings and the take and analysis fingerprints; the checks carry the gain,
the level and peak read back from the signal, the WAV and plan hashes, and
the trials the version takes part in.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from . import audio_io
from .correction import (
    DRIFT_WINDOW_S,
    CorrectionPlan,
    NoteShift,
    NoteTarget,
    plan_correction,
)
from .grid import BeatGrid
from .mapping import NoteMapping
from .notes import Note
from .pitch import PitchTrack, track_pitch_offline
from .playback import pitch_shift_signal

Version = Literal["A", "B", "C", "D", "E"]
CorrectionVersion = Literal["B", "C", "D", "E"]

# The two study documents: one plan per correction, one checks file per render.
PLAN_FORMAT = "v2m-correction-plan/1"
CHECKS_FORMAT = "v2m-render-checks/1"
PLAN_SUFFIX = ".plan.json"
CHECKS_SUFFIX = ".checks.json"
CHECKS_FOLDER = "checks"
ALL_VERSIONS: tuple[Version, ...] = ("A", "B", "C", "D", "E")
CORRECTION_VERSIONS: tuple[CorrectionVersion, ...] = ("B", "C", "D", "E")
_HEX64 = re.compile(r"\A[0-9a-fA-F]{64}\Z")

# The protocol's pairs, in priority order: A/B then B/C first, B/D and B/E
# second. A/A (the null pair) is a listening control, not a render.
TRIAL_PAIRS: tuple[tuple[Version, Version], ...] = (
    ("A", "B"),
    ("B", "C"),
    ("B", "D"),
    ("B", "E"),
)

# The render contract's fade range is 10-30 ms; the middle keeps a click out
# while leaving the note's body untouched.
CROSSFADE_S = 0.020
# The study's level rule: one gain per version, within 0.5 LU, peak <= -1 dBFS.
TARGET_LUFS = -23.0
LEVEL_TOLERANCE_LU = 0.5
PEAK_CEILING_DBFS = -1.0
# The samples are float32: a ceiling hit within a hundredth of a dB is exact
# in intent, and a 1e-9 bar would fail on float rounding alone.
PEAK_TOLERANCE_DB = 0.01
# A realized gap away from its plan by more than its own tolerance fails the
# trial. The measured engine residuals are under 0.1 cent, so the bar is
# tight for a small shift: a reversed 5-cent shift must not pass. The floor
# keeps tracker noise out, the ceiling keeps a large shift's vocoder error in.
GAP_TOLERANCE_CENTS = 10.0
MIN_GAP_TOLERANCE_CENTS = 2.0
GAP_TOLERANCE_SHARE = 0.25
# The protocol's "non-empty trial": below 5 cents a pair cannot show a
# preference, so a pair whose largest planned gap is smaller is not a trial.
EMPTY_TRIAL_CENTS = 5.0
# The render may change pitch, never time. The check reads the best lag on
# short-time RMS envelopes (5 ms frames, 1 ms hop), so a pitch shift does not
# move the estimate. The phase vocoder's envelope smears by up to 2 ms
# (measured on the study's take), so 5 ms is the bar: above the engine's own
# smear, far below a moved note or phrase.
ALIGNMENT_WINDOW_S = 0.005
ALIGNMENT_HOP_S = 0.001
ALIGNMENT_SEARCH_S = 0.100
ALIGNMENT_TOLERANCE_S = 0.005
# BS.1770 integrated loudness: 400 ms blocks at 75% overlap, two gates.
LOUDNESS_BLOCK_S = 0.4
LOUDNESS_ABSOLUTE_GATE_LUFS = -70.0
LOUDNESS_RELATIVE_GATE_LU = -10.0


@dataclass(frozen=True)
class RenderMetadata:
    """The take and analysis a render belongs to, as the study files name them.

    Both the plan and the checks file carry these values. The take hash and
    the analysis fingerprint let a reader refuse a different take or a changed
    analysis instead of pairing stale data with a new render.
    """

    take: str
    take_sha256: str
    truth: str
    targets: str
    analysis_fingerprint: str
    reference_a4_hz: float

    def __post_init__(self) -> None:
        for field in ("take", "truth", "targets", "analysis_fingerprint"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        if not isinstance(self.take_sha256, str) or not _HEX64.match(
            self.take_sha256
        ):
            raise ValueError("take_sha256 must be 64 hexadecimal characters")
        a4 = self.reference_a4_hz
        if isinstance(a4, bool) or not isinstance(a4, (int, float)):
            raise ValueError("reference_a4_hz must be a number")
        if not math.isfinite(float(a4)) or float(a4) <= 0.0:
            raise ValueError("reference_a4_hz must be finite and positive")
        object.__setattr__(self, "reference_a4_hz", float(a4))


@dataclass(frozen=True)
class RenderArtifacts:
    """What one render stage wrote: the five WAVs, the plans, the checks."""

    wavs: dict[Version, Path]
    plans: dict[CorrectionVersion, Path]
    checks: dict[Version, Path]


@dataclass(frozen=True)
class RenderedVersion:
    """One rendered version: its audio, its level, and the plan it carries."""

    version: Version
    signal: np.ndarray
    sr: int
    plan: CorrectionPlan | None
    gain_db: float
    lufs: float | None
    peak_dbfs: float


@dataclass(frozen=True)
class NoteGap:
    """One note's planned cent gap between two versions, and what was heard.

    `planned_cents` is the difference of the two plans' shifts for this note
    (A contributes 0). `measured_cents` is the difference of the two rendered
    pitches, read from their fine pitch curves. `residual_cents` is what the
    render did not deliver; None when either side could not be measured.
    """

    index: int
    planned_cents: float
    measured_cents: float | None

    @property
    def residual_cents(self) -> float | None:
        if self.measured_cents is None:
            return None
        return self.measured_cents - self.planned_cents


@dataclass(frozen=True)
class TrialCheck:
    """One pair's render verification: gaps, levels, length, and the verdict."""

    left: Version
    right: Version
    notes: tuple[NoteGap, ...]
    level_spread_lu: float | None
    max_peak_dbfs: float
    same_length: bool
    # The larger absolute envelope lag of the two versions against A; None
    # when a lag could not be read (a flat envelope or a different length).
    alignment_error_s: float | None

    @property
    def pair(self) -> str:
        return f"{self.left}/{self.right}"

    @property
    def aligned(self) -> bool:
        """Both versions sit on the original's timeline within 5 ms."""
        return (
            self.alignment_error_s is not None
            and self.alignment_error_s <= ALIGNMENT_TOLERANCE_S
        )

    @property
    def largest_planned_cents(self) -> float:
        """The pair's biggest planned gap: below 5 cents it is not a trial."""
        return max((abs(gap.planned_cents) for gap in self.notes), default=0.0)

    @property
    def ok(self) -> bool:
        """Every gap matches, the levels agree, and the timeline is shared."""
        if not self.notes or self.largest_planned_cents < EMPTY_TRIAL_CENTS:
            return False
        for gap in self.notes:
            residual = gap.residual_cents
            if residual is None or abs(residual) > gap_tolerance(gap.planned_cents):
                return False
        return (
            self.level_spread_lu is not None
            and self.level_spread_lu <= LEVEL_TOLERANCE_LU + 1e-9
            and self.max_peak_dbfs <= PEAK_CEILING_DBFS + PEAK_TOLERANCE_DB
            and self.same_length
            and self.aligned
        )


def variant_plans(
    notes: Sequence[Note],
    targets: Mapping[int, NoteTarget],
    *,
    grid: BeatGrid | None = None,
    window_s: float = DRIFT_WINDOW_S,
) -> dict[CorrectionVersion, CorrectionPlan]:
    """The four correction plans of the study's 2x2 matrix.

    B is the design (explicit targets, smoothed drift); C keeps the drift and
    moves every `correct` note to its semitone; D keeps the targets and drops
    the drift; E does both. A keep/freeze note has no local correction, so its
    annotated target is left alone: the target factor only moves what the
    target moves.
    """
    semitone = _semitone_targets(targets)
    b = plan_correction(notes, targets, grid=grid, window_s=window_s)
    # C holds B's drift constant: the matrix changes the target alone, and the
    # drift estimate reads the target, so it must not be measured again here.
    drift = {shift.group: shift.drift_cents for shift in b.shifts}
    return {
        "B": b,
        "C": plan_correction(
            notes, semitone, grid=grid, window_s=window_s, drift_by_group=drift
        ),
        "D": plan_correction(
            notes, targets, grid=grid, window_s=window_s, drift="none"
        ),
        "E": plan_correction(
            notes, semitone, grid=grid, window_s=window_s, drift="none"
        ),
    }


def _semitone_targets(
    targets: Mapping[int, NoteTarget],
) -> dict[int, NoteTarget]:
    """The target matrix's semitone column: 0 cents on every corrected note."""
    return {
        index: (
            NoteTarget(index, 0.0) if target.action == "correct" else target
        )
        for index, target in targets.items()
    }


def render_take(
    signal: np.ndarray, sr: int, plan: CorrectionPlan
) -> np.ndarray:
    """Apply one plan to one take: same length, same timeline, new pitch.

    Each matched note receives its constant shift over its own samples. A
    short fade at the outer edges of a run of shifted notes blends back into
    the original, so a corrected passage meets the original without a click;
    inside a run the notes meet as they did in the take, no original dip. The
    first and last sample of a run keep the original's value. A `refused` or
    `unmatched` note carries shift 0 and is not touched.
    """
    source = _mono_signal(signal)
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError("sr must be a positive integer")
    out = source.copy()
    spans: list[tuple[int, int, float]] = []
    for shift in plan.shifts:
        if shift.status in ("refused", "unmatched") or shift.shift_cents == 0.0:
            continue
        i0 = max(0, int(round(shift.start * sr)))
        i1 = min(len(source), int(round(shift.end * sr)))
        if i1 - i0 < 2:
            continue
        spans.append((i0, i1, shift.shift_cents / 100.0))
    for index, (i0, i1, semitones) in enumerate(spans):
        # A fade belongs at a corrected/uncorrected seam, not between two
        # corrected notes: fading both there would return the original pitch
        # for 40 ms in the middle of a corrected phrase.
        previous = spans[index - 1] if index else None
        following = spans[index + 1] if index + 1 < len(spans) else None
        fade_in = previous is None or previous[1] < i0 - 1
        fade_out = following is None or following[0] > i1 + 1
        _blend_note(
            out, source, i0, i1, semitones, sr, fade_in=fade_in, fade_out=fade_out
        )
    return out


def _blend_note(
    out: np.ndarray,
    source: np.ndarray,
    i0: int,
    i1: int,
    semitones: float,
    sr: int,
    *,
    fade_in: bool,
    fade_out: bool,
) -> None:
    """Write one shifted note, fading only at the requested edges."""
    segment = source[i0:i1]
    shifted = pitch_shift_signal(segment, semitones, sr)
    fade = min(int(round(CROSSFADE_S * sr)), len(segment) // 4)
    if fade < 1:
        out[i0:i1] = shifted
        return
    # endpoint=True is the contract's exact edge: the fade's first sample is
    # the original's and its last is the original's too, so no edge moves.
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    start, end = i0, i1
    if fade_in:
        out[i0 : i0 + fade] = segment[:fade] * (1.0 - ramp) + shifted[:fade] * ramp
        start = i0 + fade
    if fade_out:
        out[i1 - fade : i1] = (
            shifted[len(shifted) - fade :] * (1.0 - ramp)
            + segment[len(segment) - fade :] * ramp
        )
        end = i1 - fade
    if start < end:
        out[start:end] = shifted[start - i0 : end - i0]


def render_versions(
    signal: np.ndarray,
    sr: int,
    notes: Sequence[Note],
    targets: Mapping[int, NoteTarget],
    *,
    grid: BeatGrid | None = None,
    window_s: float = DRIFT_WINDOW_S,
) -> dict[Version, RenderedVersion]:
    """Render A-E for one take, each version level-matched on its own.

    A is the original signal; B-E are the four plans. Every version receives
    one gain computed from its own integrated loudness, capped so the peak
    stays at or under -1 dBFS. A short signal has no integrated loudness
    (BS.1770 needs a 400 ms block); it keeps gain 0 unless the peak ceiling
    asks for a cut, and the check will refuse its level.
    """
    source = _mono_signal(signal)
    plans = variant_plans(notes, targets, grid=grid, window_s=window_s)
    versions: dict[Version, RenderedVersion] = {
        "A": _levelized("A", source, sr, None)
    }
    for version, plan in plans.items():
        versions[version] = _levelized(
            version, render_take(source, sr, plan), sr, plan
        )
    return versions


def _levelized(
    version: Version,
    signal: np.ndarray,
    sr: int,
    plan: CorrectionPlan | None,
) -> RenderedVersion:
    """Apply the protocol's one gain for this version, under the peak ceiling."""
    peak = peak_dbfs(signal)
    lufs = integrated_lufs(signal, sr)
    if lufs is None:
        gain_db = min(0.0, PEAK_CEILING_DBFS - peak)
    else:
        gain_db = min(
            TARGET_LUFS - lufs, PEAK_CEILING_DBFS - peak
        )
    gained = _apply_gain(signal, gain_db)
    return RenderedVersion(
        version=version,
        signal=gained,
        sr=sr,
        plan=plan,
        gain_db=gain_db,
        lufs=integrated_lufs(gained, sr),
        peak_dbfs=peak_dbfs(gained),
    )


def _apply_gain(signal: np.ndarray, gain_db: float) -> np.ndarray:
    if gain_db == 0.0:
        # a copy: A must not alias the caller's array (a mutation would edit
        # the take's own signal)
        return np.array(signal, dtype=np.float32, copy=True)
    return np.asarray(
        signal * 10.0 ** (gain_db / 20.0), dtype=np.float32
    )


def peak_dbfs(signal: np.ndarray) -> float:
    """The signal's absolute peak in dBFS; -inf for digital silence."""
    data = np.asarray(signal, dtype=np.float64)
    if data.size == 0:
        return float("-inf")
    peak = float(np.max(np.abs(data)))
    if peak <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(peak)


def integrated_lufs(signal: np.ndarray, sr: int) -> float | None:
    """ITU-R BS.1770 integrated loudness of a mono signal, in LUFS.

    The K-weighting is the standard pre-filter and RLB high-pass, bilinearly
    transformed to `sr`; the gating is the standard one (-70 LUFS absolute,
    then -10 LU under the absolute-gated mean). A signal shorter than one
    400 ms block, or pure silence, has no integrated loudness and reads None.
    """
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError("sr must be a positive integer")
    data = np.asarray(signal, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("integrated loudness reads one mono signal")
    block = int(round(LOUDNESS_BLOCK_S * sr))
    if block < 1 or len(data) < block:
        return None
    weighted = _k_weighted(data, sr)
    hop = block // 4
    mean_squares = [
        float(np.mean(weighted[start : start + block] ** 2))
        for start in range(0, len(weighted) - block + 1, hop)
    ]
    absolute = [
        value
        for value in mean_squares
        if _block_loudness(value) > LOUDNESS_ABSOLUTE_GATE_LUFS
    ]
    if not absolute:
        return None
    relative_gate = (
        _block_loudness(float(np.mean(absolute))) + LOUDNESS_RELATIVE_GATE_LU
    )
    gated = [
        value for value in absolute if _block_loudness(value) > relative_gate
    ]
    if not gated:
        return None
    return _block_loudness(float(np.mean(gated)))


def _block_loudness(mean_square: float) -> float:
    """One block's loudness from its mean square; -inf below digital zero."""
    if mean_square <= 0.0:
        return float("-inf")
    return -0.691 + 10.0 * math.log10(mean_square)


def _k_weighted(data: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 K-weighting: the high shelf, then the RLB high-pass."""
    from scipy.signal import lfilter

    # Stage 1, the pre-filter (a +4 dB high shelf).
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b = [
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
    ]
    a = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    filtered = lfilter(b, a, data)
    # Stage 2, the RLB high-pass at 38 Hz.
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    b = [1.0 / a0, -2.0 / a0, 1.0 / a0]
    a = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.asarray(lfilter(b, a, filtered), dtype=np.float64)


def check_trials(
    versions: Mapping[Version, RenderedVersion],
    notes: Sequence[NoteShift],
) -> tuple[TrialCheck, ...]:
    """Verify every protocol pair against the rendered audio.

    The reference is A's own pitch curve. For each version and each matched
    note, the median fine pitch inside the note's stable body becomes a cent
    position relative to A; a pair's measured gap is the difference of those
    positions, and the planned gap is the difference of the two plans' shifts.
    The timeline is read too: each version's best RMS-envelope lag against A
    must stay within 5 ms, so a shifted render fails even with correct cent
    gaps. The check reads the audio, never the plan it is verifying.

    `notes` is one plan's shift list (any of B-E): it names the notes and
    their spans, which are identical across the five versions.
    """
    missing = [version for version in ALL_VERSIONS if version not in versions]
    if missing:
        raise ValueError(f"the check needs every version, missing: {', '.join(missing)}")
    sr_values = {rendered.sr for rendered in versions.values()}
    if len(sr_values) != 1:
        raise ValueError("the check needs one sample rate for every version")
    reference = versions["A"]
    tracks: dict[Version, PitchTrack] = {
        version: track_pitch_offline(rendered.signal, rendered.sr)
        for version, rendered in versions.items()
    }
    positions: dict[Version, dict[int, float | None]] = {
        version: _note_positions(track, tracks["A"], notes)
        for version, track in tracks.items()
    }
    # The levels and peaks are read from the signals the check actually holds,
    # never from the render record: a swapped signal must not pass on a stale
    # record (measured: a -15.4 LUFS signal under a -23.0 LUFS record passed).
    levels_by_version = {
        version: integrated_lufs(rendered.signal, rendered.sr)
        for version, rendered in versions.items()
    }
    peaks = {
        version: peak_dbfs(rendered.signal)
        for version, rendered in versions.items()
    }
    alignments: dict[Version, float | None] = {
        version: alignment_lag(reference.signal, rendered.signal, rendered.sr)
        for version, rendered in versions.items()
    }
    statuses = _statuses(versions)
    same_length = all(
        len(rendered.signal) == len(reference.signal)
        for rendered in versions.values()
    )
    checks: list[TrialCheck] = []
    for left, right in TRIAL_PAIRS:
        gaps = tuple(
            NoteGap(
                index=shift.index,
                planned_cents=_planned(versions, right, shift.index)
                - _planned(versions, left, shift.index),
                measured_cents=_difference(
                    positions, left, right, shift.index
                ),
            )
            for shift in notes
            if _is_rendered(statuses, shift.index)
        )
        levels = [
            value
            for value in (levels_by_version[left], levels_by_version[right])
            if value is not None
        ]
        spread = max(levels) - min(levels) if len(levels) == 2 else None
        checks.append(
            TrialCheck(
                left=left,
                right=right,
                notes=gaps,
                level_spread_lu=spread,
                max_peak_dbfs=max(peaks[left], peaks[right]),
                same_length=same_length,
                alignment_error_s=_alignment_error(alignments, left, right),
            )
        )
    return tuple(checks)


def alignment_lag(
    reference: np.ndarray, signal: np.ndarray, sr: int
) -> float | None:
    """The best time offset of `signal` against `reference`, in seconds.

    A positive lag means `signal` arrives later than `reference`. Both signals
    must have the same length and sample rate; a time-stretched version has no
    single lag and reads None. The offset comes from the short-time RMS
    envelopes (5 ms frames, 1 ms hop), so a constant pitch shift does not move
    the reading; the search stops at ±100 ms. A flat envelope on either side
    has no unique lag and reads None. A lag at the search edge is reported as
    measured: the caller's 5 ms tolerance refuses it.
    """
    if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
        raise ValueError("sr must be a positive integer")
    first = _mono_signal(reference)
    second = _mono_signal(signal)
    if len(first) != len(second):
        return None
    window = max(1, int(round(ALIGNMENT_WINDOW_S * sr)))
    hop = max(1, int(round(ALIGNMENT_HOP_S * sr)))
    if len(first) < window + hop:
        return None
    frames = 1 + (len(first) - window) // hop
    max_lag = min(
        int(round(ALIGNMENT_SEARCH_S / ALIGNMENT_HOP_S)),
        max(1, (frames - 3) // 2),
    )
    first_envelope = _rms_envelope(first, window, hop)
    second_envelope = _rms_envelope(second, window, hop)
    if np.allclose(first_envelope, first_envelope[0]) or np.allclose(
        second_envelope, second_envelope[0]
    ):
        return None
    best_lag = 0
    best = -math.inf
    for lag in range(-max_lag, max_lag + 1):
        left = first_envelope[max(0, lag) : frames + min(0, lag)]
        right = second_envelope[max(0, -lag) : frames - max(0, lag)]
        if len(left) < 3:
            continue
        left = left - float(np.mean(left))
        right = right - float(np.mean(right))
        denominator = math.sqrt(
            float(np.dot(left, left)) * float(np.dot(right, right))
        )
        if denominator <= 1e-12:
            continue
        value = float(np.dot(left, right)) / denominator
        if value > best or (value == best and abs(lag) < abs(best_lag)):
            best = value
            best_lag = lag
    if not math.isfinite(best) or best <= 0.0:
        return None
    # A lag of L compares first[t+L] with second[t]: it is the negative of
    # second's delay, so flip it to the docstring's "later" convention.
    return -best_lag * ALIGNMENT_HOP_S


def _rms_envelope(signal: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Short-time RMS frames, one every `hop` samples."""
    squares = np.asarray(signal, dtype=np.float64) ** 2
    cumulative = np.concatenate(([0.0], np.cumsum(squares)))
    starts = np.arange(0, len(signal) - window + 1, hop)
    ends = starts + window
    energy = (cumulative[ends] - cumulative[starts]) / window
    return np.sqrt(np.maximum(energy, 0.0))


def _alignment_error(
    alignments: Mapping[Version, float | None],
    left: Version,
    right: Version,
) -> float | None:
    """The pair's worst absolute lag against A; None if either is unreadable."""
    left_value = alignments[left]
    right_value = alignments[right]
    if left_value is None or right_value is None:
        return None
    return max(abs(left_value), abs(right_value))


def gap_tolerance(planned_cents: float) -> float:
    """The allowed realized-gap error for a planned gap, in cents.

    A small shift gets a 2-cent floor, a large one the 10-cent ceiling, and
    between them a quarter of the planned gap. A reversed 5-cent shift is 10
    cents off and fails; the engine's measured residual is under 0.1 cent.
    """
    return min(
        GAP_TOLERANCE_CENTS,
        max(MIN_GAP_TOLERANCE_CENTS, GAP_TOLERANCE_SHARE * abs(planned_cents)),
    )


def _statuses(
    versions: Mapping[Version, RenderedVersion],
) -> dict[int, tuple[str, ...]]:
    """Every version's render status for each note index."""
    result: dict[int, list[str]] = {}
    for version in ("B", "C", "D", "E"):
        plan = versions[version].plan
        if plan is None:
            continue
        for shift in plan.shifts:
            result.setdefault(shift.index, []).append(shift.status)
    return {index: tuple(values) for index, values in result.items()}


def _is_rendered(statuses: dict[int, tuple[str, ...]], index: int) -> bool:
    """True when any version actually rendered this note.

    A note B refuses can still be applied by C (a semitone target is a
    smaller move), so the B plan alone cannot decide what the pair measured.
    """
    return any(
        status in ("applied", "kept", "frozen")
        for status in statuses.get(index, ())
    )


def _planned(
    versions: Mapping[Version, RenderedVersion], version: Version, index: int
) -> float:
    """One version's planned shift for one note; A contributes 0."""
    plan = versions[version].plan
    if plan is None:
        return 0.0
    value = plan.shift_for(index)
    return 0.0 if value is None else value


def _difference(
    positions: dict[Version, dict[int, float | None]],
    left: Version,
    right: Version,
    index: int,
) -> float | None:
    left_value = positions[left].get(index)
    right_value = positions[right].get(index)
    if left_value is None or right_value is None:
        return None
    return right_value - left_value


def _note_positions(
    track: PitchTrack,
    reference: PitchTrack,
    notes: Sequence[NoteShift],
) -> dict[int, float | None]:
    """Each note's median fine pitch, in cents relative to the reference."""
    fine = track.fine_hz
    ref_fine = reference.fine_hz
    if fine is None or ref_fine is None:
        return {shift.index: None for shift in notes}
    result: dict[int, float | None] = {}
    for shift in notes:
        span = shift.end - shift.start
        margin = max(CROSSFADE_S, 0.10 * span)
        lo, hi = shift.start + margin, shift.end - margin
        measured = _median_hz(track.times, fine, lo, hi)
        base = _median_hz(reference.times, ref_fine, lo, hi)
        if measured is None or base is None or base <= 0.0:
            result[shift.index] = None
        else:
            result[shift.index] = 1200.0 * math.log2(measured / base)
    return result


def _median_hz(
    times: np.ndarray, fine: np.ndarray, lo: float, hi: float
) -> float | None:
    """Median fine pitch of the frames inside [lo, hi], or None if too few."""
    if hi <= lo:
        return None
    mask = (times >= lo) & (times <= hi) & np.isfinite(fine) & (fine > 0.0)
    values = fine[mask]
    if values.size < 3:
        return None
    return float(np.median(values))


def write_versions(
    versions: Mapping[Version, RenderedVersion],
    folder: Path | str,
    stem: str,
) -> dict[Version, Path]:
    """Write one WAV per version, named by the version for this stage only.

    The study's blind packaging (`correction_package.package_renders`) writes
    coded copies under `renders/`; a version name never belongs in that folder.
    """
    destination = Path(folder)
    written: dict[Version, Path] = {}
    for version, rendered in versions.items():
        path = destination / f"{stem}_{version.lower()}.wav"
        audio_io.save_file(rendered.signal, str(path), rendered.sr)
        written[version] = path
    return written


def plan_document(
    plan: CorrectionPlan,
    mapping: NoteMapping,
    metadata: RenderMetadata,
) -> dict[str, Any]:
    """The `v2m-correction-plan/1` document for one correction version.

    `notes` keeps the analysis order and names both sides: the truth index the
    target was annotated on and the analysis index the renderer moves. A note
    with no clean truth match keeps a null `truth_index` and appears in
    `unmatched` with its reason. The mapping must carry the same analysis
    fingerprint as `metadata`: a plan built on another analysis is refused,
    never replayed.
    """
    if mapping.fingerprint != metadata.analysis_fingerprint:
        raise ValueError(
            "the mapping was built on another analysis (fingerprint differs)"
        )
    truth_by_analysis = _truth_by_analysis(mapping)
    notes: list[dict[str, Any]] = []
    for shift in plan.shifts:
        truth_index = truth_by_analysis.get(shift.index)
        if shift.status != "unmatched" and truth_index is None:
            raise ValueError(
                f"analysis note {shift.index} has no clean truth match"
            )
        notes.append(
            {
                "truth_index": truth_index,
                "analysis_index": shift.index,
                "label_midi": shift.midi,
                "target_cents": _cents(shift.target_cents),
                "measured_cents": _cents(shift.measured_cents),
                "drift_cents": _cents(shift.drift_cents),
                "local_cents": _cents(shift.local_cents),
                "shift_cents": _cents(shift.shift_cents),
                "action": shift.action,
                "status": shift.status,
            }
        )
    return {
        "format": PLAN_FORMAT,
        "take": metadata.take,
        "take_sha256": metadata.take_sha256,
        "truth": metadata.truth,
        "targets": metadata.targets,
        "analysis_fingerprint": metadata.analysis_fingerprint,
        "reference_a4_hz": metadata.reference_a4_hz,
        "drift_window": plan.drift_group,
        "notes": notes,
        "unmatched": _unmatched(plan, mapping, truth_by_analysis),
        "warnings": list(plan.warnings),
    }


def checks_document(
    rendered: RenderedVersion,
    trials: Sequence[TrialCheck],
    metadata: RenderMetadata,
    *,
    wav_name: str,
    wav_sha256: str,
    alignment_s: float | None,
    plan_name: str | None = None,
    plan_sha256: str | None = None,
) -> dict[str, Any]:
    """The `v2m-render-checks/1` document for one rendered version.

    The level and the peak are read from the signal now, not copied from the
    render record. `null` means not measurable (a signal shorter than one
    BS.1770 block, digital silence, or a flat envelope with no unique lag),
    never zero. The WAV and plan hashes are the fingerprints the study key
    carries; a B-E version cannot omit its plan or its hash.
    """
    if (plan_name is None) != (plan_sha256 is None):
        raise ValueError("a plan name and its hash come together")
    if not isinstance(wav_sha256, str) or not _HEX64.match(wav_sha256):
        raise ValueError("wav_sha256 must be 64 hexadecimal characters")
    if plan_sha256 is not None and not _HEX64.match(plan_sha256):
        raise ValueError("plan_sha256 must be 64 hexadecimal characters")
    if rendered.version == "A":
        if plan_name is not None:
            raise ValueError("A is the original and has no correction plan")
    elif rendered.plan is None or plan_name is None or plan_sha256 is None:
        raise ValueError(
            f"version {rendered.version} needs its plan and its hash"
        )
    relevant = [
        trial
        for trial in trials
        if rendered.version in (trial.left, trial.right)
    ]
    max_shift = (
        max((abs(shift.shift_cents) for shift in rendered.plan.shifts), default=0.0)
        if rendered.plan is not None
        else 0.0
    )
    return {
        "format": CHECKS_FORMAT,
        "take": metadata.take,
        "take_sha256": metadata.take_sha256,
        "analysis_fingerprint": metadata.analysis_fingerprint,
        "version": rendered.version,
        "wav": wav_name,
        "wav_sha256": wav_sha256,
        "plan": plan_name,
        "plan_sha256": plan_sha256,
        "samples": int(rendered.signal.size),
        "sr": rendered.sr,
        "duration_s": _number(rendered.signal.size / rendered.sr, 3),
        "gain_db": _decibels(rendered.gain_db),
        "lufs": _decibels(integrated_lufs(rendered.signal, rendered.sr)),
        "peak_dbfs": _decibels(peak_dbfs(rendered.signal)),
        "alignment_ms": _milliseconds(alignment_s),
        "alignment_tolerance_ms": ALIGNMENT_TOLERANCE_S * 1000.0,
        "same_length": (
            all(trial.same_length for trial in relevant) if relevant else None
        ),
        "max_shift_cents": _cents(max_shift),
        "trials": [_trial_document(trial) for trial in relevant],
    }


def write_render_artifacts(
    versions: Mapping[Version, RenderedVersion],
    mapping: NoteMapping,
    metadata: RenderMetadata,
    folder: Path | str,
    stem: str,
    *,
    strict: bool = True,
) -> RenderArtifacts:
    """Write the WAVs, the four plans and the five checks files.

    Layout: `<stem>_<version>.wav`, `<stem>_<version>.plan.json` next to each
    corrected WAV (B to E; A has no plan), and
    `checks/<stem>_<version>.checks.json` for every version. Each checks file
    holds the trials its version takes part in. With `strict=True`, a trial
    that does not match its plan raises after the files are written, so a
    failed render stays inspectable but cannot pass silently.
    """
    destination = Path(folder)
    if not stem or stem in (".", "..") or Path(stem).name != stem or any(
        separator in stem for separator in ("/", "\\")
    ):
        raise ValueError("stem must be one file-name component")
    b_rendered = versions.get("B")
    if b_rendered is None or b_rendered.plan is None:
        raise ValueError("version B has no plan")
    # Build every plan before the first check or write: a mapping built on
    # another analysis must leave no WAV behind.
    documents: dict[CorrectionVersion, dict[str, Any]] = {}
    for version in CORRECTION_VERSIONS:
        plan = versions[version].plan
        if plan is None:
            raise ValueError(f"version {version} has no plan")
        documents[version] = plan_document(plan, mapping, metadata)
    trials = check_trials(versions, b_rendered.plan.shifts)
    wavs = write_versions(versions, destination, stem)
    plans: dict[CorrectionVersion, Path] = {}
    for version, document in documents.items():
        path = destination / f"{stem}_{version.lower()}{PLAN_SUFFIX}"
        write_json_document(document, path)
        plans[version] = path
    alignments: dict[Version, float | None] = {
        version: alignment_lag(
            versions["A"].signal, rendered.signal, rendered.sr
        )
        for version, rendered in versions.items()
    }
    checks_paths: dict[Version, Path] = {}
    for version in ALL_VERSIONS:
        wav = wavs[version]
        plan_path = plans.get(cast(CorrectionVersion, version))
        path = destination / CHECKS_FOLDER / f"{stem}_{version.lower()}{CHECKS_SUFFIX}"
        write_json_document(
            checks_document(
                versions[version],
                trials,
                metadata,
                wav_name=wav.name,
                wav_sha256=sha256_file(wav),
                alignment_s=alignments[version],
                plan_name=plan_path.name if plan_path is not None else None,
                plan_sha256=(
                    sha256_file(plan_path) if plan_path is not None else None
                ),
            ),
            path,
        )
        checks_paths[version] = path
    failed = [trial.pair for trial in trials if not trial.ok]
    if strict and failed:
        raise ValueError(
            f"the render failed its trial check: {', '.join(failed)}"
        )
    return RenderArtifacts(wavs=wavs, plans=plans, checks=checks_paths)


def _truth_by_analysis(mapping: NoteMapping) -> dict[int, int]:
    """The clean truth index of each analysis index; no mismatch, no guess."""
    result: dict[int, int] = {}
    for entry in mapping.entries:
        if entry.reason is None and entry.analysis_index is not None:
            result[entry.analysis_index] = entry.truth_index
    return result


def _unmatched(
    plan: CorrectionPlan,
    mapping: NoteMapping,
    truth_by_analysis: Mapping[int, int],
) -> list[dict[str, Any]]:
    """Every unpaired note and every analysis note without a target.

    A label mismatch appears once, with both indices. The mapping already
    lists its analysis note as unclaimed, so that copy is skipped.
    """
    entries: list[dict[str, Any]] = []
    listed: set[int] = set()
    for entry in mapping.entries:
        if entry.reason is None:
            continue
        entries.append(
            {
                "truth_index": entry.truth_index,
                "analysis_index": entry.analysis_index,
                "reason": entry.reason,
            }
        )
        if entry.analysis_index is not None:
            listed.add(entry.analysis_index)
    for index in mapping.unmatched_analysis:
        if index in listed:
            continue
        entries.append(
            {
                "truth_index": None,
                "analysis_index": index,
                "reason": "unmatched_analysis",
            }
        )
        listed.add(index)
    for shift in plan.shifts:
        if shift.status != "unmatched" or shift.index in listed:
            continue
        entries.append(
            {
                "truth_index": truth_by_analysis.get(shift.index),
                "analysis_index": shift.index,
                "reason": "unmatched_analysis",
            }
        )
        listed.add(shift.index)
    return entries


def _trial_document(trial: TrialCheck) -> dict[str, Any]:
    """One trial's verdict and per-note gaps, ready for JSON."""
    return {
        "pair": trial.pair,
        "ok": trial.ok,
        "level_spread_lu": _number(trial.level_spread_lu, 3),
        "max_peak_dbfs": _decibels(trial.max_peak_dbfs),
        "alignment_error_ms": _milliseconds(trial.alignment_error_s),
        "same_length": trial.same_length,
        "notes": [
            {
                "index": gap.index,
                "planned_cents": _cents(gap.planned_cents),
                "measured_cents": _cents(gap.measured_cents),
                "residual_cents": _cents(gap.residual_cents),
            }
            for gap in trial.notes
        ],
    }


def _number(value: float | None, digits: int) -> float | None:
    """A finite rounded JSON number; anything else is not measurable."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _cents(value: float | None) -> float | None:
    return _number(value, 3)


def _decibels(value: float | None) -> float | None:
    return _number(value, 2)


def _milliseconds(value: float | None) -> float | None:
    return None if value is None else _number(value * 1000.0, 2)


def write_json_document(document: dict[str, Any], path: Path) -> None:
    """Write one UTF-8 JSON document with a final newline and no NaN."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def sha256_file(path: Path) -> str:
    """The SHA-256 of one file, the fingerprint a study key carries."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mono_signal(signal: np.ndarray) -> np.ndarray:
    data = np.asarray(signal, dtype=np.float32)
    if data.ndim != 1:
        raise ValueError("the render reads one mono signal")
    if data.size == 0:
        raise ValueError("the render needs a non-empty signal")
    if not np.all(np.isfinite(data)):
        raise ValueError("the signal must be finite")
    return data


__all__ = [
    "ALIGNMENT_TOLERANCE_S",
    "ALL_VERSIONS",
    "CHECKS_FORMAT",
    "CORRECTION_VERSIONS",
    "CROSSFADE_S",
    "CorrectionVersion",
    "EMPTY_TRIAL_CENTS",
    "GAP_TOLERANCE_CENTS",
    "LEVEL_TOLERANCE_LU",
    "NoteGap",
    "PEAK_CEILING_DBFS",
    "PEAK_TOLERANCE_DB",
    "PLAN_FORMAT",
    "RenderArtifacts",
    "RenderMetadata",
    "RenderedVersion",
    "TARGET_LUFS",
    "TRIAL_PAIRS",
    "TrialCheck",
    "Version",
    "alignment_lag",
    "check_trials",
    "checks_document",
    "gap_tolerance",
    "integrated_lufs",
    "peak_dbfs",
    "plan_document",
    "render_take",
    "render_versions",
    "sha256_file",
    "variant_plans",
    "write_json_document",
    "write_render_artifacts",
    "write_versions",
]

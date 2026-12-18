"""Pitch detection: pYIN (offline) and block-wise YIN (real-time)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import cast

import librosa
import numba
import numpy as np
from scipy import stats

from .audio_io import GATE_RMS

FMIN = 65.0  # ~ C2
# C7, not C6: the old 1050 Hz ceiling sat EXACTLY on the sung C6 boundary —
# pYIN had no room above to lock a soprano's top notes and folded them an
# octave down (measured: a sung 84 read 72, a 79-88 line read 67-76 — the
# classic octave error, 2 corpus cases). One octave of headroom reads them
# and moves NOTHING below (chant.wav/demo.wav byte-identical, corpus 15/15
# unchanged). pYIN's octave-halving is still cleaned by clean_pitch's
# median filter; the piano guard (A0..C8) rejects anything stray.
FMAX = 2100.0  # ~ C7
# A "pitch" is only kept when the frame is actually PERIODIC: YIN's minimum
# of d'(tau) is the periodicity (0 = perfect period, 1 = noise). Measured on
# a low rumble (mic handling / desk thump): d'min 0.73-1.12 — YIN still
# returns an Hz, the note segmenter reads a fake low note. Any sung frame
# sits far below (measured 0.000-0.05; the old fallback rejected above 0.6,
# so 0.35 keeps a wide margin under it while killing the rumble).
MIN_PITCH_QUALITY = 0.35
# YIN's own frame gates inside `yin_pitch` (the JS port imports the SAME
# values from the generated `web/constants.js`, so both engines decide
# identically): a quieter frame is silence; d'(tau) is read against the dip
# threshold, and an argmin fallback above the reject threshold is noise.
YIN_SILENCE_PEAK = 1e-4  # frame peak below this: no pitch
YIN_EPS = 1e-12  # zero-guard for the running mean and the parabola denominator
YIN_DIP_MIN = 0.15  # first dip under this, not still descending, is the period
YIN_DIP_REJECT = 0.6  # argmin fallback above this is aperiodic
# Both pYIN and the reporting-only fine curve read this window at the analysis
# rate. The fine curve is the SAME frame grid, so its readings line up with
# pYIN's times without a second clock.
OFFLINE_FRAME_LENGTH = 2048
# A LOW RUMBLE (mic handling, desk thump — the fake low note at the start of
# a live take) carries no energy above ~400 Hz, while ANY voiced frame has
# harmonics and formants up there: the share of rms carried by the 500 Hz+
# band separates them by two orders of magnitude (measured: rumble 0.003,
# sung notes 0.41-0.61). The threshold sits at 0.03, not higher: a REAL
# take's quietest low notes dip to 0.034-0.049 of HF share (measured on
# chant.wav, 5 frames) — a floor of 0.05 erased one and shifted the tempo.
# The rumble, at 0.003, stays an order of magnitude under it.
# The gate's window is pYIN's own 2048-sample frame, centred on the frame:
# an end-of-file low note keeps its whole window (zero padding stands for the
# missing future), and a pure 110 Hz sine has no 500 Hz+ share at all.
HF_ENERGY_HZ = 500.0
HF_SHARE_MIN = 0.03
LOW_RUMBLE_MAX_HZ = 200.0  # the HF gate only judges LOW reads (G3 and below)

# The swallow-rescue sweep (the block-wise second reading). pYIN's 2048
# window (~93 ms) collapses through SHORT voiced bursts — a voiced
# consonant's note reads vprob 0.01 where the live engine's 23 ms window
# still sees the note (measured on the real takes: orphan attacks whose
# cleaned-curve gap holds NO voiced frame at all). Where the long-window
# curve is UNVOICED but the signal is above the absolute silence gate,
# the span is re-read at the live geometry (window 512, 23 ms at the
# production 22.05 kHz); sustained PERIODICITY there grafts voiced frames
# into the curve. Voice presence
# is answered by a curve (the short window's own reading), never by an
# attack rule — a silent/unvoiced burst has no sustained period and stays
# unvoiced (the consonant corpus pins that). The level gate is ABSOLUTE
# (the same bar the live path draws), not a relative floor (ADR 0003):
# a quiet voice is re-read like a loud one.
RESCUE_WINDOW = 512  # samples at 22.05 kHz: the live engine's short window
RESCUE_MIN_SPAN_S = 0.05  # a shorter unvoiced span is not a swallowed note
RESCUE_COVER = 0.6  # share of the ELIGIBLE short windows that must read a period
RESCUE_MAX_SPAN_S = 4.0  # longer spans are silence/breath passages: skip
# A swallowed note is a PLATEAU at the short window; a legato ramp is a
# MOVING reading (measured: the ramp's frames trace neighbour -> neighbour
# and grafting their median sprouted an intruder note between the two).
# The plateau test is ROBUST: a minority of octave-folded frames sits
# inside a real burst's edges (measured 2 of 8 at 73 Hz against a 220 Hz
# burst), so the share of readings within the band decides — a ramp's
# readings spread along the slide and fail it, a bimodal pair of notes
# fails it, one plateau with folded edges passes.
RESCUE_SPREAD_ST = 1.0  # "one plateau" band around the median (st)
RESCUE_INLIER_SHARE = 0.7  # share of readings that must sit in the band
RESCUE_BRIDGE_ST = 1.0  # "on a neighbour's plateau" tolerance (st)

# Where the rescue's time went, per reading: the seconds grafted by the
# LAST `track_pitch_offline` call and its measured cost. One reader (the
# profile script's stage table via `pitch_stage_cost`), one writer (the
# read itself, reset each time) — never a global accumulation.
_last_rescue: dict = {"seconds": 0.0, "cost_s": 0.0}


def pitch_stage_cost() -> dict:
    """The last reading's rescue facts: seconds grafted + wall-clock cost.

    `profile_analysis`'s stage table reads this to show the rescue as its
    own row — the sweep runs INSIDE the pitch stage, and a sub-stage cost
    must not be re-implemented (or re-timed) by a display adapter.
    """
    return dict(_last_rescue)


@dataclass
class PitchTrack:
    """Pitch curve: Hz + confidence per frame."""

    times: np.ndarray  # (n,) times in seconds (frame center)
    hz: np.ndarray  # (n,) frequency (NaN when unvoiced)
    # (n,) voicing evidence in [0, 1]: pYIN's probability where pYIN read
    # the frame, or the swallow rescue's measured short-window periodicity
    # mapped to the same scale (1 - d') where the short reading grafted it.
    confidence: np.ndarray
    # True where |df0/dt| exceeds the transition threshold (vibrato peaks
    # aside, these are portamento ramps and note hand-overs). None until
    # clean_pitch computes it: pitch estimation must read STABLE plateaus
    # only, never the ramp that leads into them.
    transition: np.ndarray | None = None
    # The same frames re-read by plain YIN, whose parabolic interpolation
    # resolves the period far below pYIN's 10-cent reporting bins. This is a
    # MEASUREMENT for the intonation report only: segmentation, labels and
    # the key snap read `hz`, never this curve.
    fine_hz: np.ndarray | None = None


def _rescue_swallowed_spans(
    y: np.ndarray, sr: int, hop: int, f0: np.ndarray, vprob: np.ndarray
) -> float:
    """Re-read unvoiced spans at the live geometry (22.05 kHz), IN PLACE on f0/vprob.

    pYIN's 2048 window reads vprob ~0.01 through a voiced burst whose note
    the live engine's 23 ms window sees — the measured deficit between the
    real takes' live path and the final reading. Each unvoiced span long
    enough to be a note (`RESCUE_MIN_SPAN_S`) and short enough not to be a
    rest passage (`RESCUE_MAX_SPAN_S`), where the signal stays above the
    ABSOLUTE silence gate, is re-read with the short window: where the
    short-window readings sustain their periodicity over `RESCUE_COVER` of
    the eligible windows, the curve inherits the plateau — voiced, each
    grafted frame carrying 1 − the best covering reading's measured d' as
    its confidence.
    A breath (noise, no sustained period) stays unvoiced; so does a true
    silence. Nothing is re-read where the long window already voiced the
    curve, and `clean_pitch`'s median still runs on the merged curve.

    Returns the seconds actually grafted (supported frames only) — the
    rescue's measured cost driver, where the take's time went.
    """
    rescued_s = 0.0
    # 1) the ABSENT spans of the long-window curve. Only NaN frames are
    # candidates: a voiced-but-low-confidence frame still carries pYIN's
    # reading (clean_pitch bridges it) — overwriting it re-dates note
    # boundaries and moved a real take's BPM by 5 % (measured). The
    # swallow shape is a note the long window read NOWHERE: f0 is NaN
    # across the whole span.
    unvoiced = np.isnan(f0)
    # Silence splits the candidate into independent islands before any vote.
    for i in np.flatnonzero(unvoiced):
        frame = y[i * hop : min(len(y), (i + 1) * hop)]
        if not len(frame) or np.sqrt(np.mean(frame.astype(np.float64) ** 2)) < GATE_RMS:
            unvoiced[i] = False
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(unvoiced):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(unvoiced)))
    # 2) re-read each span at the live geometry (a sliding 512-sample
    # short window at 22.05 kHz)
    for lo, hi in spans:
        # the ABSOLUTE silence gate (audio_io's, the live path's own bar):
        # below it nothing is re-read — a true silence stays a silence. The
        # graft covers only the span's AUDIBLE frames: a NaN span may run
        # into the surrounding true silence (a lone swallowed burst between
        # silences), and painting pitch over silence would be a fake note.
        frame_rms = np.zeros(hi - lo)
        for k, i in enumerate(range(lo, hi)):
            a = i * hop
            b = min(len(y), a + hop)
            if b > a:
                frame_rms[k] = float(np.sqrt(np.mean(y[a:b].astype(np.float64) ** 2)))
        audible = np.where(frame_rms >= GATE_RMS)[0]
        if len(audible) < 2:
            continue
        alo, ahi = lo + int(audible[0]), lo + int(audible[-1]) + 1
        span_s = (ahi - alo) * hop / sr
        if span_s < RESCUE_MIN_SPAN_S or span_s > RESCUE_MAX_SPAN_S:
            continue
        seg = y[alo * hop : min(len(y), ahi * hop)]
        rms = float(np.mean(frame_rms[audible[0] : audible[-1] + 1]))
        if rms < GATE_RMS:
            continue
        # coverage counts the sweep WINDOWS that CARRY signal: the share is
        # of the eligible windows, never of the span's silence
        covered = 0
        eligible = 0
        w = RESCUE_WINDOW
        pos = 0
        # (window start, pitch, d'): every accepted short reading keeps the
        # evidence it rests on, so the graft can carry a MEASURED confidence
        # and cover only the frames a periodic window actually sees.
        reads: list[tuple[int, float, float]] = []
        while pos + w <= len(seg):
            frame = seg[pos : pos + w]
            frms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
            if frms >= GATE_RMS:
                eligible += 1
                quality: dict = {}
                hz = yin_pitch(frame, sr, quality_out=quality)
                q = quality.get("quality", 1.0)
                if hz == hz and q <= MIN_PITCH_QUALITY:
                    covered += 1
                    reads.append((pos, hz, q))
            pos += w // 2
        if eligible < 2 or covered < RESCUE_COVER * eligible or not reads:
            continue
        # 3) the span must read as ONE PLATEAU, not a glide: most readings
        # sit in a one-semitone band around their median, and a ramp that
        # relays the two neighbouring plateaus is a legato transition, not
        # a swallowed note (grafting it sprouted an intruder between the
        # notes). Subharmonic folds (a reading 2x/3x/4x under another one)
        # are estimator artifacts at a burst's edges, dropped before the
        # vote — a ramp's readings spread along the slide and fail it.
        kept_reads = [
            (pos, hz, q)
            for pos, hz, q in reads
            if not any(1.97 <= g / hz <= 4.06 for _, g, _ in reads if g > hz)
        ]
        if len(kept_reads) < 3:
            continue
        read_midi = np.array([69.0 + 12.0 * np.log2(hz / 440.0) for _, hz, _ in kept_reads])
        median_m = float(np.median(read_midi))
        inlier = np.abs(read_midi - median_m) <= RESCUE_SPREAD_ST
        if float(inlier.mean()) < RESCUE_INLIER_SHARE:
            continue
        prev_hz = _neighbour_plateau(f0, vprob, lo, -1)
        next_hz = _neighbour_plateau(f0, vprob, hi, +1)
        if prev_hz is not None and next_hz is not None:
            inlier_m = read_midi[inlier]
            first_m, last_m = float(inlier_m[0]), float(inlier_m[-1])
            prev_m = 69.0 + 12.0 * np.log2(prev_hz / 440.0)
            next_m = 69.0 + 12.0 * np.log2(next_hz / 440.0)
            starts_on_prev = abs(first_m - prev_m) <= RESCUE_BRIDGE_ST
            ends_on_next = abs(last_m - next_m) <= RESCUE_BRIDGE_ST
            if starts_on_prev and ends_on_next and abs(prev_m - next_m) > RESCUE_SPREAD_ST:
                continue
        # 4) the span is a swallowed voiced note: graft the PLATEAU's short
        # reading in. Only frames a reading OF THE GRAFTED PLATEAU covers
        # receive the pitch: the coverage share is of the ELIGIBLE windows,
        # not of the frames, so the accepted span may still hold a breath/
        # noise tail. A breath with its own periodicity (a narrowband
        # formant) reads at another pitch; its frames are NOT supported by
        # the plateau and stay unvoiced — painting them would invent a note.
        # A frame's confidence is the best supporting reading's own d',
        # mapped monotonically (0 = perfect period -> 1.0;
        # MIN_PITCH_QUALITY -> 0.65), never a constant 1.0. A subharmonic
        # edge reading still proves the plateau's periodicity when its
        # unfolded pitch (×2/×3/×4) is inside the band; it supports the
        # frame but stays out of the PITCH VOTE.
        plateau_inliers = [
            (pos, q) for (pos, _hz, q), in_band in zip(kept_reads, inlier, strict=True) if in_band
        ]
        plateau_reads = list(plateau_inliers)
        first_pos = min(pos for pos, _q in plateau_inliers)
        last_pos = max(pos for pos, _q in plateau_inliers)
        kept_pos = {pos for pos, _hz, _q in kept_reads}
        for pos, hz, q in reads:
            if pos in kept_pos:
                continue
            # a subharmonic fold supports the plateau only at its EDGE: a
            # 110/73 Hz breath 0.10 s later is a pitch fold of 220, but it
            # is not local to the plateau and must not paint its frames.
            if not (first_pos - w < pos < last_pos + w):
                continue
            read_m = 69.0 + 12.0 * np.log2(hz / 440.0)
            if any(
                abs(read_m + 12.0 * np.log2(d) - median_m) <= RESCUE_SPREAD_ST for d in (2, 3, 4)
            ):
                plateau_reads.append((pos, q))
        support_q = np.full(ahi - alo, np.nan)
        for pos, q in plateau_reads:
            # the reading's window supports the frames whose CENTRE it
            # contains: a window that ends 3 ms into a breath frame must
            # not paint that frame (the old start-based span did).
            first = max(0, pos // hop - 1)
            last = min(ahi - alo - 1, (pos + w) // hop + 1)
            for k in range(first, last + 1):
                if pos <= k * hop + hop // 2 < pos + w:
                    if not np.isfinite(support_q[k]) or q < support_q[k]:
                        support_q[k] = q
        median_hz = 440.0 * 2.0 ** ((median_m - 69.0) / 12.0)
        grafted = 0
        for k, i in enumerate(range(alo, ahi)):
            q = support_q[k]
            if not np.isfinite(q):
                continue
            f0[i] = median_hz
            vprob[i] = float(np.clip(1.0 - q, 0.0, 1.0))
            grafted += 1
        rescued_s += grafted * hop / sr
    return rescued_s


def _neighbour_plateau(f0: np.ndarray, vprob: np.ndarray, edge: int, step: int) -> float | None:
    """The pitch plateau bordering a span on one side (median of ~100 ms).

    `edge` is the span's first (step=-1) or last (step=+1) frame index;
    None when that side has no voiced plateau (take start/end, or a
    neighbour that is itself unvoiced).
    """
    n = len(f0)
    window = 5  # ~100 ms of 20 ms frames
    if step < 0:
        lo, hi = max(0, edge - window), edge
    else:
        lo, hi = edge, min(n, edge + window)
    idx = [i for i in range(lo, hi) if f0[i] == f0[i] and vprob[i] >= MIN_PITCH_QUALITY]
    if not idx:
        return None
    return float(np.median([f0[i] for i in idx]))


_PYIN_FRAME_BATCH = 384


@numba.njit(cache=True)
def _pyin_observation_kernel(
    batch_yin,
    batch_shifts,
    sr,
    min_period,
    fmin,
    n_pitch_bins,
    bins_per_semitone,
    thresholds,
    beta_probs,
):
    """Construct librosa-compatible pYIN observations for a bounded frame batch."""
    n_periods, n_frames = batch_yin.shape
    observation = np.zeros((2 * n_pitch_bins, n_frames), dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=np.float64)
    boltzmann_factor = 1.0 - np.exp(-2.0)

    for frame in range(n_frames):
        trough_rows = np.empty(n_periods, dtype=np.int64)
        trough_count = 0
        for row in range(n_periods):
            if row == 0:
                is_trough = batch_yin[row, frame] < batch_yin[row + 1, frame]
            elif row == n_periods - 1:
                is_trough = batch_yin[row, frame] < batch_yin[row - 1, frame]
            else:
                is_trough = (
                    batch_yin[row, frame] < batch_yin[row - 1, frame]
                    and batch_yin[row, frame] <= batch_yin[row + 1, frame]
                )
            if is_trough:
                trough_rows[trough_count] = row
                trough_count += 1

        if trough_count == 0:
            for pitch_bin in range(n_pitch_bins, 2 * n_pitch_bins):
                observation[pitch_bin, frame] = 1.0 / n_pitch_bins
            continue

        trough_heights = np.empty(trough_count, dtype=np.float64)
        global_min = 0
        for i in range(trough_count):
            height = batch_yin[trough_rows[i], frame]
            trough_heights[i] = height
            if height < trough_heights[global_min]:
                global_min = i

        candidate_probs = np.zeros(trough_count, dtype=np.float64)
        for threshold_index in range(len(beta_probs)):
            threshold = thresholds[threshold_index + 1]
            under_threshold = 0
            for candidate in range(trough_count):
                if trough_heights[candidate] < threshold:
                    under_threshold += 1
            if under_threshold == 0:
                continue

            normalizer = 1.0 - np.exp(-2.0 * under_threshold)
            rank = 0
            for candidate in range(trough_count):
                if trough_heights[candidate] < threshold:
                    prior = boltzmann_factor * np.exp(-2.0 * rank) / normalizer
                    candidate_probs[candidate] += prior * beta_probs[threshold_index]
                    rank += 1

        thresholds_without_trough = 0
        for threshold_index in range(len(beta_probs)):
            if trough_heights[global_min] >= thresholds[threshold_index + 1]:
                thresholds_without_trough += 1
        fallback_mass = 0.0
        for threshold_index in range(thresholds_without_trough):
            fallback_mass += beta_probs[threshold_index]
        candidate_probs[global_min] += 0.01 * fallback_mass

        for candidate in range(trough_count):
            probability = candidate_probs[candidate]
            if probability <= 0.0:
                continue
            period_row = trough_rows[candidate]
            period = min_period + period_row + batch_shifts[period_row, frame]
            frequency = sr / period
            pitch_bin = int(np.floor(12.0 * bins_per_semitone * np.log2(frequency / fmin) + 0.5))
            pitch_bin = min(n_pitch_bins, max(0, pitch_bin))
            observation[pitch_bin, frame] = probability

        total = 0.0
        for pitch_bin in range(n_pitch_bins):
            total += observation[pitch_bin, frame]
        total = min(1.0, total)
        voiced[frame] = total
        unvoiced_probability = (1.0 - total) / n_pitch_bins
        for pitch_bin in range(n_pitch_bins, 2 * n_pitch_bins):
            observation[pitch_bin, frame] = unvoiced_probability

    return observation, voiced


def _padded_offline_signal(y: np.ndarray) -> np.ndarray:
    """The offline frame grid's zero-padded signal, centred on each frame.

    Frame i starts at padded[i * hop]: with half-window zero padding, its
    CENTRE is sample i * hop of the original signal, which is the time
    `librosa.times_like` reports. pYIN, the fine curve and the low-rumble HF
    guard all read this one timeline, so no window can measure a different
    moment than the frame it judges.
    """
    half = OFFLINE_FRAME_LENGTH // 2
    return np.pad(y, (half, half), mode="constant")


def _offline_frames(padded: np.ndarray, hop: int) -> np.ndarray:
    """The shared 2048-sample frame matrix over `_padded_offline_signal`."""
    return librosa.util.frame(padded, frame_length=OFFLINE_FRAME_LENGTH, hop_length=hop)


def _pyin_batched(
    y: np.ndarray,
    sr: int,
    hop: int,
    *,
    batch_size: int = _PYIN_FRAME_BATCH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pYIN's candidate and Viterbi stages, with candidate frames built in batches.

    librosa.pyin calls its threshold-probability helper once per frame via
    np.vectorize; that Python dispatch dominated finalization on takes of
    ordinary length. This is the same pYIN candidate distribution in bounded
    frame batches, followed by the same transition matrix and Viterbi decoder.
    `tests/test_pitch.py` compares all three returned tracks to librosa.pyin.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    frame_length = OFFLINE_FRAME_LENGTH
    min_period = int(np.floor(sr / FMAX))
    max_period = min(int(np.ceil(sr / FMIN)), frame_length - 1)
    padded = _padded_offline_signal(y)
    frames = _offline_frames(padded, hop)
    librosa.util.valid_audio(y)
    from librosa import sequence
    from librosa.core.pitch import (
        _cumulative_mean_normalized_difference,
        _parabolic_interpolation,
    )

    yin = _cumulative_mean_normalized_difference(frames, min_period, max_period)
    shifts = _parabolic_interpolation(yin)
    n_thresholds = 100
    thresholds = np.linspace(0.0, 1.0, n_thresholds + 1)
    beta_probs = np.diff(stats.beta.cdf(thresholds, 2, 18))
    bins_per_semitone = 10
    n_pitch_bins = int(np.floor(12 * bins_per_semitone * np.log2(FMAX / FMIN))) + 1
    observation_probs = np.zeros((2 * n_pitch_bins, yin.shape[1]), dtype=np.float64)
    voiced_prob = np.zeros(yin.shape[1], dtype=np.float64)

    for first in range(0, yin.shape[1], batch_size):
        last = min(yin.shape[1], first + batch_size)
        batch_yin = yin[:, first:last]
        batch_shifts = shifts[:, first:last]
        batch_observations, batch_voiced = _pyin_observation_kernel(
            batch_yin,
            batch_shifts,
            sr,
            min_period,
            FMIN,
            n_pitch_bins,
            bins_per_semitone,
            thresholds,
            beta_probs,
        )
        observation_probs[:, first:last] = batch_observations
        voiced_prob[first:last] = batch_voiced

    max_semitones_per_frame = round(35.92 * 12 * hop / sr)
    transition_width = max_semitones_per_frame * bins_per_semitone + 1
    transition = sequence.transition_local(
        n_pitch_bins, transition_width, window="triangle", wrap=False
    )
    transition = np.kron(sequence.transition_loop(2, 0.99), transition)
    initial = np.ones(2 * n_pitch_bins) / (2 * n_pitch_bins)
    states = sequence.viterbi(
        observation_probs[np.newaxis, :, :],
        transition,
        p_init=initial,
        transition_min_prob=1e-4,
    )[0]
    frequencies = FMIN * 2 ** (np.arange(n_pitch_bins) / (12 * bins_per_semitone))
    f0 = frequencies[states % n_pitch_bins]
    voiced_flag = states < n_pitch_bins
    f0[~voiced_flag] = np.nan
    return f0, voiced_flag, voiced_prob


def track_pitch_offline(y: np.ndarray, sr: int, frame_ms: float = 20.0) -> PitchTrack:
    """Run final pYIN, restore swallowed voiced spans, and reject low rumble."""
    hop = max(64, int(sr * frame_ms / 1000))
    f0, _voiced_flag, vprob = _pyin_batched(y, sr, hop)
    started = time.perf_counter()
    grafted_s = _rescue_swallowed_spans(y, sr, hop, f0, vprob)
    _last_rescue["seconds"] = float(grafted_s)
    _last_rescue["cost_s"] = time.perf_counter() - started

    gate = vprob >= MIN_PITCH_QUALITY
    from scipy.ndimage import maximum_filter1d

    # A confident frame keeps its seven-frame neighbourhood: pYIN confidence
    # collapses on short notes and through legato ramps, while rumble has no
    # confident frame to propagate.
    any_good = maximum_filter1d(gate, size=7)
    f0 = np.where(any_good, f0, np.nan)

    # Low rumble is band-limited, unlike voiced notes. Apply the HF check only
    # to low reads; a pure-sine test tone above the boundary is valid evidence.
    # The window is the SAME 2048-sample frame pYIN read, centred on the frame
    # by `_offline_frames`, so an end-of-file low note is measured on the
    # samples that produced its pitch instead of a truncated tail. Every
    # FINITE low read is checked, including a frame kept by a confident
    # neighbour but below the confident gate: that neighbour rule exists to
    # bridge short notes, not to let a low rumble through unchecked.
    from scipy.signal import butter, filtfilt

    # `output="ba"` is the numpy-array form this filter needs; the cast
    # states that choice because scipy's stub still offers the SOS tuple
    # and a `None` path, so the two-name unpack reads as ambiguous.
    coeffs = cast(
        "tuple[np.ndarray, np.ndarray]",
        butter(4, HF_ENERGY_HZ / (sr / 2), "high", output="ba"),
    )
    bh, ah = coeffs
    padded = _padded_offline_signal(y)
    padded = np.asarray(padded, dtype=np.float64)
    hf = filtfilt(bh, ah, padded)
    for i, frequency in enumerate(f0):
        if not np.isfinite(frequency) or frequency >= LOW_RUMBLE_MAX_HZ:
            continue
        start = i * hop
        frame = padded[start : start + OFFLINE_FRAME_LENGTH]
        total_rms = float(np.sqrt(np.mean(frame**2)))
        high_rms = float(np.sqrt(np.mean(hf[start : start + OFFLINE_FRAME_LENGTH] ** 2)))
        if high_rms < HF_SHARE_MIN * max(total_rms, 1e-9):
            f0[i] = np.nan

    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    confidence = np.where(np.isnan(f0), 0.0, vprob)
    return PitchTrack(
        times=np.asarray(times, dtype=float),
        hz=np.asarray(f0, dtype=float),
        confidence=np.asarray(confidence, dtype=float),
        fine_hz=_fine_pitch_curve(y, sr, hop, len(f0)),
    )


def _fine_pitch_curve(y: np.ndarray, sr: int, hop: int, n_frames: int) -> np.ndarray:
    """YIN's interpolated pitch on pYIN's own frames, for reporting only.

    pYIN reports one pitch per 10-cent bin; its candidate curve cannot resolve
    an intonation report finer than that grid. `yin_pitch` already refines the
    chosen lag with a parabola, so the same 2048-sample frames re-read by YIN
    give a continuous reading without moving a single frame. The frame matrix
    is rebuilt here, with the same padding and hop as `_pyin_batched`, so
    `fine_hz[i]` describes the same moment as `times[i]`.

    NaN frames stay NaN. These values are never fed back into segmentation or
    labels; `notes._plateau_fine_pitch` reads them on a note's stable plateau.
    """
    padded = _padded_offline_signal(y)
    frames = _offline_frames(padded, hop)
    n = min(n_frames, frames.shape[1])
    out = np.full(n_frames, np.nan, dtype=float)
    out[:n], _quality = _yin_frames(frames[:, :n], sr)
    return out


class YinBlock:
    """Incremental YIN estimator with a clock that survives buffer trims.

    `long_window` + `low_hz` enable the live low-pitch re-read: when the
    short frame reads a finite pitch below `low_hz`, the same frame ending
    is measured again over the last `long_window` samples. The long read
    ends at the short frame's end, so it uses only past samples: frame
    times, the hop and the display latency do not move. A low frame at the
    very start of a stream falls back to the short window until one full
    long window exists.
    """

    def __init__(
        self,
        sr: int,
        window: int = 1024,
        hop: int = 256,
        long_window: int | None = None,
        low_hz: float | None = None,
    ):
        self.sr = sr
        self.window = window
        self.hop = hop
        self.long_window = int(long_window) if long_window and long_window > window else None
        self.low_hz = float(low_hz) if low_hz is not None else None
        self.buffer = np.zeros(0, dtype=np.float32)
        self.pos = 0
        self.offset = 0
        self._prev_periodic = False

    def push(self, block: np.ndarray) -> list[tuple[float, float]]:
        """Push a sample block and return newly available absolute-time pitches."""
        return [(t, hz) for t, hz, _quality in self.push_with_quality(block)]

    def push_with_quality(self, block: np.ndarray) -> list[tuple[float, float, float]]:
        """Same frames, WITH YIN's own periodicity score (0 = perfect period).

        The score is the evidence a live note rests on: without it every note
        carries the same certainty (`LiveNote.confidence` is a default). It
        never gates a frame — `push` keeps its own contract and every decision
        still reads the pitch alone.
        """
        self.buffer = np.concatenate([self.buffer, np.asarray(block, dtype=np.float32)])
        out: list[tuple[float, float, float]] = []
        while self.pos + self.window <= len(self.buffer):
            frame = self.buffer[self.pos : self.pos + self.window]
            t = (self.offset + self.pos + self.window / 2) / self.sr
            quality: dict[str, float] = {}
            hz = yin_pitch(frame, self.sr, quality_out=quality)
            if (
                self.long_window is not None
                and self.low_hz is not None
                and np.isfinite(hz)
                and hz < self.low_hz
            ):
                start = self.pos + self.window - self.long_window
                if start >= 0:
                    long_quality: dict[str, float] = {}
                    long_hz = yin_pitch(
                        self.buffer[start : self.pos + self.window],
                        self.sr,
                        quality_out=long_quality,
                    )
                    if np.isfinite(long_hz):
                        hz = long_hz
                        quality = long_quality
            periodic = np.isfinite(hz) and quality.get("quality", 1.0) <= MIN_PITCH_QUALITY
            if np.isfinite(hz) and not (periodic or self._prev_periodic):
                hz = float("nan")
            self._prev_periodic = bool(periodic)
            out.append((t, hz, float(quality.get("quality", 1.0))))
            self.pos += self.hop

        # The overlap remains in the buffer, but its sample origin moves too.
        keep = max(self.window, (self.long_window or self.window) - self.window)
        cut = max(0, self.pos - keep)
        if cut:
            self.buffer = self.buffer[cut:]
            self.pos -= cut
            self.offset += cut
        return out


def yin_pitch(
    frame: np.ndarray,
    sr: int,
    fmin: float = FMIN,
    fmax: float = FMAX,
    quality_out: dict | None = None,
) -> float:
    """Estimate one frame's pitch; optionally return YIN's periodicity score."""
    x = np.asarray(frame, dtype=np.float64)
    if np.max(np.abs(x)) < YIN_SILENCE_PEAK:
        return float("nan")
    width = len(x)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(width - 1, int(sr / fmin))
    if tau_max <= tau_min:
        return float("nan")

    # d(tau) = A + B - 2R. Prefix sums produce A/B for all lags, and one
    # FFT autocorrelation supplies R without a Python dispatch per period.
    power = x * x
    cumulative = np.concatenate(([0.0], np.cumsum(power)))
    total = cumulative[width]
    fft_size = 1
    while fft_size < 2 * width:
        fft_size <<= 1
    spectrum = np.fft.rfft(x, fft_size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum), fft_size)[:width]
    taus = np.arange(1, tau_max + 1)
    difference = np.empty(tau_max + 1)
    difference[0] = 0.0
    difference[1:] = (
        cumulative[width - taus] + (total - cumulative[taus]) - 2.0 * correlation[taus]
    ) / (width - taus)
    running_mean = np.cumsum(difference[1:]) / taus
    d_prime = difference[1:] / np.where(running_mean == 0.0, YIN_EPS, running_mean)

    best = None
    for index in range(tau_min - 1, tau_max - 1):
        if d_prime[index] < YIN_DIP_MIN:
            if index + 1 < len(d_prime) and d_prime[index] > d_prime[index + 1]:
                continue
            best = index
            break
    if best is None:
        region = d_prime[tau_min - 1 : tau_max]
        if not len(region):
            return float("nan")
        best = tau_min - 1 + int(np.argmin(region))
        if d_prime[best] > YIN_DIP_REJECT:
            return float("nan")
    if quality_out is not None:
        quality_out["quality"] = float(d_prime[best])

    tau = best + 1
    if 0 < best < len(d_prime) - 1:
        left, middle, right = d_prime[best - 1], d_prime[best], d_prime[best + 1]
        denominator = 2.0 * (left + right - 2.0 * middle)
        if abs(denominator) > YIN_EPS:
            tau += (left - right) / denominator
    return float(sr / tau)


def _yin_frames(
    frames: np.ndarray,
    sr: int,
    fmin: float = FMIN,
    fmax: float = FMAX,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """`yin_pitch` over a stack of frames (width, n_frames), in bounded batches.

    The offline fine curve and the attack voicing context read YIN on a fixed
    frame grid: one Python dispatch per frame dominated the pitch stage. This
    applies the same closed-form d'(tau), the same thresholds and the same
    parabolic interpolation to every column; `tests/test_pitch.py` pins the
    two readings equal, NaN included. Returns (hz, quality), both NaN where
    `yin_pitch` reads NaN. Batching bounds the temporary arrays' memory on
    long takes.
    """
    x = np.asarray(frames)
    width, n = x.shape
    hz = np.full(n, np.nan)
    quality = np.full(n, np.nan)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(width - 1, int(sr / fmin))
    if tau_max <= tau_min or n == 0:
        return hz, quality
    fft_size = 1
    while fft_size < 2 * width:
        fft_size <<= 1
    taus = np.arange(1, tau_max + 1)
    lo = tau_min - 1

    for first in range(0, n, batch_size):
        last = min(n, first + batch_size)
        xa = np.asarray(x[:, first:last], dtype=np.float64)
        active = np.max(np.abs(xa), axis=0) >= YIN_SILENCE_PEAK
        if not active.any():
            continue
        xa = xa[:, active]
        power = xa * xa
        cumulative = np.empty((width + 1, xa.shape[1]))
        cumulative[0] = 0.0
        np.cumsum(power, axis=0, out=cumulative[1:])
        total = cumulative[width]
        spectrum = np.fft.rfft(xa, fft_size, axis=0)
        correlation = np.fft.irfft(spectrum * np.conj(spectrum), fft_size, axis=0)[:width]
        difference = np.empty((tau_max + 1, xa.shape[1]))
        difference[0] = 0.0
        difference[1:] = (
            cumulative[width - taus] + (total - cumulative[taus]) - 2.0 * correlation[taus]
        ) / (width - taus)[:, None]
        running_mean = np.cumsum(difference[1:], axis=0) / taus[:, None]
        d_prime = difference[1:] / np.where(running_mean == 0.0, YIN_EPS, running_mean)

        # the scalar loop's first dip under the threshold, not still descending
        candidates = d_prime[lo:-1]
        descending = candidates > d_prime[lo + 1 :]
        hit = (candidates < YIN_DIP_MIN) & ~descending
        has_hit = hit.any(axis=0)
        best = np.where(
            has_hit,
            lo + np.argmax(hit, axis=0),
            lo + np.argmin(d_prime[lo:], axis=0),
        )
        columns = np.arange(xa.shape[1])
        best_quality = d_prime[best, columns]
        rejected = ~has_hit & (best_quality > YIN_DIP_REJECT)
        kept = ~rejected
        kept_columns = columns[kept]
        found = first + np.flatnonzero(active)
        quality[found[kept]] = best_quality[kept]

        b = best[kept]
        c = kept_columns
        left = d_prime[np.maximum(b - 1, 0), c]
        middle = d_prime[b, c]
        right = d_prime[np.minimum(b + 1, tau_max - 1), c]
        denominator = 2.0 * (left + right - 2.0 * middle)
        interpolates = (b < tau_max - 1) & (np.abs(denominator) > YIN_EPS)
        shift = np.where(
            interpolates,
            (left - right) / np.where(interpolates, denominator, 1.0),
            0.0,
        )
        hz[found[kept]] = sr / (b + 1.0 + shift)
    return hz, quality

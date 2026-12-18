"""The live low-pitch re-read: a 23 ms read, then 46 ms when the candidate is low.

The short window is what keeps fast quavers separate, but at C2 it holds only
~1.5 periods and YIN rides the noise by more than a semitone. A finite
candidate below 100 Hz is re-read over two short windows ending at the SAME
frame end; these tests pin the pitch gain at every capture rate, the unchanged
frame clock and the unchanged high-band frames.
"""

import numpy as np
import pytest

import v2m.core.pitch as pitch_module
from v2m.core.liveseg import (
    HOP_MS,
    LOW_PITCH_HZ,
    LOW_PITCH_WINDOW_MS,
    WINDOW_MS,
    LivePitchStream,
)
from v2m.core.pitch import YinBlock

C2_HZ = 65.406
CAPTURE_RATES = (22_050, 44_100, 48_000)
NOISE = 0.10


def _noisy_bass(
    sr: int, hz: float = C2_HZ, seconds: float = 1.6, seed: int = 0, noise: float = NOISE
) -> np.ndarray:
    """A harmonic C2 at 0.3 peak with 10 % of that peak as white noise."""
    samples = int(round(seconds * sr))
    phase = 2.0 * np.pi * hz * np.arange(samples) / sr
    voice = sum(np.sin(k * phase) / k**1.4 for k in range(1, max(8, int(4000 / hz)) + 1))
    voice = voice / np.max(np.abs(voice)) * 0.3
    rng = np.random.default_rng(seed)
    signal = voice + noise * 0.3 * rng.standard_normal(samples)
    return signal.astype(np.float32)


def _yin(sr: int, adaptive: bool) -> YinBlock:
    window = max(64, round(sr * WINDOW_MS / 1000))
    hop = max(64, round(sr * HOP_MS / 1000))
    if not adaptive:
        return YinBlock(sr, window=window, hop=hop)
    return YinBlock(
        sr,
        window=window,
        hop=hop,
        long_window=max(64, round(sr * LOW_PITCH_WINDOW_MS / 1000)),
        low_hz=LOW_PITCH_HZ,
    )


def _frames(
    sr: int, *, adaptive: bool, block: int = 1024, seconds: float = 1.6, hz: float = C2_HZ
) -> list[tuple[int, float, float, float]]:
    """(samples fed when emitted, frame time, hz, quality) for every frame."""
    signal = _noisy_bass(sr, hz=hz, seconds=seconds)
    yin = _yin(sr, adaptive)
    out: list[tuple[int, float, float, float]] = []
    for start in range(0, len(signal) - block + 1, block):
        emitted = yin.push_with_quality(signal[start : start + block])
        for t, hz, quality in emitted:
            out.append((start + block, t, hz, quality))
    return out


def _cents(frames: list[tuple[int, float, float, float]], ref_hz: float = C2_HZ) -> np.ndarray:
    return np.array([1200.0 * np.log2(hz / ref_hz) for _, _, hz, _ in frames if np.isfinite(hz)])


@pytest.mark.parametrize("sr", CAPTURE_RATES)
def test_the_low_re_read_fixes_a_noisy_bass_at_every_capture_rate(sr: int) -> None:
    short = _frames(sr, adaptive=False)
    long = _frames(sr, adaptive=True)

    # The re-read is past-only: every frame keeps its time and its position
    # in the feed, so the hop and the display latency do not move.
    assert [frame[:2] for frame in short] == [frame[:2] for frame in long]
    assert len(short) == len(long)

    short_cents = _cents(short)
    long_cents = _cents(long)
    assert len(short_cents) == len(long_cents) > 100
    # A 23 ms frame at C2 reads far more than 50 cents off on 20-40 % of the
    # frames; two short windows bring every frame inside 50 cents.
    assert np.mean(np.abs(short_cents) >= 50.0) > 0.20
    assert np.mean(np.abs(long_cents) >= 50.0) < 0.02
    assert np.median(np.abs(long_cents)) < 10.0
    assert np.median(np.abs(short_cents)) > np.median(np.abs(long_cents)) + 1.0


@pytest.mark.parametrize("sr", CAPTURE_RATES)
def test_the_low_re_read_emits_at_the_same_moment(sr: int) -> None:
    short = _frames(sr, adaptive=False, block=64, seconds=0.5)
    long = _frames(sr, adaptive=True, block=64, seconds=0.5)
    assert short and long
    assert [frame[:2] for frame in short] == [frame[:2] for frame in long]
    # The first frame waits for one short window in both paths; the 46 ms
    # read looks backward from that same end and adds no block of latency.
    assert short[0][0] == long[0][0]
    assert short[0][0] / sr < 0.03


def test_a_frame_above_the_low_band_is_untouched() -> None:
    sr = 48_000
    signal = np.sin(2.0 * np.pi * 440.0 * np.arange(sr) / sr).astype(np.float32)
    short_yin = _yin(sr, adaptive=False)
    long_yin = _yin(sr, adaptive=True)
    short = short_yin.push_with_quality(signal)
    long = long_yin.push_with_quality(signal)
    assert len(short) == len(long) > 10
    for (short_t, short_hz, short_q), (long_t, long_hz, long_q) in zip(short, long, strict=True):
        assert short_t == long_t
        assert short_hz == long_hz
        assert short_q == long_q


def test_the_long_read_ends_on_the_short_frames_last_sample(monkeypatch) -> None:
    """The re-read must consume the short frame's own end, never a later one."""
    sr = 48_000
    window = max(64, round(sr * WINDOW_MS / 1000))
    long_window = max(64, round(sr * LOW_PITCH_WINDOW_MS / 1000))
    calls: list[tuple[int, np.ndarray]] = []
    real = pitch_module.yin_pitch

    def record(frame, sample_rate, quality_out=None):
        result = real(frame, sample_rate, quality_out=quality_out)
        calls.append((len(frame), np.array(frame, copy=True)))
        return result

    monkeypatch.setattr(pitch_module, "yin_pitch", record)
    yin = _yin(sr, adaptive=True)
    signal = _noisy_bass(sr, seconds=1.0)
    yin.push_with_quality(signal)

    long_reads = [index for index, (length, _) in enumerate(calls) if length == long_window]
    assert long_reads, "the low branch never ran"
    for index in long_reads:
        short_length, _ = calls[index - 1]
        long_length, long_frame = calls[index]
        assert short_length == window
        assert long_length == long_window
        # The whole long frame is the input suffix ending at the short frame's
        # last sample: a later end or a leading zero-pad would differ here.
        short_index = sum(1 for length, _ in calls[:index] if length == window) - 1
        start = short_index * yin.hop + window - long_window
        assert np.array_equal(long_frame, signal[start : start + long_window])


def test_the_first_low_frame_has_no_long_history(monkeypatch) -> None:
    sr = 48_000
    window = max(64, round(sr * WINDOW_MS / 1000))
    calls: list[int] = []
    real = pitch_module.yin_pitch

    def record(frame, sample_rate, quality_out=None):
        calls.append(len(frame))
        return real(frame, sample_rate, quality_out=quality_out)

    monkeypatch.setattr(pitch_module, "yin_pitch", record)
    yin = _yin(sr, adaptive=True)
    frames = yin.push_with_quality(_noisy_bass(sr, seconds=window / sr)[:window])
    assert len(frames) == 1
    _, hz, _ = frames[0]
    assert np.isfinite(hz) and hz < LOW_PITCH_HZ
    assert calls == [window], "the first frame must wait for a full long window"


def test_a_nan_long_read_keeps_the_short_reading(monkeypatch) -> None:
    sr = 48_000
    long_window = max(64, round(sr * LOW_PITCH_WINDOW_MS / 1000))
    long_calls = 0
    real = pitch_module.yin_pitch

    def reject_long(frame, sample_rate, quality_out=None):
        nonlocal long_calls
        if len(frame) == long_window:
            long_calls += 1
            if quality_out is not None:
                quality_out["quality"] = float("nan")
            return float("nan")
        return real(frame, sample_rate, quality_out=quality_out)

    monkeypatch.setattr(pitch_module, "yin_pitch", reject_long)
    short = _frames(sr, adaptive=False, seconds=1.0)
    long = _frames(sr, adaptive=True, seconds=1.0)

    assert long_calls, "the low branch never ran"
    assert [frame[1:] for frame in long] == [frame[1:] for frame in short]


@pytest.mark.parametrize("hz", (73.42, 82.41, 98.0))
def test_the_re_read_holds_across_the_low_band(hz: float) -> None:
    sr = 48_000
    short_cents = _cents(_frames(sr, adaptive=False, hz=hz), hz)
    long_cents = _cents(_frames(sr, adaptive=True, hz=hz), hz)
    assert len(short_cents) == len(long_cents) > 100
    assert np.median(np.abs(long_cents)) < 2.0
    assert np.median(np.abs(long_cents)) < np.median(np.abs(short_cents))
    assert np.mean(np.abs(long_cents) >= 50.0) <= np.mean(np.abs(short_cents) >= 50.0)


def test_the_low_window_is_46_ms_and_the_band_starts_at_100_hz() -> None:
    assert LOW_PITCH_HZ == pytest.approx(100.0)
    assert LOW_PITCH_WINDOW_MS == pytest.approx(2.0 * WINDOW_MS)
    for sr in CAPTURE_RATES:
        stream = LivePitchStream(sr, gate_rms=0.0)
        assert stream.long_window == max(64, round(sr * LOW_PITCH_WINDOW_MS / 1000))
        assert stream.long_window / sr == pytest.approx(0.04644, abs=1e-4)


@pytest.mark.parametrize("sr", CAPTURE_RATES)
def test_a_noisy_bass_note_is_heard_whole_without_extra_latency(sr: int) -> None:
    signal = _noisy_bass(sr, seconds=2.0)
    stream = LivePitchStream(sr, gate_rms=0.008)
    for start in range(0, len(signal) - 1024, 1024):
        stream.feed(signal[start : start + 1024], (start + 1024) / sr)
    stream.seg.flush(len(signal) / sr)

    assert [note.midi for note in stream.seg.notes] == [36]
    note = stream.seg.notes[0]
    assert note.start <= 0.03
    assert note.end >= 1.80


@pytest.mark.parametrize("sr", (44_100, 48_000))
def test_the_short_read_alone_does_not_keep_that_bass(sr: int) -> None:
    """The documented 44.1/48 kHz failure is measured, not only asserted in prose."""
    signal = _noisy_bass(sr, seconds=2.0)
    stream = LivePitchStream(sr, gate_rms=0.008)
    stream.long_window = stream.window
    for start in range(0, len(signal) - 1024, 1024):
        stream.feed(signal[start : start + 1024], (start + 1024) / sr)
    stream.seg.flush(len(signal) / sr)
    assert stream.seg.notes == []


def test_a_steady_48k_bass_is_one_note_even_without_the_long_read() -> None:
    """The weak-frame slice crosses a 48 kHz block boundary, not the pitch.

    A 1115-sample frame starts before the 1024-sample block it is emitted
    from; reading its hop slice from the current block alone clamped to a few
    edge samples and split a steady note into five. Short-only isolates that
    history fix from the low-pitch re-read this file otherwise measures.
    """
    sr = 48_000
    signal = _noisy_bass(sr, seconds=2.0, noise=0.02)
    stream = LivePitchStream(sr, gate_rms=0.008)
    stream.long_window = stream.window
    for start in range(0, len(signal) - 1024, 1024):
        stream.feed(signal[start : start + 1024], (start + 1024) / sr)
    stream.seg.flush(len(signal) / sr)

    assert [note.midi for note in stream.seg.notes] == [36]
    assert stream.seg.notes[0].end >= 1.80

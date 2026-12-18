"""onsets.py tests: offline and streaming attacks.

What these tests pin are the two measured errors: the detector counted 19
"attacks" on a single held note with vibrato (vibrato moves the
harmonics, hence the flux), and a level-only detector found nothing at
all on a legato line (the amplitude does not move from note to note).
"""

import numpy as np
import pytest
from conftest import SR
from voicetruth import SungNote, add_consonant, sequence, synthesize

from v2m.core.onsets import AttackTracker, detect_attacks

CONSONANT = 0.05
BLOCK = 1024


def _held(midi: int = 57, **kw) -> np.ndarray:
    """A 2 s held note, sung from 0.2 s."""
    return synthesize([SungNote(midi, 0.2, 1.8)], **kw)


def _stream_attacks(y: np.ndarray, sr: int = SR, block: int = BLOCK) -> list[float]:
    """Runs the signal through the real-time tracker (as the GUI does)."""
    tracker = AttackTracker()
    out: list[float] = []
    for i in range(0, len(y) - block, block):
        t = (i + block) / sr
        if tracker.push(t, y[i : i + block]):
            out.append(round(t, 3))
    return out


# --------------------------------------------------------------------------- #
# Offline
# --------------------------------------------------------------------------- #


def test_a_held_note_with_vibrato_gives_one_attack():
    """One attack per note: a vibrato cycle is not an attack (19 attacks
    on the held-with-vibrato signal would be one per cycle)."""
    attacks = detect_attacks(_held(vibrato_st=0.4, consonant_s=CONSONANT), SR)
    assert len(attacks) == 1
    assert attacks.times[0] == pytest.approx(0.2, abs=0.08)


def test_a_held_note_without_consonant_still_has_its_onset():
    attacks = detect_attacks(_held(), SR)
    assert len(attacks) == 1
    assert attacks.near(0.2, 0.08) is not None


def test_every_sung_onset_gets_an_attack():
    truth = sequence([60, 62, 64, 65, 67, 72], dur_s=0.6, start_s=0.2)
    y = synthesize(truth, glide_s=0.09, consonant_s=CONSONANT)
    attacks = detect_attacks(y, SR)
    for note in truth:
        assert attacks.near(note.start_s, 0.10) is not None


def test_no_attack_falls_inside_a_sung_note():
    """A false positive INSIDE a note is what manufactures micro-notes."""
    truth = sequence([60, 62, 64, 65, 67, 72], dur_s=0.6, start_s=0.2)
    y = synthesize(truth, glide_s=0.09, consonant_s=CONSONANT, vibrato_st=0.3)
    attacks = detect_attacks(y, SR)
    inside = [
        t for t in attacks.times if any(n.start_s + 0.10 < t < n.start_s + n.dur_s for n in truth)
    ]
    assert inside == []


def test_silence_has_no_attack():
    assert len(detect_attacks(np.zeros(SR, dtype=np.float32), SR)) == 0


@pytest.mark.parametrize("seed", [0, 4, 9])
def test_distant_noise_preserves_soft_consonants_on_a_continuous_voice(seed):
    """A non-vocal event cannot suppress articulations inside a voiced phrase."""
    from v2m.core.notes import interpret
    from v2m.core.observation import VoiceObservation

    voice = synthesize([SungNote(60, 0.1, 1.6)], consonant_s=0)
    targets = (0.6, 1.0, 1.4)
    for t in targets:
        add_consonant(voice, t, amp=0.05, seed=seed)
    size = int(0.04 * SR)
    noise = np.random.default_rng(seed).normal(0, 0.8, size) * np.hanning(size)
    signal = np.concatenate([voice, np.zeros(SR), noise, np.zeros(SR)])

    attacks = detect_attacks(signal, SR)
    for target in targets:
        assert attacks.near(target, 0.08) is not None
    notes = interpret(VoiceObservation.from_signal(signal, SR))
    assert [note.midi for note in notes] == [60] * 4
    assert [note.start for note in notes[1:]] == pytest.approx(targets, abs=0.12)


def test_the_attack_context_reads_yin_only_on_the_flank_frames(monkeypatch):
    """The context reads YIN on the frames its flanks cover, and nowhere else.

    The per-frame scalar YIN over the whole take is the reference result;
    the context must match it while asking `_yin_frames` for the flank frames
    alone (on chant.wav the flanks cover 36.8 % of the 5 ms grid).
    """
    from v2m.core import onsets, pitch

    truth = sequence([60, 62, 64, 65], dur_s=0.5, start_s=0.2)
    y = np.asarray(synthesize(truth, consonant_s=CONSONANT), dtype=np.float64)
    duration = len(y) / SR
    times = np.array([0.03, 0.2, 0.72, 1.25, duration - 0.05])

    width = max(4, int(onsets.VOICE_WINDOW_S * SR))
    hop = max(1, int(onsets.VOICE_HOP_S * SR))
    padded = np.pad(y, (width // 2, width // 2))
    frame_times = np.arange(0, len(y), hop) / SR
    voiced_all = np.zeros(len(frame_times), dtype=bool)
    for index, start in enumerate(range(0, len(y), hop)):
        frame = padded[start : start + width]
        if float(np.sqrt(np.mean(frame**2))) < onsets.MIN_RMS:
            continue
        quality: dict = {}
        hz = pitch.yin_pitch(frame, SR, quality_out=quality)
        voiced_all[index] = (
            np.isfinite(hz) and quality.get("quality", 1.0) < pitch.MIN_PITCH_QUALITY
        )
    expected = np.zeros(len(times), dtype=bool)
    covered = np.zeros(len(frame_times), dtype=bool)
    for index, t in enumerate(times):
        for lo, hi in (
            (t - onsets.VOICE_CONTEXT_OUTER_S, t - onsets.VOICE_CONTEXT_INNER_S),
            (t + onsets.VOICE_CONTEXT_INNER_S, t + onsets.VOICE_CONTEXT_OUTER_S),
        ):
            mask = (frame_times >= lo) & (frame_times <= hi)
            covered |= mask
            if expected[index]:
                continue
            flank = voiced_all[mask]
            if len(flank) and float(flank.mean()) >= onsets.VOICE_CONTEXT_SHARE:
                expected[index] = True
    assert expected.any() and not expected.all()

    read_columns: list[int] = []
    real_yin_frames = pitch._yin_frames

    def counting(frames, sr, *args, **kwargs):
        read_columns.append(frames.shape[1])
        return real_yin_frames(frames, sr, *args, **kwargs)

    monkeypatch.setattr(pitch, "_yin_frames", counting)
    got = onsets._voiced_attack_context(y, SR, times)
    assert np.array_equal(got, expected)
    assert sum(read_columns) == int(covered.sum()) < len(frame_times)

    read_columns.clear()
    assert not onsets._voiced_attack_context(y, SR, np.zeros(0)).any()
    assert read_columns == []


def test_strengths_are_normalized_and_ordered():
    truth = sequence([60, 62, 64, 65], dur_s=0.5, start_s=0.2)
    attacks = detect_attacks(synthesize(truth, consonant_s=CONSONANT), SR)
    assert len(attacks) >= 2
    assert np.all(np.diff(attacks.times) > 0)  # chronological
    assert attacks.strengths.max() == pytest.approx(1.0)
    assert np.all((attacks.strengths > 0) & (attacks.strengths <= 1.0))


# --------------------------------------------------------------------------- #
# Streaming (real time)
# --------------------------------------------------------------------------- #


def test_streaming_tracker_fires_on_each_articulated_note():
    """The live tracker follows the LEVEL: every note re-taken after a
    silence (or re-struck louder) is an attack."""
    truth = sequence([60, 62, 64, 65], dur_s=0.5, gap_s=0.2, start_s=0.2)
    y = synthesize(truth, glide_s=0.0, consonant_s=CONSONANT)
    hits = _stream_attacks(y)
    for note in truth:
        assert any(abs(h - note.start_s) <= 0.14 for h in hits), note


def test_streaming_tracker_stays_quiet_inside_a_held_vibrato_note():
    """Vibrato cycles are not attacks; only the note's onset is reported.

    The note's own attack is legitimate; what follows must stay quiet.
    """
    hits = _stream_attacks(_held(vibrato_st=0.4, consonant_s=CONSONANT))
    assert all(abs(h - 0.2) <= 0.14 for h in hits), hits


def test_streaming_tracker_is_conservative_on_legato():
    """A constant-level legato line triggers nothing after the first note
    (accepted choice: a missed attack beats a false positive that would
    cut a held note in two)."""
    truth = sequence([60, 62, 64, 65, 67, 72], dur_s=0.6, start_s=0.2)
    y = synthesize(truth, glide_s=0.09, consonant_s=CONSONANT)
    hits = _stream_attacks(y)
    assert all(abs(h - 0.2) <= 0.14 for h in hits), hits


def test_streaming_tracker_does_not_fire_on_silence():
    assert _stream_attacks(np.zeros(SR, dtype=np.float32)) == []


def test_streaming_tracker_primes_on_the_first_block():
    """The first frame primes the baseline instead of firing."""
    tracker = AttackTracker()
    block = np.full(BLOCK, 0.25, dtype=np.float32)  # already loud
    assert tracker.push(0.05, block) is False
    assert tracker.baseline_rms > 0
    tracker.reset()
    assert tracker.baseline_rms == 0
    assert tracker.push(0.05, block) is False  # priming again


def test_streaming_tracker_keeps_a_minimum_gap():
    """Two loud blocks in a row count for one attack only."""
    tracker = AttackTracker()
    quiet = np.full(BLOCK, 0.002, dtype=np.float32)
    loud = np.full(BLOCK, 0.25, dtype=np.float32)
    for _ in range(6):
        tracker.push(0.0, quiet)
    assert tracker.push(0.1, loud) is True
    assert tracker.push(0.11, loud) is False  # < min_gap_s

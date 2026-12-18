"""The Voice observation -> Interpretation seam (workstream A).

What this file pins, and nothing pinned before:

- the interpretation can be exercised on a FABRICATED pitch curve, with
  no audio and no pYIN — that is the seam's reason for being: the
  segmentation rules (a hold, two plateaus, a re-attack) finally test
  without paying for the whole pipeline;
- the tuning offset is measured by the interpretation AND read back on
  the object;
- `from_signal` produces ALL the evidence the suite consumes (the frame
  clock, the accent envelope, the transition mask);
- the interpretation carries no sample rate and no tuning side channel.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from conftest import SR, sine_note

from v2m.core.notes import interpret
from v2m.core.observation import VoiceObservation
from v2m.core.onsets import ACCENT_HOP, Attacks
from v2m.core.pitch import PitchTrack

DT = 0.02  # one frame = 20 ms (the offline hop)


def _curve(midis: list[float], dt: float = DT, confidence: float | np.ndarray = 1.0) -> PitchTrack:
    hz = 440.0 * 2.0 ** ((np.asarray(midis, dtype=float) - 69.0) / 12.0)
    times = np.arange(len(hz)) * dt
    conf = np.asarray(confidence, dtype=float)
    if conf.ndim == 0:
        conf = np.full(len(hz), float(conf))
    return PitchTrack(times=times, hz=hz, confidence=conf)


def _observation(
    midis: list[float],
    attacks: Attacks | None = None,
    confidence: float | np.ndarray = 1.0,
) -> VoiceObservation:
    """An observation from a fabricated curve: no audio, no pYIN, no cleanup."""
    return VoiceObservation(
        pitch=_curve(midis, confidence=confidence),
        attacks=attacks,
        duration_s=len(midis) * DT,
        sample_rate=22_050,
        frame_dt=DT,
    )


def test_a_hand_built_curve_is_enough_to_interpret():
    """A hand-built observation is sufficient to run the interpretation rules."""
    held = interpret(_observation([60] * 100))
    assert [(n.midi, round(n.start, 2)) for n in held] == [(60, 0.0)]

    two = interpret(_observation([60] * 50 + [67] * 50))
    assert [n.midi for n in two] == [60, 67]

    # an attack INSIDE a held note is the re-articulation evidence: it cuts
    attack = Attacks(times=np.array([1.0]), strengths=np.array([1.0]))
    repeated = interpret(_observation([60] * 100, attacks=attack))
    assert [n.midi for n in repeated] == [60, 60]
    assert repeated[1].start > 0.9  # the cut sits at the attack


def test_the_tuning_offset_is_measured_and_read_back():
    """A take 30 cents flat reads ON the grid, and the number is on the object."""
    flat = [m - 0.30 for m in (60, 62, 64, 65, 67)]
    sequence: list[float] = []
    for midi in flat:
        sequence += [midi] * 30
    observation = _observation(sequence)
    notes = interpret(observation)
    assert [n.midi for n in notes] == [60, 62, 64, 65, 67]
    assert observation.tuning_offset_st == pytest.approx(-0.30, abs=0.01)
    assert observation.tuning_offset_ambiguous is False
    # the field survives a second read: interpretation is idempotent here
    assert [n.midi for n in interpret(observation)] == [60, 62, 64, 65, 67]


def test_a_near_cut_offset_is_reported_but_not_absorbed():
    """+45 c is measured in full, flagged ambiguous and left on the note.

    The note keeps its raw deviation and the offset is available for the
    diagnosis; the interpretation does not absorb it.
    """
    observation = _observation([60.45] * 60)
    notes = interpret(observation)

    assert observation.tuning_offset_st == pytest.approx(0.45, abs=0.01)
    assert observation.tuning_offset_ambiguous is True
    assert len(notes) == 1
    assert notes[0].midi == 60
    assert notes[0].deviation == pytest.approx(0.45, abs=0.01)


def test_a_52_cent_take_keeps_the_semitone_above_and_reports_the_mistune():
    """+52 c is the -48 c representative: note 61, deviation -0.48, withheld.

    The note reads as the semitone above with its raw negative deviation;
    the offset is reported and not absorbed.
    """
    observation = _observation([60.52] * 60)
    notes = interpret(observation)

    assert observation.tuning_offset_st == pytest.approx(-0.48, abs=0.01)
    assert observation.tuning_offset_ambiguous is True
    assert len(notes) == 1
    assert notes[0].midi == 61
    assert notes[0].deviation == pytest.approx(-0.48, abs=0.01)


def test_a_long_note_outweighs_a_short_one_through_the_interpretation():
    """The durations the interpretation measures reach the tuning estimate.

    A long +45 c note and a short +52 c note on the next semitone are both
    near-cut; the long note's weight decides the +45 c representative, and
    the offset is withheld.
    """
    attack = Attacks(times=np.array([2.0]), strengths=np.array([1.0]))
    observation = _observation([60.45] * 100 + [61.52] * 10, attacks=attack)
    notes = interpret(observation)

    assert observation.tuning_offset_st == pytest.approx(0.45, abs=0.01)
    assert observation.tuning_offset_ambiguous is True
    assert [n.midi for n in notes] == [60, 62]


def test_the_interpreted_confidence_can_override_the_long_note():
    """The confidence the interpretation measures reaches the estimate.

    A long, hesitant +45 c note and a short, sure +52 c note on the next
    semitone: the confidence weight flips the representative to -48 c, and
    the offset is withheld.
    """
    confidence = np.concatenate([np.full(100, 0.1), np.full(20, 0.9)])
    attack = Attacks(times=np.array([2.0]), strengths=np.array([1.0]))
    observation = _observation([60.45] * 100 + [61.52] * 20, attacks=attack, confidence=confidence)
    notes = interpret(observation)

    assert observation.tuning_offset_st == pytest.approx(-0.48, abs=0.01)
    assert observation.tuning_offset_ambiguous is True
    assert [n.midi for n in notes] == [60, 62]


def test_from_signal_builds_the_whole_evidence():
    """One door produces the curve, the attacks, the clock and the envelope."""
    y = np.concatenate([sine_note(440.0, 0.6), np.zeros(int(0.2 * SR), dtype=np.float32)])
    observation = VoiceObservation.from_signal(y, SR)
    assert observation.sample_rate == SR
    assert observation.frame_dt > 0
    assert observation.attacks is not None
    # the curve is CLEANED here: the transition mask exists (clean_pitch ran)
    assert observation.pitch.transition is not None
    # the reporting curve is YIN on the same frames, not a second clock
    assert observation.pitch.fine_hz is not None
    assert len(observation.pitch.fine_hz) == len(observation.pitch.times)
    # the accent envelope is one value per 256 samples, computed on the signal
    assert observation.accent_envelope is not None
    assert observation.accent_hop == ACCENT_HOP
    assert len(observation.accent_envelope) == len(y) // ACCENT_HOP
    # geometry only, when the caller asks for it
    assert VoiceObservation.from_signal(y, SR, use_attacks=False).attacks is None


def test_the_interface_carries_no_dead_rate_and_no_side_channel():
    """The signature carries no sample rate and no tuning side channel."""
    params = list(inspect.signature(interpret).parameters)
    assert params == ["observation", "min_note_s", "gap_s", "semitones"]


def test_the_cache_verb_reads_back_its_own_take(tmp_path):
    """Save and load the cache on the observation: no pipeline needed."""
    take = tmp_path / "take.wav"
    take.write_bytes(b"audio placeholder")
    attacks = Attacks(times=np.array([0.5]), strengths=np.array([1.0]))
    saved = _observation([60] * 50, attacks=attacks)

    saved.save_cache(take)
    assert (tmp_path / "take.observation.npz").exists()

    loaded = VoiceObservation.load_cache(
        take, saved.sample_rate, saved.duration_s, use_attacks=True
    )
    assert loaded is not None
    assert loaded.attacks is not None
    assert loaded.sample_rate == saved.sample_rate
    assert loaded.duration_s == pytest.approx(saved.duration_s)
    # another rate, duration or attacks promise is a miss
    assert VoiceObservation.load_cache(take, 44_100, saved.duration_s, True) is None
    assert (
        VoiceObservation.load_cache(take, saved.sample_rate, saved.duration_s + 1.0, True) is None
    )
    assert VoiceObservation.load_cache(take, saved.sample_rate, saved.duration_s, False) is None
    # a rewritten take no longer matches its recorded provenance
    take.write_bytes(b"audio placeholder, rewritten longer")
    assert VoiceObservation.load_cache(take, saved.sample_rate, saved.duration_s, True) is None


def test_writing_the_cache_never_raises(tmp_path, monkeypatch):
    """A read-only folder costs the cache write, never the caller."""
    take = tmp_path / "take.wav"
    take.write_bytes(b"audio placeholder")
    observation = _observation([60] * 50)

    def _denied(self, path):
        raise OSError("read-only")

    monkeypatch.setattr(VoiceObservation, "save", _denied)
    observation.save_cache(take)
    assert not (tmp_path / "take.observation.npz").exists()

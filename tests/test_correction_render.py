"""The render engine: five versions of one take and each trial's cent gap.

The take is two synthetic tones, so every expected value is exact: the first
note is 20 cents flat with a +30-cent target, the second is an expressive
`keep`. The check is read back from the rendered audio with the project's
pitch tracker, so these tests pin what the engine did, not a copy of its plan.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from v2m.core.correction import NoteTarget
from v2m.core.correction_render import (
    ALL_VERSIONS,
    CHECKS_FORMAT,
    EMPTY_TRIAL_CENTS,
    LEVEL_TOLERANCE_LU,
    PEAK_CEILING_DBFS,
    PLAN_FORMAT,
    RenderedVersion,
    RenderMetadata,
    alignment_lag,
    check_trials,
    checks_document,
    gap_tolerance,
    integrated_lufs,
    plan_document,
    render_take,
    render_versions,
    variant_plans,
    write_render_artifacts,
    write_versions,
)
from v2m.core.grid import BeatGrid
from v2m.core.mapping import MappingEntry, NoteMapping
from v2m.core.notes import Note
from v2m.core.pitch import track_pitch_offline
from v2m.core.playback import pitch_shift_signal

SR = 22050
_FINGERPRINT = "a" * 64
_TAKE_HASH = "b" * 64


def _tone(frequency: float, duration: float, amplitude: float = 0.3) -> np.ndarray:
    """One steady tone with a 10 ms fade at each end, so it starts clean."""
    samples = int(round(duration * SR))
    t = np.arange(samples) / SR
    envelope = np.ones(samples)
    fade = min(int(0.01 * SR), samples // 4)
    if fade:
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (amplitude * envelope * np.sin(2.0 * np.pi * frequency * t)).astype(
        np.float32
    )


def _study_mapping() -> NoteMapping:
    """The two study notes, both cleanly bound to truth notes 0 and 1."""
    return NoteMapping(
        entries=(
            MappingEntry(0, 0, None, 1.0),
            MappingEntry(1, 1, None, 1.0),
        ),
        unmatched_analysis=(),
        fingerprint=_FINGERPRINT,
    )


def _metadata() -> RenderMetadata:
    return RenderMetadata(
        take="excerpt.wav",
        take_sha256=_TAKE_HASH,
        truth="excerpt.truth.json",
        targets="excerpt.targets.json",
        analysis_fingerprint=_FINGERPRINT,
        reference_a4_hz=442.0,
    )


def _study_take() -> tuple[np.ndarray, list[Note], dict[int, NoteTarget]]:
    """2 notes: the first 20 cents flat with a +30-cent target, the second kept.

    Both notes are where the labels say (midi 57 and 64), except the first's
    20-cent error; the targets make B move it to +30 and C to its semitone.
    """
    signal = np.zeros(int(1.10 * SR), dtype=np.float32)
    first = _tone(220.0 * 2.0 ** (-20.0 / 1200.0), 0.40)
    second = _tone(329.6275569128699, 0.40)
    signal[int(0.10 * SR) : int(0.10 * SR) + len(first)] = first
    signal[int(0.60 * SR) : int(0.60 * SR) + len(second)] = second
    notes = [
        Note(start=0.10, end=0.50, midi=57, confidence=0.9, deviation=-0.20),
        Note(start=0.60, end=1.00, midi=64, confidence=0.9, deviation=0.0),
    ]
    targets = {0: NoteTarget(0, 30.0), 1: NoteTarget(1, None, "keep")}
    return signal, notes, targets


@pytest.fixture(scope="module")
def study():
    signal, notes, targets = _study_take()
    versions = render_versions(signal, SR, notes, targets)
    plan = versions["B"].plan
    assert plan is not None
    checks = check_trials(versions, plan.shifts)
    return signal, versions, plan.shifts, checks


def _peak_frequency(signal: np.ndarray) -> float:
    """The dominant frequency of a windowed tone, interpolated by zero-padding."""
    windowed = signal * np.hanning(len(signal))
    size = 1 << 16
    spectrum = np.abs(np.fft.rfft(windowed, n=size))
    frequencies = np.fft.rfftfreq(size, 1.0 / SR)
    return float(frequencies[int(np.argmax(spectrum))])


def _vibrato(signal: np.ndarray, start: float, end: float) -> tuple[float, float]:
    """The fine curve's modulation: 5-95 cent span and the rate's FFT peak."""
    track = track_pitch_offline(signal, SR)
    fine = track.fine_hz
    assert fine is not None
    mask = (
        (track.times >= start)
        & (track.times <= end)
        & np.isfinite(fine)
        & (fine > 0.0)
    )
    pitches = fine[mask]
    times = track.times[mask]
    cents = 1200.0 * np.log2(pitches / float(np.median(pitches)))
    span = float(np.percentile(cents, 95) - np.percentile(cents, 5))
    centered = cents - float(np.mean(cents))
    frequencies = np.fft.rfftfreq(
        len(centered), d=float(np.median(np.diff(times)))
    )
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(centered))))
    band = (frequencies >= 3.0) & (frequencies <= 8.0)
    rate = float(frequencies[band][int(np.argmax(spectrum[band]))])
    return span, rate


def test_the_four_plans_differ_only_by_the_matrix():
    _, notes, targets = _study_take()
    plans = variant_plans(notes, targets)
    assert set(plans) == {"B", "C", "D", "E"}
    b, c, d, e = plans["B"], plans["C"], plans["D"], plans["E"]
    assert b.drift == "smoothed" and d.drift == "none"
    assert b.shifts[1].drift_cents == pytest.approx(-50.0)
    assert c.shifts[1].drift_cents == pytest.approx(-50.0)  # C holds B's drift
    # the corrected note: target +30 in B, semitone in C
    assert b.shifts[0].shift_cents == pytest.approx(50.0)
    assert c.shifts[0].shift_cents == pytest.approx(20.0)
    # the kept note follows the same drift in B and C, and stays in D and E
    assert b.shifts[1].shift_cents == pytest.approx(50.0)
    assert c.shifts[1].shift_cents == pytest.approx(50.0)
    assert d.shifts[1].shift_cents == 0.0
    assert e.shifts[1].shift_cents == 0.0


def test_the_render_keeps_the_timeline_and_the_untouched_samples():
    signal, notes, targets = _study_take()
    plan = variant_plans(notes, targets)["B"]
    rendered = render_take(signal, SR, plan)
    assert len(rendered) == len(signal)
    assert rendered[0] == signal[0]
    between = int(0.55 * SR)
    assert rendered[between] == signal[between]
    i0 = int(round(notes[0].start * SR))
    i1 = int(round(notes[0].end * SR))
    # a 20 ms fade starts and ends ON the note's own samples: no edge moves
    assert rendered[i0] == signal[i0]
    assert rendered[i1 - 1] == signal[i1 - 1]
    assert not np.array_equal(rendered[i0:i1], signal[i0:i1])


def test_two_corrected_notes_keep_their_shared_boundary():
    """No fade between two corrected notes: that seam is not a corrected/
    uncorrected edge, and fading both sides would play the original pitch
    for 40 ms inside a corrected phrase."""
    signal = np.zeros(int(1.00 * SR), dtype=np.float32)
    first = _tone(220.0, 0.40)
    second = _tone(329.6275569128699, 0.40)
    signal[int(0.10 * SR) : int(0.50 * SR)] = first
    signal[int(0.50 * SR) : int(0.90 * SR)] = second
    notes = [
        Note(start=0.10, end=0.50, midi=57, confidence=0.9, deviation=-0.20),
        Note(start=0.50, end=0.90, midi=64, confidence=0.9, deviation=0.20),
    ]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, 0.0)}
    plan = variant_plans(notes, targets)["B"]
    assert plan.shifts[1].shift_cents == pytest.approx(-20.0)
    rendered = render_take(signal, SR, plan)
    i0 = int(round(0.50 * SR))
    i1 = int(round(0.90 * SR))
    shifted_second = pitch_shift_signal(signal[i0:i1], -0.20, SR)
    assert rendered[i0] == pytest.approx(float(shifted_second[0]), abs=1e-7)
    assert rendered[i0] != signal[i0]


def test_a_note_moves_by_its_planned_cents():
    signal, notes, targets = _study_take()
    plan = variant_plans(notes, targets)["B"]
    rendered = render_take(signal, SR, plan)
    i0 = int(round(notes[0].start * SR))
    i1 = int(round(notes[0].end * SR))
    margin = int(0.06 * SR)
    before = _peak_frequency(signal[i0 + margin : i1 - margin])
    after = _peak_frequency(rendered[i0 + margin : i1 - margin])
    assert 1200.0 * math.log2(after / before) == pytest.approx(50.0, abs=6.0)


def test_integrated_lufs_reads_the_itu_calibration():
    t = np.arange(SR) / SR
    for level in (-23.0, -20.0):
        signal = (10.0 ** (level / 20.0) * np.sin(2.0 * np.pi * 1000.0 * t)).astype(
            np.float32
        )
        # one BS.1770 channel: the EBU's -23 LUFS calibration is a STEREO
        # pair, so a mono tone reads 3.01 dB under its own dBFS level
        assert integrated_lufs(signal, SR) == pytest.approx(level - 3.01, abs=0.1)
    assert integrated_lufs(np.zeros(SR, dtype=np.float32), SR) is None
    # BS.1770 needs one 400 ms block: a shorter signal has no integrated value
    assert integrated_lufs(np.zeros(10, dtype=np.float32), SR) is None


def test_every_version_is_level_matched_and_keeps_the_length(study):
    signal, versions, _, _ = study
    assert set(versions) == {"A", "B", "C", "D", "E"}
    assert {len(rendered.signal) for rendered in versions.values()} == {len(signal)}
    loudness: list[float] = []
    for rendered in versions.values():
        assert rendered.lufs is not None
        loudness.append(rendered.lufs)
        assert rendered.peak_dbfs <= PEAK_CEILING_DBFS + 0.01
    assert max(loudness) - min(loudness) <= LEVEL_TOLERANCE_LU + 1e-9


def test_each_trial_shows_its_planned_gap(study):
    _, _, _, checks = study
    assert [check.pair for check in checks] == ["A/B", "B/C", "B/D", "B/E"]
    assert all(check.ok for check in checks)
    gaps = {
        (check.pair, gap.index): gap for check in checks for gap in check.notes
    }
    expected = {
        ("A/B", 0): 50.0,
        ("A/B", 1): 50.0,
        ("B/C", 0): -30.0,
        ("B/C", 1): 0.0,
        ("B/D", 0): 0.0,
        ("B/D", 1): -50.0,
        ("B/E", 0): -30.0,
        ("B/E", 1): -50.0,
    }
    for key, planned in expected.items():
        gap = gaps[key]
        assert gap.planned_cents == pytest.approx(planned)
        assert gap.measured_cents is not None
        assert gap.measured_cents == pytest.approx(planned, abs=1.0)


def test_the_gap_tolerance_is_tight_for_a_small_shift():
    assert gap_tolerance(0.0) == pytest.approx(2.0)
    assert gap_tolerance(5.0) == pytest.approx(2.0)
    assert gap_tolerance(20.0) == pytest.approx(5.0)
    assert gap_tolerance(50.0) == pytest.approx(10.0)
    assert EMPTY_TRIAL_CENTS == pytest.approx(5.0)


def test_a_reversed_small_shift_is_flagged():
    """A +5-cent plan rendered as -5 is 10 cents off: the verifier must fail it."""
    signal = np.zeros(int(1.00 * SR), dtype=np.float32)
    tone = _tone(220.0, 0.50)
    signal[int(0.20 * SR) : int(0.20 * SR) + len(tone)] = tone
    notes = [Note(start=0.20, end=0.70, midi=57, confidence=0.9, deviation=0.0)]
    targets = {0: NoteTarget(0, 5.0)}
    versions = render_versions(signal, SR, notes, targets)
    plan = versions["B"].plan
    assert plan is not None
    assert plan.shifts[0].shift_cents == pytest.approx(5.0)
    wrong = render_versions(signal, SR, notes, {0: NoteTarget(0, -5.0)})
    broken = dict(versions)
    # keep B's +5 plan, replace only its audio with the -5 render
    broken["B"] = replace(versions["B"], signal=wrong["B"].signal)
    checks = check_trials(broken, plan.shifts)
    ab = next(check for check in checks if check.pair == "A/B")
    assert ab.ok is False
    assert ab.notes[0].measured_cents == pytest.approx(-5.0, abs=1.0)


def test_a_note_refused_by_b_is_checked_where_c_applies_it():
    """C's semitone target can rescue a note B refused: the pair must see it."""
    signal = np.zeros(int(1.00 * SR), dtype=np.float32)
    tone = _tone(220.0 * 2.0 ** (-20.0 / 1200.0), 0.50)
    signal[int(0.20 * SR) : int(0.20 * SR) + len(tone)] = tone
    notes = [Note(start=0.20, end=0.70, midi=57, confidence=0.9, deviation=-0.20)]
    targets = {0: NoteTarget(0, 90.0)}
    versions = render_versions(signal, SR, notes, targets)
    b_plan, c_plan = versions["B"].plan, versions["C"].plan
    assert b_plan is not None and c_plan is not None
    assert b_plan.shifts[0].status == "refused"  # 110 cents from -20
    assert c_plan.shifts[0].status == "applied"  # 20 cents to the semitone
    checks = check_trials(versions, b_plan.shifts)
    bc = next(check for check in checks if check.pair == "B/C")
    assert bc.notes[0].index == 0
    assert bc.notes[0].planned_cents == pytest.approx(20.0)
    assert bc.notes[0].measured_cents == pytest.approx(20.0, abs=1.0)
    assert bc.ok


def test_a_loud_peak_is_cut_to_the_ceiling():
    signal = np.zeros(int(1.00 * SR), dtype=np.float32)
    signal[SR // 2] = 0.9
    notes = [Note(start=0.45, end=0.55, midi=57, confidence=0.9, deviation=0.0)]
    versions = render_versions(signal, SR, notes, {0: NoteTarget(0, 0.0)})
    for rendered in versions.values():
        assert rendered.gain_db < 0.0
        assert rendered.peak_dbfs <= PEAK_CEILING_DBFS + 0.01


def test_a_level_mismatch_is_flagged(study):
    """The level verdict reads the signal, not the record it was rendered with."""
    _, versions, shifts, _ = study
    quiet = dict(versions)
    quiet["B"] = replace(versions["B"], signal=versions["B"].signal * 0.5)
    ab = next(check for check in check_trials(quiet, shifts) if check.pair == "A/B")
    assert ab.level_spread_lu is not None
    assert ab.level_spread_lu > LEVEL_TOLERANCE_LU
    assert not ab.ok


def test_the_check_flags_a_render_that_does_not_match_its_plan(study):
    _, versions, shifts, _ = study
    broken = dict(versions)
    # C's audio is the original, while C's plan still asks for +20/+50
    broken["C"] = replace(versions["C"], signal=versions["A"].signal)
    checks = check_trials(broken, shifts)
    bc = next(check for check in checks if check.pair == "B/C")
    assert not bc.ok
    first, second = bc.notes
    assert first.measured_cents == pytest.approx(-50.0, abs=2.0)
    assert first.residual_cents == pytest.approx(-20.0, abs=2.0)
    assert second.measured_cents == pytest.approx(-50.0, abs=2.0)
    assert second.residual_cents == pytest.approx(-50.0, abs=2.0)


def test_a_constant_shift_keeps_the_vibrato_rate_and_scale():
    """The phase vocoder holds a 5 Hz vibrato's rate, with a small scale loss."""
    signal = np.zeros(int(1.00 * SR), dtype=np.float32)
    t = np.arange(int(0.90 * SR)) / SR
    vibration = 30.0 * np.sin(2.0 * np.pi * 5.0 * t)
    frequency = 440.0 * 2.0 ** (vibration / 1200.0)
    tone = (0.3 * np.sin(2.0 * np.pi * np.cumsum(frequency) / SR)).astype(
        np.float32
    )
    signal[int(0.05 * SR) : int(0.05 * SR) + len(tone)] = tone
    notes = [Note(start=0.05, end=0.95, midi=69, confidence=0.9, deviation=0.0)]
    plan = variant_plans(notes, {0: NoteTarget(0, 50.0)})["B"]
    rendered = render_take(signal, SR, plan)
    before_span, before_rate = _vibrato(signal, 0.15, 0.85)
    after_span, after_rate = _vibrato(rendered, 0.15, 0.85)
    assert before_rate == pytest.approx(5.0, abs=1.0)
    assert after_rate == pytest.approx(before_rate, abs=0.6)
    # measured on a +50-cent shift: the rate holds, the span reads ~12% under
    assert after_span == pytest.approx(before_span, rel=0.2)


def test_write_versions_writes_one_wav_per_version(study, tmp_path):
    signal, versions, _, _ = study
    written = write_versions(versions, tmp_path / "renders", "excerpt")
    assert set(written) == {"A", "B", "C", "D", "E"}
    for path in written.values():
        info = sf.info(str(path))
        assert info.frames == len(signal)
        assert info.samplerate == SR


def test_the_check_refuses_a_missing_version(study):
    _, versions, shifts, _ = study
    incomplete = {version: versions[version] for version in ("A", "B", "C", "D")}
    with pytest.raises(ValueError, match="missing: E"):
        check_trials(incomplete, shifts)


def test_the_plan_document_carries_notes_unmatched_warnings_and_prints():
    """The plan file names both indices, the unpaired notes and the warnings."""
    _, notes, _ = _study_take()
    notes = [
        *notes,
        Note(start=1.10, end=1.30, midi=60, confidence=0.9, deviation=0.0),
    ]
    # +60 warns as a target; it is 80 cents from the sung -20, which warns too.
    targets = {0: NoteTarget(0, 60.0), 1: NoteTarget(1, None, "keep")}
    plan = variant_plans(notes, targets)["B"]
    mapping = NoteMapping(
        entries=(
            MappingEntry(0, 0, None, 1.0),
            MappingEntry(1, 1, None, 1.0),
            MappingEntry(2, None, "unmatched_truth", None),
        ),
        unmatched_analysis=(2,),
        fingerprint=_FINGERPRINT,
    )
    document = plan_document(plan, mapping, _metadata())

    assert document["format"] == "v2m-correction-plan/1"
    assert document["take"] == "excerpt.wav"
    assert document["take_sha256"] == _TAKE_HASH
    assert document["truth"] == "excerpt.truth.json"
    assert document["targets"] == "excerpt.targets.json"
    assert document["analysis_fingerprint"] == _FINGERPRINT
    assert document["reference_a4_hz"] == 442.0
    assert document["drift_window"] == "window"
    assert document["warnings"] == list(plan.warnings)
    assert any("target +60.0" in warning for warning in document["warnings"])

    first, second, third = document["notes"]
    assert first == {
        "truth_index": 0,
        "analysis_index": 0,
        "label_midi": 57,
        "target_cents": 60.0,
        "measured_cents": -20.0,
        "drift_cents": -80.0,
        "local_cents": 0.0,
        "shift_cents": 80.0,
        "action": "correct",
        "status": "applied",
    }
    assert second["truth_index"] == 1
    assert second["action"] == "keep"
    assert second["status"] == "kept"
    assert second["target_cents"] is None
    assert second["shift_cents"] == 80.0
    assert third["truth_index"] is None
    assert third["status"] == "unmatched"
    assert third["action"] is None
    assert document["unmatched"] == [
        {"truth_index": 2, "analysis_index": None, "reason": "unmatched_truth"},
        {
            "truth_index": None,
            "analysis_index": 2,
            "reason": "unmatched_analysis",
        },
    ]
    # the document is valid JSON with no Infinity/NaN escape
    assert json.loads(json.dumps(document, allow_nan=False)) == document


def test_a_label_mismatch_is_listed_once_with_both_indices():
    _, notes, _ = _study_take()
    plan = variant_plans(notes, {0: NoteTarget(0, 30.0)})["B"]
    mapping = NoteMapping(
        entries=(
            MappingEntry(0, 0, None, 1.0),
            MappingEntry(1, 1, "label_mismatch", 0.9),
        ),
        unmatched_analysis=(1,),
        fingerprint=_FINGERPRINT,
    )
    document = plan_document(plan, mapping, _metadata())
    assert document["unmatched"] == [
        {"truth_index": 1, "analysis_index": 1, "reason": "label_mismatch"}
    ]
    assert document["notes"][1]["truth_index"] is None
    assert document["notes"][1]["status"] == "unmatched"


def test_the_plan_refuses_a_mapping_from_another_analysis():
    _, notes, targets = _study_take()
    plan = variant_plans(notes, targets)["B"]
    other = replace(_metadata(), analysis_fingerprint="c" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        plan_document(plan, _study_mapping(), other)


def test_the_plan_refuses_a_planned_note_without_a_truth_match():
    _, notes, targets = _study_take()
    plan = variant_plans(notes, targets)["B"]
    mapping = NoteMapping(
        entries=(MappingEntry(0, 0, None, 1.0),),
        unmatched_analysis=(1,),
        fingerprint=_FINGERPRINT,
    )
    with pytest.raises(ValueError, match="no clean truth match"):
        plan_document(plan, mapping, _metadata())


def test_render_metadata_refuses_an_incomplete_binding():
    base = {
        "take": "excerpt.wav",
        "take_sha256": _TAKE_HASH,
        "truth": "excerpt.truth.json",
        "targets": "excerpt.targets.json",
        "analysis_fingerprint": _FINGERPRINT,
        "reference_a4_hz": 442.0,
    }
    RenderMetadata(**base)
    for change in (
        {"take": ""},
        {"take_sha256": "xyz"},
        {"analysis_fingerprint": " "},
        {"reference_a4_hz": 0.0},
    ):
        with pytest.raises(ValueError):
            RenderMetadata(**{**base, **change})


def test_write_render_artifacts_writes_a_plan_and_checks_for_each_render(
    study, tmp_path
):
    _, versions, _, checks = study
    artifacts = write_render_artifacts(
        versions, _study_mapping(), _metadata(), tmp_path, "excerpt"
    )

    assert set(artifacts.wavs) == set(ALL_VERSIONS)
    assert set(artifacts.plans) == set(ALL_VERSIONS[1:])
    assert set(artifacts.checks) == set(ALL_VERSIONS)
    for version, path in artifacts.wavs.items():
        assert path == tmp_path / f"excerpt_{version.lower()}.wav"
        assert path.exists()

    expected_shifts = {
        "B": [50.0, 50.0],
        "C": [20.0, 50.0],
        "D": [50.0, 0.0],
        "E": [20.0, 0.0],
    }
    for version, path in artifacts.plans.items():
        assert path == tmp_path / f"excerpt_{version.lower()}.plan.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["format"] == PLAN_FORMAT
        assert document["take"] == "excerpt.wav"
        assert document["take_sha256"] == _TAKE_HASH
        assert document["analysis_fingerprint"] == _FINGERPRINT
        assert document["reference_a4_hz"] == 442.0
        assert document["drift_window"] == "window"
        assert [note["analysis_index"] for note in document["notes"]] == [0, 1]
        assert [note["truth_index"] for note in document["notes"]] == [0, 1]
        assert [note["shift_cents"] for note in document["notes"]] == pytest.approx(
            expected_shifts[version]
        )
        assert document["unmatched"] == []
        assert document["warnings"] == []

    expected_pairs = {
        "A": ["A/B"],
        "B": ["A/B", "B/C", "B/D", "B/E"],
        "C": ["B/C"],
        "D": ["B/D"],
        "E": ["B/E"],
    }
    expected_max_shift = {"A": 0.0, "B": 50.0, "C": 50.0, "D": 50.0, "E": 20.0}
    for version, path in artifacts.checks.items():
        assert path == tmp_path / "checks" / f"excerpt_{version.lower()}.checks.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["format"] == CHECKS_FORMAT
        assert document["take"] == "excerpt.wav"
        assert document["take_sha256"] == _TAKE_HASH
        assert document["analysis_fingerprint"] == _FINGERPRINT
        assert document["version"] == version
        assert document["wav"] == f"excerpt_{version.lower()}.wav"
        assert document["wav_sha256"] == hashlib.sha256(
            (tmp_path / document["wav"]).read_bytes()
        ).hexdigest()
        assert document["samples"] == len(versions[version].signal)
        assert document["sr"] == SR
        assert document["duration_s"] == pytest.approx(
            len(versions[version].signal) / SR, abs=0.001
        )
        assert document["gain_db"] == pytest.approx(versions[version].gain_db, abs=0.01)
        assert document["lufs"] == pytest.approx(versions[version].lufs, abs=0.01)
        assert document["peak_dbfs"] <= PEAK_CEILING_DBFS + 0.01
        assert abs(document["alignment_ms"]) <= 5.0
        assert document["alignment_tolerance_ms"] == pytest.approx(5.0)
        assert document["same_length"] is True
        assert document["max_shift_cents"] == pytest.approx(
            expected_max_shift[version]
        )
        assert [trial["pair"] for trial in document["trials"]] == expected_pairs[version]
        assert all(trial["ok"] for trial in document["trials"])
        for trial in document["trials"]:
            assert trial["alignment_error_ms"] <= 5.0
        if version == "A":
            assert document["plan"] is None
            assert document["plan_sha256"] is None
        else:
            assert document["plan"] == f"excerpt_{version.lower()}.plan.json"
            assert document["plan_sha256"] == hashlib.sha256(
                (tmp_path / document["plan"]).read_bytes()
            ).hexdigest()

    assert all(check.ok for check in checks)


def test_a_failed_trial_fails_the_artifact_write(study, tmp_path):
    """The checks file records a bad render, and strict writing refuses it."""
    _, versions, _, _ = study
    broken = dict(versions)
    broken["C"] = replace(versions["C"], signal=versions["A"].signal)
    with pytest.raises(ValueError, match="B/C"):
        write_render_artifacts(
            broken, _study_mapping(), _metadata(), tmp_path, "broken"
        )
    artifacts = write_render_artifacts(
        broken, _study_mapping(), _metadata(), tmp_path, "broken", strict=False
    )
    document = json.loads(artifacts.checks["C"].read_text(encoding="utf-8"))
    trial = next(item for item in document["trials"] if item["pair"] == "B/C")
    assert trial["ok"] is False
    assert trial["notes"][0]["residual_cents"] == pytest.approx(-20.0, abs=2.0)


def test_a_silent_render_writes_null_levels_not_infinity():
    rendered = RenderedVersion(
        version="A",
        signal=np.zeros(SR, dtype=np.float32),
        sr=SR,
        plan=None,
        gain_db=0.0,
        lufs=None,
        peak_dbfs=float("-inf"),
    )
    document = checks_document(
        rendered,
        (),
        _metadata(),
        wav_name="a.wav",
        wav_sha256="d" * 64,
        alignment_s=None,
    )
    assert document["lufs"] is None
    assert document["peak_dbfs"] is None
    assert document["alignment_ms"] is None
    assert document["same_length"] is None
    assert document["trials"] == []
    assert json.loads(json.dumps(document, allow_nan=False)) == document


def test_alignment_lag_reads_a_time_shift():
    signal, _, _ = _study_take()
    assert alignment_lag(signal, signal, SR) == pytest.approx(0.0, abs=0.001)
    shifted = np.roll(signal, int(round(0.040 * SR)))
    assert alignment_lag(signal, shifted, SR) == pytest.approx(0.040, abs=0.002)
    assert alignment_lag(signal, np.zeros_like(signal), SR) is None


def test_a_time_shifted_render_fails_every_trial(study):
    """A correct cent gap does not excuse a moved timeline."""
    _, versions, shifts, _ = study
    shifted = dict(versions)
    shifted["B"] = replace(
        versions["B"],
        signal=np.roll(versions["B"].signal, int(round(0.040 * SR))),
    )
    checks = check_trials(shifted, shifts)
    assert all(not check.aligned for check in checks)
    assert all(not check.ok for check in checks)
    for check in checks:
        assert check.alignment_error_s == pytest.approx(0.040, abs=0.005)


def test_a_target_missing_on_a_matched_note_is_unmatched_analysis():
    _, notes, _ = _study_take()
    plan = variant_plans(notes, {0: NoteTarget(0, 30.0)})["B"]
    document = plan_document(plan, _study_mapping(), _metadata())
    assert document["notes"][1]["truth_index"] == 1
    assert document["notes"][1]["status"] == "unmatched"
    assert document["unmatched"] == [
        {"truth_index": 1, "analysis_index": 1, "reason": "unmatched_analysis"}
    ]


def test_the_plan_document_keeps_a_refused_note_with_shift_zero():
    _, notes, _ = _study_take()
    # -20 cents sung, +90 target: a +110-cent shift is beyond the ±100 limit.
    plan = variant_plans(notes, {0: NoteTarget(0, 90.0)})["B"]
    document = plan_document(plan, _study_mapping(), _metadata())
    first = document["notes"][0]
    assert first["truth_index"] == 0
    assert first["target_cents"] == 90.0
    assert first["status"] == "refused"
    assert first["shift_cents"] == 0.0
    assert document["warnings"]


def test_a_checks_file_for_a_correction_needs_its_plan(study):
    _, versions, _, _ = study
    with pytest.raises(ValueError, match="plan"):
        checks_document(
            versions["B"],
            (),
            _metadata(),
            wav_name="b.wav",
            wav_sha256="d" * 64,
            alignment_s=0.0,
        )


def test_the_plan_document_records_a_measure_grid():
    _, notes, targets = _study_take()
    plan = variant_plans(notes, targets, grid=BeatGrid(120.0))["B"]
    document = plan_document(plan, _study_mapping(), _metadata())
    assert document["drift_window"] == "measure"


def test_a_bad_fingerprint_leaves_no_wav_behind(study, tmp_path):
    _, versions, _, _ = study
    other = replace(_metadata(), analysis_fingerprint="c" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        write_render_artifacts(
            versions, _study_mapping(), other, tmp_path, "excerpt"
        )
    assert list(tmp_path.iterdir()) == []

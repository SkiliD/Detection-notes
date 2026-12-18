"""The coherence check (continuity.py) and a take's verification.

Two contracts: (1) a note hiding a secondary plateau must appear in the
report (the doubt made visible, never silently rewritten); (2) a live
take's artifacts must describe the SAME signal — never another take's
WAV under this take's name.
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


from v2m.core.continuity import (  # noqa: E402
    CSV_HEADER,
    PLATEAU_ST,
    Suspect,
    coherence_report,
    suspect_spans,
)
from v2m.core.observation import VoiceObservation  # noqa: E402

# --------------------------------------------------------------------------- #
# The secondary plateau is seen, the healthy hold passes
# --------------------------------------------------------------------------- #


def _hand_built_observation(notes_spec, sr=22_050, frame_s=0.02):
    """An observation whose curve follows `notes_spec` (midi, duration), no
    audio: the secondary plateau's contract pins directly on the curve
    (the test_observation harness already does it, it is the same road)."""
    times, hz = [], []
    t = 0.0
    for midi, dur_s in notes_spec:
        n = max(1, int(dur_s / frame_s))
        for _ in range(n):
            times.append(t)
            hz.append(440.0 * 2.0 ** ((midi - 69) / 12.0))
            t += frame_s
    from v2m.core.pitch import PitchTrack

    track = PitchTrack(
        times=np.asarray(times),
        hz=np.asarray(hz),
        confidence=np.ones(len(times)),
        transition=np.zeros(len(times), dtype=bool),
    )
    return VoiceObservation(
        pitch=track,
        attacks=None,
        duration_s=t,
        sample_rate=sr,
        frame_dt=frame_s,
        accent_envelope=None,
    )


def _interpret_simple(observation):
    from v2m.core.notes import interpret

    return interpret(observation)


def test_a_held_note_has_no_suspect():
    obs = _hand_built_observation([(60, 0.6), (62, 0.6)])
    notes = _interpret_simple(obs)
    rep = coherence_report(obs, notes)
    assert rep["checked"] >= 2
    assert rep["suspects"] == []


def test_a_swallowed_phrase_is_reported():
    """The user's case: two re-sung notes read as one hold.

    A 1.0 s note labeled 60 whose curve moves to 67 in the middle: the
    check must SHOW the 67 plateau hidden inside, with its pitch and its
    duration — whatever the interpreter decided.
    """
    obs = _hand_built_observation([(60, 0.5), (67, 0.5)])
    from v2m.core.notes import Note

    glued = Note(start=0.0, end=1.0, midi=60, confidence=0.9)
    rep = coherence_report(obs, [glued])
    assert rep["checked"] == 1
    assert rep["suspects"], "a 0.5 s secondary plateau must be reported"
    s = rep["suspects"][0]
    assert s["note_index"] == 0
    assert s["secondary_plateau_midi"] == 67
    assert s["secondary_plateau_s"] >= 0.3
    assert s["inner_range_st"] >= PLATEAU_ST


def test_a_suspect_names_the_note_it_came_from():
    """The row publishes the index of the note holding the plateau."""
    from v2m.core.notes import Note

    obs = _hand_built_observation([(60, 0.4), (64, 0.2), (60, 0.2), (62, 0.6)])
    notes = [
        Note(start=0.0, end=0.4, midi=60, confidence=0.9),  # clean hold
        Note(start=0.4, end=0.8, midi=60, confidence=0.9),  # hides the 64 plateau
        Note(start=0.8, end=1.4, midi=62, confidence=0.9),  # clean hold
    ]

    suspects = coherence_report(obs, notes)["suspects"]

    assert [s["note_index"] for s in suspects] == [1]


def test_secondary_plateau_keeps_its_time_after_missing_pitch():
    from v2m.core.notes import Note

    obs = _hand_built_observation([(60, 0.4), (64, 0.2), (60, 0.2)])
    obs.pitch.hz[:10] = np.nan
    note = Note(start=0.0, end=0.8, midi=60, confidence=0.9)
    suspects = coherence_report(obs, [note])["suspects"]
    assert len(suspects) == 1
    assert suspects[0]["secondary_plateau_start_s"] == 0.4
    assert suspects[0]["secondary_plateau_frames"] == 10
    assert suspects[0]["secondary_plateau_s"] == 0.2
    assert suspects[0]["secondary_plateau_midi"] == 64


def test_missing_pitch_separates_short_secondary_fragments():
    from v2m.core.notes import Note

    obs = _hand_built_observation([(60, 0.8)])
    obs.pitch.hz[10:14] = 440.0 * 2.0 ** ((64 - 69) / 12.0)
    obs.pitch.hz[14:17] = np.nan
    obs.pitch.hz[17:21] = 440.0 * 2.0 ** ((64 - 69) / 12.0)
    note = Note(start=0.0, end=0.8, midi=60, confidence=0.9)
    assert coherence_report(obs, [note])["suspects"] == []


def test_longest_plateau_after_several_holes_uses_original_clock():
    from v2m.core.notes import Note

    obs = _hand_built_observation([(60, 1.0)])
    high = 440.0 * 2.0 ** ((64 - 69) / 12.0)
    obs.pitch.hz[5:7] = np.nan
    obs.pitch.hz[10:14] = high
    obs.pitch.hz[14:17] = np.nan
    obs.pitch.hz[17:27] = high
    note = Note(start=0.0, end=1.0, midi=60, confidence=0.9)
    suspects = coherence_report(obs, [note])["suspects"]
    assert len(suspects) == 1
    assert suspects[0]["secondary_plateau_start_s"] == 0.34
    assert suspects[0]["secondary_plateau_frames"] == 10
    assert suspects[0]["secondary_plateau_s"] == 0.2
    assert suspects[0]["inner_range_st"] == 4.0


# --------------------------------------------------------------------------- #
# A take's verification: the WAV and the JSON tell the same story
# --------------------------------------------------------------------------- #


def test_a_corrupt_report_is_refused_never_read_as_a_matching_take(tmp_path):
    """A report that exists but cannot be read fails the check.

    Reporting agreement over a file the reader refused would be a verdict
    over evidence nobody opened.
    """
    import soundfile as sf

    from v2m.core.verify import STATUS_UNREADABLE, verify_take

    sr = 22_050
    sf.write(str(tmp_path / "prise.wav"), np.zeros(sr // 2, dtype=np.float32), sr)
    (tmp_path / "prise.json").write_text("{not json", encoding="utf-8")

    verdict = verify_take(str(tmp_path / "prise"))

    assert verdict.status == STATUS_UNREADABLE
    assert verdict.verified is False
    assert any("illisible" in line for line in verdict.lines())


def test_a_foreign_json_duration_is_unreadable_never_an_exception(tmp_path):
    """The declared duration follows the shared header rule; a missing one is 0.0."""
    import json

    from v2m.core.verify import STATUS_OK, STATUS_UNREADABLE, verify_take

    rep_path = tmp_path / "prise.json"
    for duration in ("fast", True, float("nan"), float("inf"), -1.0):
        rep_path.write_text(json.dumps({"duration_s": duration, "n_notes": 3}), encoding="utf-8")
        verdict = verify_take(str(tmp_path / "prise"))
        assert verdict.status == STATUS_UNREADABLE
        assert verdict.verified is False
        assert verdict.json_duration is None

    rep_path.write_text(json.dumps({"n_notes": 2}), encoding="utf-8")
    verdict = verify_take(str(tmp_path / "prise"))
    assert verdict.status == STATUS_OK
    assert verdict.json_duration == 0.0
    assert verdict.n_notes == 2


def test_take_verification_wav_matches_json(tmp_path):
    """`verify_take` validates a take's pair and refuses a mismatch."""
    import soundfile as sf

    from v2m.core.verify import STATUS_BAD, verify_take

    sr = 22_050
    t = np.arange(int(1.5 * sr)) / sr
    y = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    wav = tmp_path / "prise.wav"
    sf.write(str(wav), y, sr)
    rep_path = tmp_path / "prise.json"
    rep_path.write_text('{"duration_s": 1.5, "n_notes": 3}', encoding="utf-8")
    verdict = verify_take(str(tmp_path / "prise"))
    assert verdict.ok and verdict.verified is True
    assert verdict.gap_s is None
    assert abs(verdict.wav_duration - 1.5) < 0.01
    assert abs(verdict.json_duration - 1.5) < 0.01

    # a JSON describing another duration is REFUSED
    rep_path.write_text('{"duration_s": 9.94, "n_notes": 3}', encoding="utf-8")
    verdict = verify_take(str(tmp_path / "prise"))
    assert verdict.status == STATUS_BAD
    assert abs(verdict.gap_s - 8.44) < 0.01
    assert any("ECART" in line for line in verdict.lines())


def test_one_artifact_alone_still_verifies(tmp_path):
    """A WAV with no JSON, or a JSON with no WAV, is OK: nothing to compare."""
    import soundfile as sf

    from v2m.core.i18n import tr
    from v2m.core.verify import STATUS_OK, verify_take

    gap_prefix = tr("verify gap").split("{", 1)[0]
    sr = 22_050
    wav_only = tmp_path / "wav_only"
    sf.write(str(wav_only.with_suffix(".wav")), np.zeros(sr, dtype=np.float32), sr)

    verdict = verify_take(wav_only)

    assert verdict.status == STATUS_OK
    assert abs(verdict.wav_duration - 1.0) < 0.01
    assert verdict.json_duration is None and verdict.n_notes is None
    assert verdict.gap_s is None
    assert not any(line.startswith(gap_prefix) for line in verdict.lines())

    json_only = tmp_path / "json_only"
    json_only.with_suffix(".json").write_text(
        '{"duration_s": 2.5, "n_notes": 4}', encoding="utf-8"
    )

    verdict = verify_take(json_only)

    assert verdict.status == STATUS_OK
    assert verdict.wav_duration is None
    assert verdict.json_duration == 2.5
    assert verdict.n_notes == 4
    assert verdict.gap_s is None
    assert not any(line.startswith(gap_prefix) for line in verdict.lines())


def test_nothing_on_disk_is_a_status_not_a_line_count(tmp_path):
    """A missing take is a STATUS, never inferred from the sentence count."""
    from v2m.core.i18n import tr
    from v2m.core.verify import STATUS_NOTHING, verify_take

    stem = tmp_path / "absent"
    verdict = verify_take(stem)

    assert verdict.status == STATUS_NOTHING
    assert verdict.verified is None
    assert verdict.ok is False
    assert verdict.lines() == [tr("verify none").format(stem=stem)]


def test_a_suspect_has_one_json_form_and_one_csv_row_form():
    obs = _hand_built_observation([(60, 0.5), (67, 0.5)])
    from v2m.core.notes import Note

    glued = Note(start=0.0, end=1.0, midi=60, confidence=0.9)
    suspects = suspect_spans(obs, [glued])
    assert len(suspects) == 1
    suspect = suspects[0]
    assert isinstance(suspect, Suspect)
    assert suspect.report_form() == coherence_report(obs, [glued])["suspects"][0]
    assert list(suspect.report_form()) == [
        "note_index",
        "start_s",
        "duration_s",
        "midi",
        "inner_range_st",
        "secondary_plateau_frames",
        "secondary_plateau_s",
        "secondary_plateau_start_s",
        "secondary_plateau_midi",
        "secondary_plateau_offset_st",
    ]
    assert Suspect.from_report(suspect.report_form()) == suspect
    assert suspect.csv_row() == [
        suspect.start_s,
        suspect.duration_s,
        suspect.midi,
        suspect.inner_range_st,
        suspect.secondary_plateau_s,
        suspect.secondary_plateau_start_s,
        suspect.secondary_plateau_midi,
        suspect.secondary_plateau_offset_st,
        suspect.note_index,
    ]
    row = dict(zip(CSV_HEADER, suspect.csv_row(), strict=True))
    loaded = Suspect.from_csv_row({key: str(value) for key, value in row.items()})
    assert loaded.secondary_plateau_frames is None
    assert loaded.report_form() == {
        **suspect.report_form(),
        "secondary_plateau_frames": None,
    }


def test_an_old_suspect_csv_row_keeps_absent_optional_fields_empty():
    suspect = Suspect.from_csv_row(
        {
            "start_s": "1.0",
            "duration_s": "0.6",
            "midi": "57",
            "inner_range_st": "2.0",
            "secondary_plateau_s": "0.20",
            "secondary_plateau_start_s": "",
            "secondary_plateau_midi": "",
            "secondary_plateau_offset_st": "",
        }
    )
    assert suspect.note_index is None
    assert suspect.secondary_plateau_frames is None
    assert suspect.secondary_plateau_start_s is None
    assert suspect.secondary_plateau_midi is None
    assert suspect.secondary_plateau_offset_st is None
    assert suspect.csv_row()[5:] == ["", "", "", ""]


def test_an_old_report_row_without_optional_facts_parses_with_no_guess():
    suspect = Suspect.from_report(
        {
            "start_s": 1.0,
            "duration_s": 0.6,
            "midi": 60,
            "inner_range_st": 2.0,
            "secondary_plateau_s": 0.3,
        }
    )
    assert suspect.note_index is None
    assert suspect.secondary_plateau_frames is None
    assert suspect.secondary_plateau_start_s is None
    assert suspect.secondary_plateau_midi is None
    assert suspect.secondary_plateau_offset_st is None

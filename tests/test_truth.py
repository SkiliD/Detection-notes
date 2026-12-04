"""The truth-file seam: one schema, one validator, one SungNote conversion.

`prises_verite/` is the ear-verified corpus, and the guide, the diagnostic and
the accuracy harness all read it. These tests pin the contract both scripts
delegate to: the audio name, the human check, the piano range, ordered
non-overlapping bounds, and the conversion the harness measures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from v2m.core.truth import (  # noqa: E402
    SungNote,
    TruthError,
    expected_audio_name,
    load_truth,
    validate_truth,
    write_truth,
)


def _truth(**overrides) -> dict:
    base = {
        "name": "ma_prise",
        "audio": "ma_prise.wav",
        "recorded": "2026-12-03",
        "checked_by": "humain",
        "notes": [
            {"midi": 64, "start": 0.5, "end": 1.1, "lyric": "la"},
            {"midi": 67, "start": 1.25, "end": 1.9},
        ],
    }
    base.update(overrides)
    return base


def _write(tmp_path: Path, data: object, name: str = "ma_prise.truth.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_valid_truth_converts_to_the_harness_notes(tmp_path):
    """`start`/`end` become the harness's `start_s`/`dur_s`, lyric included."""
    take = load_truth(_write(tmp_path, _truth()))

    assert take.audio == "ma_prise.wav"
    assert take.checked_by == "humain"
    assert [note.midi for note in take.notes] == [64, 67]
    assert take.notes[0].start_s == 0.5
    assert take.notes[0].dur_s == pytest.approx(0.6)
    assert take.notes[0].lyric == "la"
    assert take.notes[1].lyric is None


def test_the_core_writer_round_trips_through_the_loader(tmp_path):
    """Both guide paths write through here; the audit reads the same shape."""
    path = tmp_path / "ma_prise.truth.json"
    write_truth(
        path,
        name="ma_prise",
        audio="ma_prise.wav",
        recorded="2026-12-03",
        checked_by="humain",
        notes=[
            {"midi": 64, "start": 0.5, "end": 1.1, "lyric": "la"},
            {"midi": 67, "start": 1.25, "end": 1.9},
        ],
    )

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["name"] == "ma_prise"
    assert raw["audio"] == "ma_prise.wav"
    assert raw["recorded"] == "2026-12-03"
    assert raw["checked_by"] == "humain"
    assert set(raw["notes"][0]) == {"midi", "start", "end", "lyric"}
    assert set(raw["notes"][1]) == {"midi", "start", "end"}

    take = load_truth(path)
    assert [note.midi for note in take.notes] == [64, 67]
    assert take.notes[0].lyric == "la"
    assert take.notes[1].lyric is None


def test_the_writer_keeps_a_bad_lyric_for_the_validator(tmp_path):
    """The writer never drops an invalid value into a valid-looking file."""
    path = tmp_path / "ma_prise.truth.json"
    write_truth(
        path,
        name="ma_prise",
        audio="ma_prise.wav",
        recorded="2026-12-03",
        checked_by="humain",
        notes=[{"midi": 64, "start": 0.5, "end": 1.1, "lyric": 0}],
    )
    assert json.loads(path.read_text(encoding="utf-8"))["notes"][0]["lyric"] == 0
    with pytest.raises(TruthError, match="chaîne"):
        load_truth(path)


def test_the_writer_refuses_an_unknown_note_field(tmp_path):
    with pytest.raises(ValueError, match="unknown truth note field"):
        write_truth(
            tmp_path / "ma_prise.truth.json",
            name="ma_prise",
            audio="ma_prise.wav",
            recorded="2026-12-03",
            checked_by="humain",
            notes=[{"midi": 64, "start": 0.5, "end": 1.1, "color": "red"}],
        )


def test_the_loader_derives_or_accepts_the_audio_name(tmp_path):
    """A corpus file names its own WAV; a truth elsewhere takes the real name."""
    path = _write(tmp_path, _truth())
    assert expected_audio_name(path) == "ma_prise.wav"
    assert load_truth(path).audio == "ma_prise.wav"

    renamed = _write(tmp_path, _truth(), name="verite.truth.json")
    with pytest.raises(TruthError, match="audio"):
        load_truth(renamed)
    # the scoring script knows which WAV it is scoring; that name wins
    assert load_truth(renamed, audio_name="ma_prise.wav").notes[0].midi == 64


def test_every_invalid_shape_names_its_reason():
    """The same messages the guide and the diagnostic print, from one owner."""
    data = _truth(
        checked_by="machine",
        notes=[
            {"midi": 64, "start": 1.0, "end": 0.9},  # inverted
            {"midi": 200, "start": 0.5, "end": 0.8},  # off piano
            {"midi": 64, "start": 0.3, "end": 0.6},  # overlaps the first
            {"start": 1.5, "end": 2.0},  # missing midi
        ],
    )

    errors = validate_truth(data, "ma_prise.wav")

    assert any("checked_by" in error for error in errors)
    assert any("end <= start" in error for error in errors)
    assert any("hors piano" in error for error in errors)
    assert any("chevauche" in error for error in errors)
    assert any("manquant" in error for error in errors)


def test_non_finite_negative_and_bad_lyrics_are_refused():
    """A truth is refused, never silently normalized into a legal note."""
    data = _truth(
        notes=[
            {"midi": 64, "start": float("nan"), "end": 1.0},
            {"midi": 67, "start": -1.0, "end": 0.5, "lyric": 3},
            {"midi": 69, "start": 10**400, "end": 10**400 + 1},
        ]
    )

    errors = validate_truth(data, "ma_prise.wav")

    assert any("finis" in error for error in errors)
    assert any("positifs ou nuls" in error for error in errors)
    assert any("chaîne" in error for error in errors)


def test_a_non_object_or_an_empty_note_list_is_refused():
    assert validate_truth([], "ma_prise.wav") == ["objet JSON attendu"]
    assert validate_truth(_truth(notes=[]), "ma_prise.wav") == [
        "notes: liste non vide attendue"
    ]
    assert validate_truth(_truth(notes=["not a note"]), "ma_prise.wav")


def test_the_loader_raises_the_reasons_and_never_a_key_error(tmp_path):
    """A bad file is a VALUE: both adapters render it, neither crashes."""
    path = _write(tmp_path, _truth(checked_by="machine", notes=[]))
    with pytest.raises(TruthError) as excinfo:
        load_truth(path)
    assert "checked_by" in str(excinfo.value) and "notes" in str(excinfo.value)

    broken = tmp_path / "broken.truth.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(TruthError):
        load_truth(broken)

    array = _write(tmp_path, [], name="array.truth.json")
    with pytest.raises(TruthError, match="objet JSON"):
        load_truth(array)


def test_the_harness_uses_the_core_sung_note():
    """One note type: the tests' harness re-exports the core's, never a copy."""
    from voicetruth import SungNote as HarnessNote

    assert HarnessNote is SungNote
    assert SungNote(64, 0.5, 0.6).hz == pytest.approx(329.63, abs=0.01)

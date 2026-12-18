"""The E0 corpus gate, tested directly on v2m.core.transcription_corpus.

These cases pin the harness's own decisions: which six families exist,
whether a truth is a machine draft or outside the 4–12-note rule, whether
the WAV decodes and fits the truth, and whether the frozen fingerprint is a
valid note sequence inside the take.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from v2m.core.transcription_corpus import E0_FAMILIES, build_status

ROOT = Path(__file__).resolve().parents[1]


def _truth_file(
    tmp_path: Path,
    name: str = "take",
    *,
    checked_by: str = "humain",
    count: int = 4,
):
    path = tmp_path / f"{name}.truth.json"
    path.write_text(
        json.dumps(
            {
                "name": name,
                "audio": f"{name}.wav",
                "recorded": "2026-12-06",
                "checked_by": checked_by,
                "notes": [
                    {"midi": 60 + i, "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(count)
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _wav(path: Path, seconds: float = 2.5) -> None:
    """A real, non-empty WAV: status must not arm a corpus on b"RIFF"."""
    sf.write(
        str(path),
        np.zeros(int(8000 * seconds), dtype=np.float32),
        8000,
        subtype="PCM_16",
    )


def _fingerprint(path: Path, count: int = 4) -> None:
    """The suite's frozen format: n_notes plus [start, end, midi] triples."""
    path.write_text(
        json.dumps(
            {
                "n_notes": count,
                "notes": [[i * 0.5, i * 0.5 + 0.4, 60 + i] for i in range(count)],
            }
        ),
        encoding="utf-8",
    )


def test_e0_status_arms_only_six_verified_fingerprinted_families(tmp_path):
    for family in E0_FAMILIES:
        _wav(tmp_path / f"{family}.wav")
        path = _truth_file(tmp_path, family)
        assert path.exists()
        _fingerprint(tmp_path / f"{family}.fingerprint.json")

    status = build_status(tmp_path)

    assert status["structurally_complete"] is True
    assert status["structurally_complete_families"] == 6
    assert status["extra_takes"] == []


def test_e0_families_are_the_skill_9_table():
    """The status gate and the recording guide share one family list."""
    text = (ROOT / "SKILLS.md").read_text(encoding="utf-8")
    documented = tuple(re.findall(r"^\| `([a-z_]+)` \|", text, flags=re.MULTILINE))
    assert documented == E0_FAMILIES


def test_e0_status_refuses_a_machine_draft(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav")
    _truth_file(tmp_path, family, checked_by="machine")
    _fingerprint(tmp_path / f"{family}.fingerprint.json")

    status = build_status(tmp_path)

    assert status["structurally_complete"] is False
    family_row = status["families"][0]
    assert family_row["truth"] == "draft"
    assert any("brouillon machine" in reason for reason in family_row["missing"])


def test_e0_status_names_a_missing_fingerprint(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav")
    _truth_file(tmp_path, family)

    status = build_status(tmp_path)

    family_row = status["families"][0]
    assert family_row["fingerprint"] is False
    assert any("empreinte" in reason for reason in family_row["missing"])


def test_e0_status_reports_an_unmapped_take_and_the_waiting_draft(tmp_path):
    _wav(tmp_path / "live_take.wav")
    waiting = tmp_path / "attente_oreille"
    waiting.mkdir()
    _truth_file(waiting, "live_take", checked_by="machine")

    status = build_status(tmp_path)

    assert status["extra_takes"] == ["live_take.wav"]
    assert len(status["drafts_out_of_place"]) == 1
    draft = status["drafts_out_of_place"][0]
    assert draft.startswith("live_take.truth.json")
    assert "brouillon" in draft
    assert "4 note(s)" in draft
    assert status["structurally_complete"] is False


def test_e0_status_refuses_a_wav_that_is_not_readable(tmp_path):
    family = E0_FAMILIES[0]
    (tmp_path / f"{family}.wav").write_bytes(b"RIFF")
    _truth_file(tmp_path, family)
    _fingerprint(tmp_path / f"{family}.fingerprint.json")

    status = build_status(tmp_path)

    row = status["families"][0]
    assert row["wav"] is False
    assert any("WAV" in reason for reason in row["missing"])
    assert status["structurally_complete"] is False


def test_e0_status_refuses_a_malformed_fingerprint(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav")
    _truth_file(tmp_path, family)
    (tmp_path / f"{family}.fingerprint.json").write_text("{}", encoding="utf-8")

    status = build_status(tmp_path)

    row = status["families"][0]
    assert row["fingerprint"] is False
    assert any("empreinte invalide" in reason for reason in row["missing"])
    assert status["structurally_complete"] is False


def test_e0_status_refuses_a_zero_note_fingerprint(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav")
    _truth_file(tmp_path, family)
    (tmp_path / f"{family}.fingerprint.json").write_text(
        json.dumps({"n_notes": 0, "notes": []}), encoding="utf-8"
    )

    status = build_status(tmp_path)

    row = status["families"][0]
    assert any("empreinte invalide" in reason for reason in row["missing"])
    assert status["structurally_complete"] is False


def test_e0_status_refuses_a_wav_shorter_than_the_truth(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav", seconds=0.2)
    _truth_file(tmp_path, family)
    _fingerprint(tmp_path / f"{family}.fingerprint.json")

    status = build_status(tmp_path)

    row = status["families"][0]
    assert any("WAV trop court" in reason for reason in row["missing"])
    assert status["structurally_complete"] is False


def test_e0_status_refuses_fingerprint_notes_outside_the_audio(tmp_path):
    family = E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav", seconds=2.5)
    _truth_file(tmp_path, family)
    (tmp_path / f"{family}.fingerprint.json").write_text(
        json.dumps(
            {
                "n_notes": 2,
                "notes": [[-1.0, -2.0, 999], [0.0, 0.5, 60]],
            }
        ),
        encoding="utf-8",
    )

    status = build_status(tmp_path)

    row = status["families"][0]
    assert any("empreinte invalide" in reason for reason in row["missing"])
    assert status["structurally_complete"] is False


@pytest.mark.parametrize(
    ("count", "arms"),
    [(3, False), (4, True), (12, True), (13, False)],
    ids=["3-refused", "4-inclusive", "12-inclusive", "13-refused"],
)
def test_e0_status_uses_the_inclusive_4_to_12_note_rule(tmp_path, count, arms):
    family = E0_FAMILIES[0]
    seconds = max(2.5, count * 0.5 + 0.5)
    _wav(tmp_path / f"{family}.wav", seconds=seconds)
    _truth_file(tmp_path, family, count=count)
    _fingerprint(tmp_path / f"{family}.fingerprint.json", count=count)

    status = build_status(tmp_path)

    row = status["families"][0]
    assert row["structurally_complete"] is arms
    assert (row["truth"] == "verified") is arms
    assert status["structurally_complete"] is False


def test_e0_status_reports_a_missing_wav_without_treating_truth_as_armed(tmp_path):
    family = E0_FAMILIES[0]
    _truth_file(tmp_path, family)
    _fingerprint(tmp_path / f"{family}.fingerprint.json")

    status = build_status(tmp_path)

    row = status["families"][0]
    assert row["wav"] is False
    assert any("prise .wav absente" in reason for reason in row["missing"])
    assert row["structurally_complete"] is False

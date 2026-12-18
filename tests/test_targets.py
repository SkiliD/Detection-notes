"""The target file: the fourteen refusals and the four warnings of its contract.

Every test builds the same two-note truth by hand, so a boundary, a label or a
hash is exact. The loader test writes the three neighbouring files and proves
the SHA-256 binding, because a validator that never touches a file cannot
refuse a targets file pasted onto another take.
"""

from __future__ import annotations

import json

import pytest

from v2m.core.targets import (
    TARGETS_FORMAT,
    Reference,
    TargetError,
    TargetFiles,
    TargetNote,
    TargetTake,
    Vibrato,
    load_targets,
    sha256_file,
    target_hz,
    validate_targets,
)
from v2m.core.truth import SungNote, TruthTake, write_truth

AUDIO_SHA = "a" * 64
TRUTH_SHA = "b" * 64


def _truth() -> TruthTake:
    return TruthTake(
        audio="take.wav",
        checked_by="humain",
        notes=(
            SungNote(64, 0.5, 0.6),
            SungNote(67, 1.25, 0.65),
        ),
    )


def _vibrato() -> dict:
    return {
        "present": False,
        "peak_to_peak_cents": 0.0,
        "rate_hz": None,
        "intent": "none",
    }


def _note(index: int) -> dict:
    spans = {0: (0.5, 1.1, 64), 1: (1.25, 1.9, 67)}
    start, end, midi = spans[index]
    return {
        "index": index,
        "start": start,
        "end": end,
        "label_midi": midi,
        "source": "score",
        "target_cents": 0.0,
        "action": "correct",
        "reason": "",
        "confidence": "high",
        "vibrato": _vibrato(),
    }


def _doc() -> dict:
    return {
        "format": TARGETS_FORMAT,
        "take": "take.wav",
        "take_sha256": AUDIO_SHA,
        "truth": "take.truth.json",
        "truth_sha256": TRUTH_SHA,
        "created": "2026-12-09",
        "annotator": "AB",
        "checked_by": "humain",
        "reviewed_by": "CD",
        "reviewed_at": "2026-12-10",
        "reviewed_notes": [0, 1],
        "reference": {
            "a4_hz": 440.0,
            "method": "supplied",
            "tuning_offset_cents": 0.0,
        },
        "notes": [_note(0), _note(1)],
    }


def _files() -> TargetFiles:
    return TargetFiles(
        audio="take.wav",
        truth="take.truth.json",
        audio_sha256=AUDIO_SHA,
        truth_sha256=TRUTH_SHA,
    )


def _reference_doc() -> tuple[dict, TargetFiles]:
    """A valid reference target: ref.truth note 0 starts 50 ms before it."""
    reference_truth = TruthTake(
        audio="ref.wav", checked_by="humain", notes=(SungNote(67, 1.2, 0.6),)
    )
    files = TargetFiles(
        audio="take.wav",
        truth="take.truth.json",
        audio_sha256=AUDIO_SHA,
        truth_sha256=TRUTH_SHA,
        reference_truth=reference_truth,
        reference_truth_sha256="c" * 64,
        reference_audio_sha256="d" * 64,
    )
    doc = _doc()
    doc["reference"].update(
        {
            "take": "ref.wav",
            "take_sha256": "d" * 64,
            "truth": "ref.truth.json",
            "truth_sha256": "c" * 64,
            "alignment": {"offset_s": 0.05, "tolerance_ms": 30},
        }
    )
    doc["notes"][1]["source"] = "reference"
    doc["notes"][1]["reference_note_index"] = 0
    doc["notes"][1]["target_hz"] = target_hz(67, 0.0, 440.0)
    return doc, files


def _errors(
    doc: dict,
    truth: TruthTake | None = None,
    files: TargetFiles | None = None,
) -> list[str]:
    return list(validate_targets(doc, truth or _truth(), files or _files()).errors)


def test_a_valid_file_passes_with_no_warning():
    report = validate_targets(_doc(), _truth(), _files())
    assert report.valid
    assert report.errors == ()
    assert report.warnings == ()


def test_the_root_and_the_format_are_closed():
    assert list(validate_targets([], _truth(), _files()).errors) == ["objet JSON attendu"]
    assert any("format" in error for error in _errors(_doc() | {"format": "v2m-targets/2"}))
    assert any(
        "champ(s) inconnu(s)" in error
        for error in _errors(_doc() | {"comment": "draft"})
    )


def test_the_hashes_must_be_64_hex_and_match_the_files():
    assert any(
        "64 hexadécimaux" in error
        for error in _errors(_doc() | {"take_sha256": "abc"})
    )
    assert any(
        "empreinte différente" in error
        for error in _errors(_doc() | {"truth_sha256": "c" * 64})
    )
    assert any(
        "autre.wav" in error
        for error in _errors(_doc() | {"take": "autre.wav"})
    )


def test_the_second_listener_must_exist_and_differ_from_the_annotator():
    assert any(
        "reviewed_by" in error
        for error in _errors(_doc() | {"reviewed_by": ""})
    )
    assert any(
        "reviewed_by" in error
        for error in _errors(_doc() | {"reviewed_by": "AB"})
    )
    assert any(
        "checked_by" in error
        for error in _errors(_doc() | {"checked_by": "machine"})
    )
    assert any(
        "annotator" in error
        for error in _errors(_doc() | {"annotator": ""})
    )


def test_the_notes_must_be_one_per_truth_note_in_the_same_order():
    short = _doc()
    short["notes"] = short["notes"][:1]
    assert any("1 entrées pour 2" in error for error in _errors(short))

    swapped = _doc()
    swapped["notes"][0]["index"] = 1
    assert any("index" in error for error in _errors(swapped))


def test_boundaries_and_labels_are_copied_from_the_truth():
    late = _doc()
    late["notes"][0]["start"] = 0.503  # 3 ms late
    assert any("plus de 1 ms" in error for error in _errors(late))

    early = _doc()
    early["notes"][0]["end"] = 1.098  # 2 ms short
    assert any("plus de 1 ms" in error for error in _errors(early))

    wrong_label = _doc()
    wrong_label["notes"][0]["label_midi"] = 65
    assert any("label_midi 65" in error for error in _errors(wrong_label))


def test_the_target_is_bounded_and_correct_requires_one():
    null = _doc()
    null["notes"][0]["target_cents"] = None
    assert any("sans target_cents" in error for error in _errors(null))

    beyond = _doc()
    beyond["notes"][0]["target_cents"] = 100.0
    assert any("invalide" in error for error in _errors(beyond))

    non_finite = _doc()
    non_finite["notes"][0]["target_cents"] = float("nan")
    assert any("invalide" in error for error in _errors(non_finite))

    edge = _doc()
    edge["notes"][0]["target_cents"] = 99.9
    edge["reviewed_notes"] = [0, 1]
    assert validate_targets(edge, _truth(), _files()).valid


def test_keep_and_freeze_need_a_reason():
    for action in ("keep", "freeze"):
        doc = _doc()
        doc["notes"][1]["action"] = action
        doc["notes"][1]["reason"] = ""
        assert any(
            f"reason obligatoire pour {action}" in error for error in _errors(doc)
        )


def test_a_user_target_needs_a_non_empty_reason():
    doc = _doc()
    doc["notes"][0]["source"] = "user"
    doc["notes"][0]["reason"] = "  "
    assert any("source « user »" in error for error in _errors(doc))

    doc["notes"][0]["reason"] = "third intentionally low"
    assert validate_targets(doc, _truth(), _files()).valid


def test_a_reference_target_needs_its_block_and_its_files():
    doc = _doc()
    doc["notes"][1]["source"] = "reference"
    doc["notes"][1]["reference_note_index"] = 0
    doc["notes"][1]["target_hz"] = 392.0
    assert any("reference" in error for error in _errors(doc))

    doc, files = _reference_doc()
    assert validate_targets(doc, _truth(), files).valid

    # 1 cent of disagreement between the two spellings refuses the target
    doc, files = _reference_doc()
    doc["notes"][1]["target_hz"] *= 2.0 ** (1.0 / 1200.0)
    assert any("target_hz" in error for error in _errors(doc, files=files))

    # an index outside the reference truth is named
    doc, files = _reference_doc()
    doc["notes"][1]["reference_note_index"] = 3
    assert any("hors de la vérité" in error for error in _errors(doc, files=files))

    # a reference note that starts 200 ms away breaks the 30 ms alignment
    doc, files = _reference_doc()
    doc["reference"]["alignment"] = {"offset_s": 0.25, "tolerance_ms": 30}
    assert any("tolérance" in error for error in _errors(doc, files=files))


def test_a_broken_reference_number_is_refused_without_a_crash():
    """A negative target_hz or a zero a4 is a value error, never a math crash."""
    doc, files = _reference_doc()
    doc["notes"][1]["target_hz"] = -100.0
    assert any("reference" in error for error in _errors(doc, files=files))

    doc, files = _reference_doc()
    doc["reference"]["a4_hz"] = 0.0
    assert any("a4_hz" in error for error in _errors(doc, files=files))


def test_every_closed_object_refuses_an_unknown_field():
    top = _doc()
    top["extra"] = 1
    assert any("champ(s) inconnu(s)" in error for error in _errors(top))

    note = _doc()
    note["notes"][0]["vibrato_text"] = "large"
    assert any("champ(s) inconnu(s)" in error for error in _errors(note))

    vibrato = _doc()
    vibrato["notes"][0]["vibrato"]["depth"] = 1.0
    assert any("champ(s) inconnu(s)" in error for error in _errors(vibrato))

    reference = _doc()
    reference["reference"]["mode"] = "equal temperament"
    assert any("champ(s) inconnu(s)" in error for error in _errors(reference))


def test_presence_and_rate_must_agree():
    missing_rate = _doc()
    missing_rate["notes"][0]["vibrato"] = {
        "present": True,
        "peak_to_peak_cents": 40.0,
        "rate_hz": None,
        "intent": "natural",
    }
    assert any("incompatible" in error for error in _errors(missing_rate))

    hidden_rate = _doc()
    hidden_rate["notes"][0]["vibrato"] = {
        "present": False,
        "peak_to_peak_cents": 0.0,
        "rate_hz": 5.0,
        "intent": "none",
    }
    assert any("incompatible" in error for error in _errors(hidden_rate))

    negative = _doc()
    negative["notes"][0]["vibrato"] = {
        "present": True,
        "peak_to_peak_cents": -10.0,
        "rate_hz": 5.0,
        "intent": "natural",
    }
    assert any("positif" in error for error in _errors(negative))


def test_the_review_must_cover_keep_freeze_and_targets_at_fifty_cents():
    keep = _doc()
    keep["notes"][1]["action"] = "keep"
    keep["notes"][1]["reason"] = "expressive"
    keep["reviewed_notes"] = [0]
    assert any("non relues [1]" in error for error in _errors(keep))

    far = _doc()
    far["notes"][0]["target_cents"] = -50.0
    far["reviewed_notes"] = [1]
    assert any("non relues [0]" in error for error in _errors(far))

    review_list = _doc() | {"reviewed_notes": "all"}
    assert any("liste d'entiers" in error for error in _errors(review_list))


def test_a_measured_a4_must_follow_the_offset():
    doc = _doc()
    doc["reference"] = {
        "a4_hz": 442.04,
        "method": "measured",
        "tuning_offset_cents": 8.0,
    }
    assert validate_targets(doc, _truth(), _files()).valid

    doc["reference"]["a4_hz"] = 442.0
    assert any("0,01 Hz" in error for error in _errors(doc))


def test_warnings_never_refuse_a_file():
    far = _doc()
    far["notes"][0]["target_cents"] = 60.0
    report = validate_targets(far, _truth(), _files())
    assert report.valid
    assert any("au-delà de ±50" in warning for warning in report.warnings)

    low = _doc()
    low["notes"][0]["confidence"] = "low"
    report = validate_targets(low, _truth(), _files())
    assert report.valid
    assert any("low" in warning for warning in report.warnings)

    wide = _doc()
    wide["notes"][0]["vibrato"] = {
        "present": True,
        "peak_to_peak_cents": 120.0,
        "rate_hz": 9.0,
        "intent": "ornament",
    }
    report = validate_targets(wide, _truth(), _files())
    assert report.valid
    assert any("crête à crête" in warning for warning in report.warnings)
    assert any("Hz" in warning for warning in report.warnings)

    silent = _doc()
    silent["notes"][0]["vibrato"] = {
        "present": False,
        "peak_to_peak_cents": 20.0,
        "rate_hz": None,
        "intent": "none",
    }
    report = validate_targets(silent, _truth(), _files())
    assert report.valid
    assert any("marqué absent" in warning for warning in report.warnings)


def test_the_exact_time_boundaries_are_inclusive():
    one_ms = _doc()
    one_ms["notes"][0]["start"] = 0.501  # exactly 1 ms late
    assert validate_targets(one_ms, _truth(), _files()).valid

    doc, files = _reference_doc()
    doc["reference"]["alignment"] = {"offset_s": 0.08, "tolerance_ms": 30}
    report = validate_targets(doc, _truth(), files)
    assert report.valid, report.errors  # exactly 30 ms away


def test_the_target_hz_formula_uses_the_take_reference():
    assert target_hz(69, 0.0, 440.0) == pytest.approx(440.0)
    assert target_hz(64, 0.0, 440.0) == pytest.approx(329.63, abs=0.01)
    assert target_hz(67, 20.0, 442.0) == pytest.approx(
        442.0 * 2.0 ** ((67 - 69) / 12.0 + 20.0 / 1200.0)
    )


def test_load_targets_binds_the_document_to_its_neighbouring_files(tmp_path):
    audio = tmp_path / "take.wav"
    audio.write_bytes(b"RIFF-not-read-by-the-loader")
    truth_path = tmp_path / "take.truth.json"
    write_truth(
        truth_path,
        name="take",
        audio="take.wav",
        recorded="2026-12-09",
        checked_by="humain",
        notes=[
            {"midi": 64, "start": 0.5, "end": 1.1},
            {"midi": 67, "start": 1.25, "end": 1.9},
        ],
    )
    doc = _doc()
    doc["take_sha256"] = sha256_file(audio)
    doc["truth_sha256"] = sha256_file(truth_path)
    targets_path = tmp_path / "take.targets.json"
    targets_path.write_text(json.dumps(doc), encoding="utf-8")

    take = load_targets(targets_path)
    assert take.take == "take.wav"
    assert take.reference.a4_hz == 440.0
    assert take.notes[0] == TargetNote(
        index=0,
        start=0.5,
        end=1.1,
        label_midi=64,
        source="score",
        target_cents=0.0,
        action="correct",
        reason="",
        confidence="high",
        vibrato=Vibrato(False, 0.0, None, "none"),
    )
    assert take.warnings == ()
    assert isinstance(take.reference, Reference)
    assert isinstance(take, TargetTake)

    doc["truth_sha256"] = "0" * 64
    targets_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(TargetError, match="empreinte"):
        load_targets(targets_path)


def test_load_targets_names_a_missing_file(tmp_path):
    targets_path = tmp_path / "take.targets.json"
    targets_path.write_text(json.dumps(_doc()), encoding="utf-8")
    with pytest.raises(TargetError, match="introuvable"):
        load_targets(targets_path)

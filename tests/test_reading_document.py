"""The ONE acceptance rule for the frozen exported reading document.

The format is frozen (`report.py` writes it); these tests pin the reader
the three adapters share on the five facts a hand-edited or old document
can disagree about: absent confidence, zero-length notes, out-of-range
MIDI, non-finite timing and the duration rule. The adapter tests prove the
same document gets the same verdict through the archive, the companion and
the phrase comparison — each keeps its own error vocabulary, never its own
row rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from v2m.core.companion import BadCompare, _exported_reading
from v2m.core.phrase import compare_reports, compare_take_files
from v2m.core.reading_archives import parse_reading_report
from v2m.core.reading_document import (
    DEFAULT_BPM,
    InvalidReading,
    read_reading_document,
)


def _row(**overrides) -> dict:
    row = {"start_s": 0.0, "end_s": 1.0, "midi": 60}
    row.update(overrides)
    return row


def _payload(rows=None, **overrides) -> dict:
    payload = {"notes": [_row()] if rows is None else rows}
    payload.update(overrides)
    return payload


def _write(tmp_path: Path, payload) -> Path:
    path = tmp_path / "reading.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- the five divergences, one rule -----------------------------------------


def test_an_absent_confidence_is_zero_not_one(tmp_path):
    """Absent evidence is not certainty; the archive's conservative value wins."""
    payload = _payload()
    document = read_reading_document(payload)
    assert document.notes[0].confidence == 0.0
    assert document.notes[0].strength == 0.0
    archived = parse_reading_report(_write(tmp_path, payload))
    assert archived is not None and archived.notes[0].confidence == 0.0
    assert _exported_reading(payload).notes[0].confidence == 0.0
    # the phrase adapter keeps the caller's line (it never renders confidence),
    # but the line was ACCEPTED, not silently dropped
    assert compare_reports(payload, payload).notes_a == payload["notes"]


def test_a_present_confidence_and_strength_are_kept():
    document = read_reading_document(_payload([_row(confidence=0.8, strength=0.4)]))
    assert document.notes[0].confidence == pytest.approx(0.8)
    assert document.notes[0].strength == pytest.approx(0.4)


def test_a_zero_length_note_is_a_row(tmp_path):
    """The frozen archive already accepts `end == start`; the reader keeps it."""
    payload = _payload([_row(start_s=1.0, end_s=1.0)])
    document = read_reading_document(payload)
    assert document.notes[0].duration == 0.0
    assert document.duration_s == 1.0
    archived = parse_reading_report(_write(tmp_path, payload))
    assert archived is not None
    assert archived.notes[0].duration == 0.0
    exported = _exported_reading(payload)
    assert exported.notes[0].duration == 0.0
    assert compare_reports(payload, payload).notes_a[0]["start_s"] == 1.0


def test_an_out_of_range_midi_is_refused_everywhere(tmp_path):
    payload = _payload([_row(midi=128)])
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(payload)
    assert exc.value.field == "midi"
    assert parse_reading_report(_write(tmp_path, payload)) is None
    with pytest.raises(BadCompare) as bad:
        _exported_reading(payload)
    assert bad.value.code == "exported"
    # the phrase adapter keeps its lines; a refused document has none
    assert compare_reports(payload, _payload()).notes_a == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start_s", float("nan")),
        ("start_s", float("inf")),
        ("end_s", float("nan")),
        ("end_s", float("inf")),
    ],
)
def test_non_finite_timing_is_refused_everywhere(tmp_path, field, value):
    row = _row()
    row[field] = value
    payload = _payload([row])
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(payload)
    assert exc.value.field == field
    assert parse_reading_report(_write(tmp_path, payload)) is None
    with pytest.raises(BadCompare):
        _exported_reading(payload)
    assert compare_reports(payload, _payload()).notes_a == []


def test_duration_extends_to_the_last_note_for_both_typed_readers(tmp_path):
    """A document that understates its length cannot truncate the last note."""
    payload = _payload([_row(start_s=0.0, end_s=2.5)], duration_s=0.5)
    assert read_reading_document(payload).duration_s == 2.5
    archived = parse_reading_report(_write(tmp_path, payload))
    assert archived is not None and archived.duration_s == 2.5
    assert _exported_reading(payload).duration_s == 2.5


# --- the rule's remaining fields --------------------------------------------


def test_a_document_without_a_usable_tempo_falls_back_to_120():
    for tempo in (None, {}, {"bpm": 0}, {"bpm": -1}, {"bpm": "90"}, {"bpm": float("nan")}):
        payload = _payload()
        if tempo is not None:
            payload["tempo"] = tempo
        assert read_reading_document(payload).bpm == DEFAULT_BPM


def test_a_usable_tempo_is_kept():
    assert read_reading_document(_payload(tempo={"bpm": 87.5})).bpm == 87.5


def test_a_present_duration_longer_than_the_notes_is_kept():
    assert read_reading_document(_payload(duration_s=5.0)).duration_s == 5.0


def test_an_empty_document_is_allowed_and_keeps_its_declared_length():
    document = read_reading_document({"notes": [], "duration_s": 2.0})
    assert document.notes == ()
    assert document.duration_s == 2.0
    assert document.n_notes == 0


def test_a_negative_duration_is_refused():
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload(duration_s=-0.1))
    assert exc.value.field == "duration_s"


def test_a_non_finite_duration_is_refused():
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload(duration_s=float("inf")))
    assert exc.value.field == "duration_s"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "not a document",
        {},
        {"notes": "not a list"},
        {"notes": [1]},
        {"notes": [{}]},
        {"notes": [{"start_s": 0.0, "midi": 60}]},
    ],
)
def test_a_malformed_document_is_refused(payload):
    with pytest.raises(InvalidReading):
        read_reading_document(payload)


def test_a_negative_start_is_refused():
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload([_row(start_s=-0.1)]))
    assert exc.value.field == "start_s"


def test_reversed_timing_is_refused():
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload([_row(start_s=1.0, end_s=0.9)]))
    assert exc.value.field == "end_s"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "0.5"])
def test_timing_must_be_a_finite_number(value):
    with pytest.raises(InvalidReading):
        read_reading_document(_payload([_row(start_s=value)]))


@pytest.mark.parametrize("value", [True, "60", 60.0, -1, 128])
def test_midi_must_be_an_int_in_range(value):
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload([_row(midi=value)]))
    assert exc.value.field == "midi"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "0.9"])
def test_confidence_must_be_a_finite_number(value):
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload([_row(confidence=value)]))
    assert exc.value.field == "confidence"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "0.4"])
def test_strength_must_be_a_finite_number(value):
    with pytest.raises(InvalidReading) as exc:
        read_reading_document(_payload([_row(strength=value)]))
    assert exc.value.field == "strength"


# --- the adapters keep their own refusal vocabulary -------------------------


def test_the_companion_still_refuses_an_empty_exported_reading():
    with pytest.raises(BadCompare) as exc:
        _exported_reading({"notes": []})
    assert exc.value.code == "exported"


def test_the_phrase_adapter_keeps_the_caller_lines_and_orders_them():
    a = {
        "notes": [
            {"start_s": 0.9, "end_s": 1.3, "midi": 62, "figure": "N"},
            {"start_s": 0.2, "end_s": 0.6, "midi": 60},
        ],
        "tempo": {"bpm": 90.0},
    }
    b = {"notes": [{"start_s": 0.2, "end_s": 0.6, "midi": 60}], "tempo": {"bpm": 90.0}}
    comparison = compare_reports(a, b)
    assert [row["start_s"] for row in comparison.notes_a] == [0.2, 0.9]
    assert comparison.notes_a[1]["figure"] == "N"


def test_compare_take_files_names_a_document_with_one_bad_row_as_unreadable(tmp_path):
    good = _write(tmp_path, _payload())
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(
        json.dumps(_payload([_row(), _row(midi=200)])), encoding="utf-8"
    )
    assert compare_take_files(good, bad_path) is None
    assert compare_take_files(good, good) is not None


# --- the document keeps its caller rows for the phrase adapter ---------------


def test_rows_are_the_callers_dicts_in_document_order():
    first = _row(start_s=0.9, end_s=1.3, midi=62, figure="N")
    second = _row(start_s=0.2, end_s=0.6, midi=60)
    document = read_reading_document(_payload([first, second]))
    assert document.rows == (first, second)
    assert document.rows[0] is first
    assert [note.start for note in document.notes] == [0.9, 0.2]


def test_phrase_reads_the_validated_rows_without_a_second_notes_read():
    class Tracked(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.notes_reads = 0

        def get(self, key, default=None):
            if key == "notes":
                self.notes_reads += 1
            return super().get(key, default)

        def __getitem__(self, key):
            if key == "notes":
                self.notes_reads += 1
            return super().__getitem__(key)

    a = Tracked(_payload([_row(start_s=0.2, midi=62)]))
    b = _payload([_row(start_s=0.2, midi=62)])
    comparison = compare_reports(a, b)
    assert a.notes_reads == 1
    assert comparison.notes_a == [_row(start_s=0.2, midi=62)]


def test_a_refused_side_keeps_its_lines_out_of_the_comparison():
    good = _payload([_row(start_s=0.2, midi=60), _row(start_s=1.0, end_s=1.4, midi=62)])
    bad = _payload([_row(midi=128)])
    comparison = compare_reports(bad, good)
    assert comparison.notes_a == []
    assert comparison.notes_b == good["notes"]
    assert comparison.bpm_a == DEFAULT_BPM
    assert comparison.bpm_b == DEFAULT_BPM


# --- the shared field rules are a stdlib leaf ---------------------------------


def test_the_leaf_owns_the_row_rule_and_reading_document_reexports_it():
    from v2m.core.reading_rules import InvalidReading as RulesError
    from v2m.core.reading_rules import note_row

    assert RulesError is InvalidReading
    row = note_row({"start_s": 0, "end_s": 1, "midi": 60})
    assert (row.start_s, row.end_s, row.midi) == (0.0, 1.0, 60)
    assert row.confidence == 0.0 and row.strength == 0.0
    with pytest.raises(RulesError) as exc:
        note_row({"start_s": True, "end_s": 1, "midi": 60})
    assert exc.value.field == "start_s"

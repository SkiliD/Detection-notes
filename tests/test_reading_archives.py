"""A take's stored reading archives, Qt-free: `core.reading_archives`.

The compare panel offers two immutable readings of the same take, and a
report that cannot describe a reading must never reach it. These tests
write the folders the export writes and read them back with no window, so
a rule that drifts — a reversed timing row, a missing tempo, `v10` sorted
before `v2` — names this module instead of a GUI test.
"""

from __future__ import annotations

import json
from pathlib import Path

from v2m.core import takes
from v2m.core.reading_archives import (
    archive_candidates,
    parse_reading_report,
    read_archived_readings,
)
from v2m.core.reading_document import DEFAULT_BPM

STEM = "live_20260101_120000"


def _report(midis=(60, 64), *, duration: float = 2.0, bpm: float = 90.0) -> dict:
    notes = [
        {"start_s": float(i), "end_s": 0.5 + i, "midi": midi, "confidence": 0.9}
        for i, midi in enumerate(midis)
    ]
    return {"duration_s": duration, "notes": notes, "tempo": {"bpm": bpm}}


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")
    return path


def _take(tmp_path: Path) -> Path:
    take_dir = tmp_path / STEM
    take_dir.mkdir()
    return take_dir


def test_a_take_that_never_exported_has_no_candidates(tmp_path):
    take_dir = _take(tmp_path)
    assert archive_candidates(None, STEM) == []
    assert archive_candidates(take_dir, None) == []
    assert read_archived_readings(take_dir, STEM) == []


def test_the_automatic_archive_is_read_first(tmp_path):
    take_dir = _take(tmp_path)
    automatic = _write(takes.automatic_reading_dir(take_dir) / f"{STEM}.json", _report())
    readings = read_archived_readings(take_dir, STEM)
    assert [(r.kind, r.version) for r in readings] == [("automatic", None)]
    assert [note.midi for note in readings[0].result.notes] == [60, 64]
    assert archive_candidates(take_dir, STEM) == [("automatic", None, automatic)]


def test_corrected_versions_sort_by_number_not_by_string(tmp_path):
    take_dir = _take(tmp_path)
    for version in (10, 2, 1):
        folder = takes.corrected_reading_dir(take_dir, version)
        _write(folder / f"{STEM}.json", _report((60 + version,)))
    readings = read_archived_readings(take_dir, STEM)
    assert [r.version for r in readings] == [1, 2, 10]


def test_an_unreadable_report_is_skipped_while_the_others_are_kept(tmp_path):
    take_dir = _take(tmp_path)
    _write(takes.automatic_reading_dir(take_dir) / f"{STEM}.json", "{not json")
    _write(takes.corrected_reading_dir(take_dir, 1) / f"{STEM}.json", _report())
    readings = read_archived_readings(take_dir, STEM)
    assert [r.kind for r in readings] == ["corrected"]


def test_a_report_that_is_not_a_reading_document_is_refused(tmp_path):
    take_dir = _take(tmp_path)
    _write(takes.automatic_reading_dir(take_dir) / f"{STEM}.json", {"notes": "not-a-list"})
    assert read_archived_readings(take_dir, STEM) == []


def test_a_note_row_with_reversed_timing_removes_the_whole_archive(tmp_path):
    payload = _report()
    payload["notes"][1]["end_s"] = payload["notes"][1]["start_s"] - 0.1
    path = _write(tmp_path / "reversed.json", payload)
    assert parse_reading_report(path) is None


def test_a_missing_tempo_falls_back_and_the_duration_covers_the_last_note(tmp_path):
    payload = _report(duration=0.1)
    del payload["tempo"]
    result = parse_reading_report(_write(tmp_path / "no-tempo.json", payload))
    assert result is not None and result.grid is not None
    assert result.grid.bpm == DEFAULT_BPM
    assert result.duration_s == max(note.end for note in result.notes)


def test_an_unusable_tempo_falls_back_to_the_default(tmp_path):
    payload = _report(bpm=0.0)
    result = parse_reading_report(_write(tmp_path / "zero-bpm.json", payload))
    assert result is not None and result.grid is not None
    assert result.grid.bpm == DEFAULT_BPM


def test_a_negative_document_duration_is_refused(tmp_path):
    """A negative duration is not a short take, it is a corrupt document.

    The unified reader refuses it instead of trusting `max(duration, notes)`
    to bury the contradiction; the no-tempo test above pins the legitimate
    case (a SMALL non-negative duration is lifted to the last note).
    """
    payload = _report(midis=(60,), duration=-5.0)
    assert parse_reading_report(_write(tmp_path / "negative.json", payload)) is None


def test_a_non_finite_note_is_refused(tmp_path):
    payload = _report()
    payload["notes"][0]["end_s"] = float("nan")
    assert parse_reading_report(_write(tmp_path / "nan.json", payload)) is None

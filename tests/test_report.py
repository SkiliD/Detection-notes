"""The JSON report's payload, tested where it is built.

`chord.alternatives` is a label list existing readers already parse. The
report adds `alternative_scores` beside it, index-for-index, so the runner-up
gap (`chord.score - max(alternative_scores)`, `chord_margin`'s own rule) can
be rebuilt from an export without changing the old field's type. The per-window
candidates carry their own score beside the label; a merged progression span
keeps its label-only shape because it has no single candidate score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from v2m.core.chords import (
    ChordCandidate,
    ChordResult,
    chord_margin,
    detect_chords,
)
from v2m.core.grid import BeatGrid, Meter
from v2m.core.keys import KeyCandidate, KeyResult
from v2m.core.notes import Note
from v2m.core.pipeline import AnalysisResult
from v2m.core.report import export_result, report_dict
from v2m.core.tempo import TempoResult


def _result() -> AnalysisResult:
    """A minimal but REAL result the report can serialize (tempo + key + grid)."""
    return AnalysisResult(
        source="synthetic",
        duration_s=2.0,
        notes=[Note(0.2, 0.7, 60, 0.9), Note(0.8, 1.2, 64, 0.9)],
        tempo=TempoResult(bpm=120.0, beats=np.arange(0.0, 2.0, 0.5)),
        key=KeyResult(KeyCandidate("C", "major", 0.9), []),
        grid=BeatGrid(120.0),
    )


def test_chord_alternative_scores_make_the_exported_gap_reconstructible(tmp_path):
    """The JSON keeps the labels AND carries the scores beside them.

    The alternatives are deliberately unsorted: the gap must use the best
    rival, not [0]. Five decimals pin that the export keeps the scores it was
    given — a four-decimal round-trip would fail this test.
    """
    result = _result()
    chord = ChordResult(
        ChordCandidate("C", "", 0.74213),
        [ChordCandidate("E", "m", 0.68127), ChordCandidate("A", "m", 0.68573)],
    )
    result.chord = chord
    stem = tmp_path / "take"

    returned = export_result(result, stem)
    exported = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))

    assert returned["chord"] == exported["chord"]
    assert exported["chord"] == {
        "label": "C",
        "score": 0.74213,
        "alternatives": ["Em", "Am"],
        "alternative_scores": [0.68127, 0.68573],
    }
    reconstructed = exported["chord"]["score"] - max(
        exported["chord"]["alternative_scores"]
    )
    assert reconstructed == pytest.approx(chord_margin(chord), abs=1e-12)


def test_the_detector_chord_scores_reach_the_report_untouched():
    """The detector path, not only the writer, keeps its own rival scores."""
    detected = detect_chords(
        [
            Note(start=0.0, end=1.0, midi=60, confidence=0.9),
            Note(start=0.0, end=1.0, midi=64, confidence=0.9),
            Note(start=0.0, end=1.0, midi=67, confidence=0.9),
            Note(start=0.0, end=1.0, midi=69, confidence=0.4),
        ]
    )
    assert detected is not None and detected.alternatives
    result = _result()
    result.chord = detected

    reported = report_dict(result)["chord"]

    assert reported["alternatives"] == [c.label for c in detected.alternatives]
    assert reported["alternative_scores"] == [c.score for c in detected.alternatives]


def test_an_ambiguous_tuning_offset_is_published_only_when_true():
    """An unambiguous export stays byte-identical: no new false key."""
    result = _result()
    assert "tuning_offset_ambiguous" not in report_dict(result)

    result.tuning_offset_st = 0.45
    result.tuning_offset_ambiguous = True
    reported = report_dict(result)

    assert reported["tuning_offset_cents"] == 45.0
    assert reported["tuning_offset_ambiguous"] is True


def test_a_chord_without_alternatives_exports_an_empty_score_list():
    """No rival means no score to read, never a missing key or a fake zero."""
    result = _result()
    result.chord = ChordResult(ChordCandidate("C", "", 0.90), [])

    assert report_dict(result)["chord"] == {
        "label": "C",
        "score": 0.90,
        "alternatives": [],
        "alternative_scores": [],
    }


def test_segment_candidates_carry_their_scores():
    """A window is one real candidate, so its score is published."""
    result = _result()
    result.chord_segments = [(0.0, 2.0, ChordCandidate("C", "", 0.75123))]

    assert report_dict(result)["chord_segments"] == [
        {
            "start_s": 0.0,
            "end_s": 2.0,
            "label": "C",
            "score": 0.75123,
        }
    ]


def test_a_merged_progression_span_stays_label_only():
    """A span covering several measures has no single candidate score."""
    result = _result()
    result.chord_progression = [(1, 3, ChordCandidate("C", "", 0.75123))]

    assert report_dict(result)["chord_progression"] == [
        {"measures": [1, 3], "label": "C"}
    ]


def test_detected_segment_scores_reach_the_report_untouched():
    """The 2 s segment path, not only the writer, keeps its candidate score."""
    from v2m.core.chords import detect_chord_segments

    notes = [
        Note(start=0.0, end=1.0, midi=60, confidence=0.9),
        Note(start=0.0, end=1.0, midi=64, confidence=0.9),
        Note(start=0.0, end=1.0, midi=67, confidence=0.9),
    ]
    segments = detect_chord_segments(notes)
    assert segments
    result = _result()
    result.chord_segments = segments

    reported = report_dict(result)["chord_segments"]

    assert [entry["score"] for entry in reported] == [c.score for _, _, c in segments]
    assert [entry["label"] for entry in reported] == [c.label for _, _, c in segments]


def test_a_detected_merged_progression_span_exports_no_single_score():
    """The merge and the report agree: a 1-3 span keeps only its label."""
    from v2m.core.chords import detect_chord_progression

    notes = [
        Note(start=start, end=start + 0.4, midi=midi, confidence=0.9)
        for start in (0.0, 2.0)
        for midi in (60, 64, 67)
    ]
    grid = BeatGrid(120.0, Meter(4, 4))
    progression = detect_chord_progression(notes, grid, 2)
    assert [(m0, m1) for m0, m1, _c in progression] == [(1, 3)]

    result = _result()
    result.chord_progression = progression

    assert report_dict(result)["chord_progression"] == [
        {"measures": [1, 3], "label": progression[0][2].label}
    ]

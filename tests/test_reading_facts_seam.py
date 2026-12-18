"""One reading, two readers: the seam that keeps them from drifting.

`pipeline.interpret_observation` (a fresh take) and `edits.refresh_result_facts`
(a retouched one) must derive the SAME facts from the same notes — key,
chords, grid, figures, meter, rests. The regression this guards: a retouched
take silently lost the `breath` the analysis had heard, because its rebuild
called the derivation primitives directly and without evidence.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from v2m.core import edits, pipeline, reading_facts

# The derivation primitives. `core.reading_facts` owns them; a reader calling
# one itself is exactly how the two paths drifted apart.
OWNED = (
    "detect_key",
    "snap_to_key",
    "detect_chords",
    "detect_chord_segments",
    "detect_chord_progression",
    "label_notes",
    "detect_meter",
    "detect_rests",
)


@pytest.mark.parametrize("module", [pipeline, edits], ids=["pipeline", "edits"])
def test_a_reader_imports_no_derivation_primitive(module):
    leaked = [name for name in OWNED if hasattr(module, name)]
    assert leaked == [], f"{module.__name__} derives facts itself: {leaked}"


@pytest.mark.parametrize("module", [pipeline, edits], ids=["pipeline", "edits"])
def test_a_reader_calls_the_reading_exactly_once(module):
    tree = ast.parse(inspect.getsource(module))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "facts_from_notes"
    ]
    assert len(calls) == 1


@pytest.mark.parametrize("module", [pipeline, edits], ids=["pipeline", "edits"])
def test_a_reader_projects_the_facts_through_one_method(module):
    tree = ast.parse(inspect.getsource(module))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "apply_to"
    ]
    assert len(calls) == 1


def test_apply_to_writes_the_ten_derived_fields_and_leaves_the_rest_alone():
    from v2m.core.pipeline import AnalysisResult
    from v2m.core.reading_facts import ReadingFacts

    key = object()
    chord = object()
    chord_segments = [object()]
    grid = object()
    meter = object()
    positions = [(1, 0.5)]
    progression = [(0, 1, object())]
    rests = [object()]
    degraded = ("rests",)
    facts = ReadingFacts(
        key=key,
        chord=chord,
        chord_segments=chord_segments,
        grid=grid,
        meter=meter,
        positions=positions,
        num_measures=3,
        progression=progression,
        rests=rests,
        degraded=degraded,
    )
    notes = [object()]
    tempo = object()
    pitch = object()
    observation = object()
    raw_notes = [object()]
    result = AnalysisResult(
        source="take.wav",
        duration_s=5.0,
        notes=notes,
        tempo=tempo,
        key=None,
        pitch=pitch,
        observation=observation,
        raw_notes=raw_notes,
        manual_pitch_corrections=True,
        live_vs_final={"live": 1, "final": 1},
    )

    facts.apply_to(result)

    assert result.key is key
    assert result.chord is chord
    assert result.chord_segments is chord_segments
    assert result.grid is grid
    assert result.meter is meter
    assert result.note_positions is positions
    assert result.num_measures == 3
    assert result.chord_progression is progression
    assert result.rests is rests
    assert result.degraded == degraded
    assert result.source == "take.wav"
    assert result.duration_s == 5.0
    assert result.notes is notes
    assert result.tempo is tempo
    assert result.pitch is pitch
    assert result.observation is observation
    assert result.raw_notes is raw_notes
    assert result.manual_pitch_corrections is True
    assert result.live_vs_final == {"live": 1, "final": 1}


def test_the_reading_itself_owns_every_primitive():
    for name in OWNED:
        assert hasattr(reading_facts, name), name


def test_a_failed_rest_pass_reaches_the_result_and_the_report(monkeypatch):
    """The degradation travels through the REAL analysis, not a hand-set field.

    Rest detection raises inside `analyze_signal`'s own reading: the take
    still comes back with its notes, its `degraded` names the lost fact, and
    the report publishes it. A reader of the JSON learns the score carries no
    rests, instead of finding none and believing the singer never rested.
    """
    import numpy as np
    from conftest import SR, silence, sine_note

    from v2m.core.pipeline import analyze_signal
    from v2m.core.report import report_dict

    def boom(*args, **kwargs):
        raise ValueError("synthetic rest failure")

    monkeypatch.setattr(reading_facts, "detect_rests", boom)
    y = np.concatenate([sine_note(220.0, 0.5), silence(0.1), sine_note(261.63, 0.5)])
    result = analyze_signal(y, SR, source="synthetic")

    assert result.notes, "the take must survive the lost rest pass"
    assert result.rests == []
    assert result.degraded == ("rests",)
    assert report_dict(result)["degraded"] == ["rests"]


def test_a_retouch_keeps_the_degradation_visible(monkeypatch):
    """A retouch re-derives the facts on the SAME reading path.

    `refresh_result_facts` asks `reading_facts`, so a rest pass that fails
    during the edit lands on the result and in the report exactly as it does
    on a fresh analysis. The clean take first proves the field was empty
    before the edit, not carried over from the build.
    """
    import numpy as np
    from conftest import SR, silence, sine_note

    from v2m.core.edits import correct_note_pitch
    from v2m.core.pipeline import analyze_signal
    from v2m.core.report import report_dict

    y = np.concatenate([sine_note(220.0, 0.5), silence(0.1), sine_note(261.63, 0.5)])
    result = analyze_signal(y, SR, source="synthetic")
    assert result.degraded == ()

    def boom(*args, **kwargs):
        raise AttributeError("synthetic rest failure")

    monkeypatch.setattr(reading_facts, "detect_rests", boom)
    correct_note_pitch(result, 0, result.notes[0].midi)

    assert result.rests == []
    assert result.degraded == ("rests",)
    assert report_dict(result)["degraded"] == ["rests"]


def test_a_failing_rest_detection_is_reported_not_silent(monkeypatch):
    # facts_from_notes degrades to rests=[] when detect_rests raises, and the
    # returned value NAMES the lost derivation so it can reach the result
    import v2m.core.reading_facts as rf
    from v2m.core.notes import Note
    from v2m.core.tempo import TempoResult

    def boom(*args, **kwargs):
        raise TypeError("synthetic rest failure")

    monkeypatch.setattr(rf, "detect_rests", boom)
    facts = rf.facts_from_notes(
        [Note(start=0.0, end=0.5, midi=60, confidence=0.9)], TempoResult(bpm=120.0, beats=[])
    )
    assert facts.rests == []
    assert facts.degraded == ("rests",)
    assert not hasattr(rf, "rests_failures")  # a module counter told nobody

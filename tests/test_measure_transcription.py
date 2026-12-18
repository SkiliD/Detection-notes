"""The measurement script as display adapter.

The E1 policy, MetricNote conversions and E0 gate live in the core and are
tested directly in test_transcription_metrics.py and
test_transcription_corpus.py. These cases pin the script's own surface:
in-process CLI wiring, JSON reports, the analyze_take monkeypatch seam and
the import bindings that keep the script from forking the core policy.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from v2m.core import transcription_corpus, transcription_metrics
from v2m.core.notes import Note

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_transcription.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("measure_transcription", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import the measure_transcription script: {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_script = _load_script()


def _run(*args: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = _script.main(list(args))
    return rc, out.getvalue()


def _truth_file(tmp_path: Path, name: str = "take", *, checked_by: str = "humain"):
    path = tmp_path / f"{name}.truth.json"
    path.write_text(
        json.dumps(
            {
                "name": name,
                "audio": f"{name}.wav",
                "recorded": "2026-12-06",
                "checked_by": checked_by,
                "notes": [
                    {"midi": 60, "start": 0.0, "end": 0.5},
                    {"midi": 62, "start": 0.6, "end": 1.1},
                    {"midi": 64, "start": 1.2, "end": 1.7},
                    {"midi": 65, "start": 1.8, "end": 2.3},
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


def test_the_script_binds_the_core_policy_names_by_import():
    assert _script.E1Cell is transcription_metrics.E1Cell
    assert _script.E1CellScore is transcription_metrics.E1CellScore
    assert _script.E1Aggregate is transcription_metrics.E1Aggregate
    assert _script.E1_CELLS is transcription_metrics.E1_CELLS
    assert _script.MatchScore is transcription_metrics.MatchScore
    assert _script.MetricNote is transcription_metrics.MetricNote
    assert _script.TranscriptionScore is transcription_metrics.TranscriptionScore
    assert _script.aggregate_e1 is transcription_metrics.aggregate_e1
    assert _script.measure_transcription is transcription_metrics.measure_transcription
    assert (
        _script.metric_notes_from_prediction is transcription_metrics.metric_notes_from_prediction
    )
    assert _script.metric_notes_from_reading is transcription_metrics.metric_notes_from_reading
    assert _script.metric_notes_from_truth is transcription_metrics.metric_notes_from_truth
    assert _script.score_e1_take is transcription_metrics.score_e1_take
    assert _script.score_pipeline_notes is transcription_metrics.score_pipeline_notes
    assert _script.E0_FAMILIES is transcription_corpus.E0_FAMILIES
    assert _script.FamilyStatus is transcription_corpus.FamilyStatus
    assert _script.E0Status is transcription_corpus.E0Status
    assert _script.build_status is transcription_corpus.build_status


def test_an_exported_reading_is_scored_without_audio(tmp_path):
    truth = _truth_file(tmp_path)
    reading = tmp_path / "reading.json"
    reading.write_text(
        json.dumps(
            {
                "notes": [
                    {"midi": 60, "start_s": 0.0, "end_s": 0.5},
                    {"midi": 62, "start_s": 0.6, "end_s": 1.1},
                    {"midi": 64, "start_s": 1.2, "end_s": 1.7},
                    {"midi": 65, "start_s": 1.8, "end_s": 2.3},
                ]
            }
        ),
        encoding="utf-8",
    )

    rc, out = _run("--truth", str(truth), "--reading", str(reading))

    assert rc == 0
    assert "COnPOff" in out
    assert "F1=1.000" in out


def test_a_reading_truth_may_declare_a_different_audio_stem(tmp_path):
    """Reading mode has no WAV to name; the truth's own `audio` is valid."""
    truth = tmp_path / "verite.truth.json"
    truth.write_text(
        json.dumps(
            {
                "name": "take",
                "audio": "take.wav",
                "recorded": "2026-12-06",
                "checked_by": "humain",
                "notes": [
                    {"midi": 60, "start": 0.0, "end": 0.5},
                    {"midi": 62, "start": 0.6, "end": 1.1},
                    {"midi": 64, "start": 1.2, "end": 1.7},
                    {"midi": 65, "start": 1.8, "end": 2.3},
                ],
            }
        ),
        encoding="utf-8",
    )
    reading = tmp_path / "take.json"
    reading.write_text(
        json.dumps({"notes": [{"midi": 60, "start_s": 0.0, "end_s": 0.5}]}),
        encoding="utf-8",
    )

    rc, out = _run("--truth", str(truth), "--reading", str(reading))

    assert rc == 0, out
    assert "COnPOff" in out


def test_erroring_reading_requires_exactly_one_source(tmp_path):
    truth = _truth_file(tmp_path)

    rc, _ = _run("--truth", str(truth))

    assert rc == 2


def _result(raw_midi: int, final_midi: int):
    return SimpleNamespace(
        raw_notes=[Note(start=0.0, end=0.5, midi=raw_midi, confidence=1.0)],
        notes=[Note(start=0.0, end=0.5, midi=final_midi, confidence=1.0)],
    )


def test_the_ablation_runs_all_four_cells_and_writes_them(tmp_path, monkeypatch):
    truth = _truth_file(tmp_path)
    fake = {
        False: _result(raw_midi=60, final_midi=62),
        True: _result(raw_midi=64, final_midi=65),
    }
    calls: list[bool] = []

    def analyze(path, *, use_attacks):
        calls.append(use_attacks)
        return fake[use_attacks]

    monkeypatch.setattr(_script, "analyze_take", analyze)
    out_json = tmp_path / "e1.json"

    rc, out = _run(
        "--truth",
        str(truth),
        "--audio",
        "take.wav",
        "--ablation",
        "--json",
        str(out_json),
    )

    assert rc == 0
    assert calls == [False, True]
    assert "géométrie seule" in out
    assert "attaques + snap" in out
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert [cell["cell"] for cell in payload["aggregate"]] == [
        "geometry",
        "geometry_snap",
        "attacks",
        "attacks_snap",
    ]
    # one predicted note against four truth notes: P=1, R=0.25, F1=0.4
    assert payload["aggregate"][0]["macro_f1"]["COnP"] == 0.4


def test_the_status_output_is_writable_on_a_cp1252_console(tmp_path):
    """The diagnostic must not die printing its verdict on Windows."""
    family = transcription_corpus.E0_FAMILIES[0]
    _wav(tmp_path / f"{family}.wav")
    _truth_file(tmp_path, family)

    rc, out = _run("--status", "--corpus", str(tmp_path))

    assert rc == 0
    out.encode("cp1252")


def test_the_corpus_mode_runs_e1_over_every_verified_take(tmp_path, monkeypatch):
    for name in ("take_a", "take_b"):
        _wav(tmp_path / f"{name}.wav")
        _truth_file(tmp_path, name)

    def analyze(path, *, use_attacks):
        return _result(raw_midi=60, final_midi=62)

    monkeypatch.setattr(_script, "analyze_take", analyze)
    out_json = tmp_path / "corpus.json"

    rc, out = _run("--corpus", str(tmp_path), "--json", str(out_json))

    assert rc == 0
    assert "take_a.wav" in out and "take_b.wav" in out
    assert f"source : {tmp_path} (2 prise(s))" in out
    assert "(2 prise(s)) (2 prise(s))" not in out  # the folder count is not duplicated
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["takes"]) == 2
    assert payload["provisional"] is True
    assert len(payload["aggregate"]) == 4

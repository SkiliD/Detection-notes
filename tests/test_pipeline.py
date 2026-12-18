"""Full pipeline + reports tests (end to end)."""

import csv
import json
import types
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from conftest import SR, silence, sine_note

from v2m.core.pipeline import analyze_signal
from v2m.core.report import ARTIFACT_EXTENSIONS, export_result
from v2m.core.takes import (
    live_export_dir,
    live_take_name,
    parse_take_name,
)


def _melody() -> np.ndarray:
    """Simple melody: A3, C4, E4, G4 (an A-minor arpeggio)."""
    parts = []
    for hz in (220.0, 261.63, 329.63, 392.0):
        parts.append(sine_note(hz, 0.5))
        parts.append(silence(0.1))
    return np.concatenate(parts)


def test_analyze_signal_full():
    y = _melody()
    res = analyze_signal(y, SR, source="synthetic")
    assert len(res.notes) == 4
    assert [n.midi for n in res.notes] == [57, 60, 64, 67]
    assert res.tempo is not None and res.tempo.bpm > 0
    assert res.key is not None
    assert res.duration_s > 2.0


def test_analysis_result_keeps_the_unsnapped_note_copy(monkeypatch):
    """`raw_notes` is frozen before facts_from_notes mutates the labels.

    The key snap and figure labeling run inside `facts_from_notes`; a result
    that only carried the post-snap list would erase the segmentation the
    truth score compares against. The copy is deliberately made before that
    seam, so a later mutation of `notes` cannot rewrite the evidence.
    """
    from v2m.core import pipeline
    from v2m.core.reading_facts import ReadingFacts

    def mutate_labels(notes, *args, **kwargs):
        notes[0].midi += 1
        return ReadingFacts()

    monkeypatch.setattr(pipeline, "facts_from_notes", mutate_labels)

    res = pipeline.analyze_signal(_melody(), SR, source="synthetic")

    assert res.raw_notes is not None
    assert res.raw_notes is not res.notes
    assert res.raw_notes[0] is not res.notes[0]
    assert res.raw_notes[0].midi == 57
    assert res.notes[0].midi == 58


def test_export_uses_the_analysis_grid_without_changing_the_artifacts(tmp_path):
    """The exporter must honor the metric frame produced by the pipeline."""
    res = analyze_signal(_melody(), SR, source="synthetic")
    assert res.grid is not None
    carried = tmp_path / "carried"
    rebuilt = tmp_path / "rebuilt"
    export_result(res, carried)
    res.grid = type(res.grid)(res.grid.bpm, res.grid.meter)
    export_result(res, rebuilt)
    for suffix in (".json", ".mid", ".musicxml"):
        carried_bytes = carried.with_suffix(suffix).read_bytes()
        assert carried_bytes == rebuilt.with_suffix(suffix).read_bytes()


def test_export_result_one_interface(tmp_path):
    """One interface writes the four artifacts + the report dict."""
    y = _melody()
    res = analyze_signal(y, SR, source="synthetic")

    export_result(res, tmp_path / "out")

    reloaded = mido.MidiFile(str(tmp_path / "out.mid"))
    ons = [m for t in reloaded.tracks for m in t if m.type == "note_on" and m.velocity > 0]
    assert sorted(m.note for m in ons) == [57, 60, 64, 67]

    loaded = json.loads(open(tmp_path / "out.json", encoding="utf-8").read())
    assert loaded["n_notes"] == 4
    assert len(loaded["notes"]) == 4
    assert all("figure" in n for n in loaded["notes"])
    assert loaded["quantized"] is False
    assert loaded["transpose_semitones"] == 0

    lines = open(tmp_path / "out.csv", encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 5  # header + 4 notes
    assert lines[0].startswith("index,measure,beat,start_s")

    xml = open(tmp_path / "out.musicxml", encoding="utf-8").read()
    assert xml.count("<measure ") >= 1


def test_live_take_name_is_unique_and_recognisable():
    n1, n2 = live_take_name(), live_take_name()
    assert n1.startswith("live_")
    assert n1 == n2  # same second = same take, distinct only across seconds


def test_the_take_name_grammar_round_trips_through_its_owner():
    """Whoever writes take names can re-read them — one grammar.

    `parse_take_name` is the reader of what `live_take_name` writes:
    grouping them by date (coherence follow-up) does not re-encode the
    format. A name that is not a take returns None instead of being
    guessed.
    """
    import time as _time

    stamp = parse_take_name(live_take_name())
    assert stamp is not None
    date, clock = stamp
    assert date == _time.strftime("%Y%m%d") and len(clock) == 6
    # the passed path is reduced to its name (a folder may precede)
    assert parse_take_name(Path("prises_live") / live_take_name()) == stamp
    for not_a_take in ("chant", "live_", "live_2026_000000",
                       "live_20260926_00063", "prise2"):
        assert parse_take_name(not_a_take) is None, not_a_take


def test_cli_live_session_exports_into_a_per_take_folder(tmp_path, monkeypatch, capsys):
    """The CLI path `v2m live` ends in the dedicated sub-folder, like the GUI."""
    from v2m.cli import LiveSession

    monkeypatch.chdir(tmp_path)  # the take lands under tmp, not the repo root
    from v2m import cli
    monkeypatch.setattr(
        cli, "live_export_dir", lambda stem: tmp_path / "prises_live" / Path(stem).name
    )
    def archive_sidecar(stem, block):
        Path(f"{stem}.live_vs_final.json").write_text(json.dumps(block), encoding="utf-8")
        return True

    monkeypatch.setattr("v2m.core.take_export._archive_sidecar", archive_sidecar)
    retention_calls = []
    monkeypatch.setattr(
        "v2m.core.take_export._prune_takes",
        lambda: retention_calls.append("pruned") or ("live_old",),
    )
    session = LiveSession()
    session.take._result = analyze_signal(_melody(), SR, source="live")
    session.take._result.live_vs_final = {"live": 4, "final": 4, "rate": 0.0}
    # Pretend a capture happened: enough signal to pass the length gate.
    # The fake capture lives ON the take (its single owner): the adapter
    # no longer mirrors it — export() goes through LiveTake.finalize.
    monkeypatch.setattr(
        session.take, "capture",
        types.SimpleNamespace(
            signal=lambda: sine_note(220.0, 1.5),
            elapsed=lambda: 1.5,
            stop=lambda: None,
        ),
    )
    returned = session.export()
    assert returned is not None
    take_dir = tmp_path / "prises_live" / session.out_stem
    assert Path(returned).name == f"{session.out_stem}.mid"
    assert Path(returned).exists()
    for ext in ARTIFACT_EXTENSIONS:
        assert (take_dir / f"{session.out_stem}{ext}").exists(), f"{ext} missing"
    assert (take_dir / f"{session.out_stem}.wav").exists()
    assert (take_dir / f"{session.out_stem}.live_vs_final.json").exists()
    assert retention_calls == ["pruned"]
    out, _ = capsys.readouterr()
    assert f"{session.out_stem}.live_vs_final.json" in out


def test_cli_live_wav_warning_is_rendered_but_transcription_survives(
    tmp_path, monkeypatch, capsys
):
    """A failed WAV emits the receipt warning while all data files still write."""
    from v2m.cli import LiveSession
    from v2m.core import audio_io

    monkeypatch.chdir(tmp_path)
    from v2m import cli
    monkeypatch.setattr(
        cli, "live_export_dir",
        lambda stem: tmp_path / "takes" / Path(stem).name,
    )
    monkeypatch.setattr(
        audio_io, "save_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr("v2m.core.take_export._prune_takes", lambda: ())
    session = LiveSession(out_stem="live_test")
    session.take._result = analyze_signal(_melody(), SR, source="live")
    session.take._signal = sine_note(220.0, 1.5)
    session.take._state = "stopped"

    returned = session.export()

    out, err = capsys.readouterr()
    assert returned is not None and Path(returned).exists()
    assert "disk full" in err
    assert "live_test.mid" in out


def test_live_exports_are_isolated_per_take(tmp_path):
    """A live writes into `prises_live/<stem>/`, sheltered from other takes."""
    res = analyze_signal(_melody(), SR, source="live")
    stem = live_take_name()
    export_result(res, live_export_dir(stem) / stem)
    take_dir = live_export_dir(stem)
    assert take_dir.is_dir()
    assert take_dir.parent.name == "prises_live"
    # the constant IS the folder contract: the disk must obey it
    assert sorted(p.name for p in take_dir.glob(f"{stem}.*")) == sorted(
        f"{stem}{ext}" for ext in ARTIFACT_EXTENSIONS
    )


def test_coherence_csv_next_to_the_take(tmp_path):
    """The coherence block also ships as CSV: swallowed phrases followed
    from one session to the next in a spreadsheet, without re-reading the
    JSON."""
    res = analyze_signal(_melody(), SR, source="synthetic")
    stem = tmp_path / "prise"
    export_result(res, stem)
    with open(tmp_path / "prise.coherence.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "start_s", "duration_s", "midi", "inner_range_st",
        "secondary_plateau_s", "secondary_plateau_start_s",
        "secondary_plateau_midi", "secondary_plateau_offset_st",
        "note_index",
    ]
    # clean melody: one row per suspect, header alone when none
    rep = json.loads(open(tmp_path / "prise.json", encoding="utf-8").read())
    assert len(rows) == 1 + len(rep["coherence"]["suspects"])
    for row, s in zip(rows[1:], rep["coherence"]["suspects"], strict=True):
        assert float(row[0]) == s["start_s"]
        assert int(row[2]) == s["midi"]


def test_a_degraded_reading_reaches_the_report(tmp_path):
    """A lost derivation travels to the JSON; a clean reading keeps it out."""
    from v2m.core.grid import BeatGrid
    from v2m.core.keys import KeyCandidate, KeyResult
    from v2m.core.notes import Note
    from v2m.core.pipeline import AnalysisResult
    from v2m.core.tempo import TempoResult

    def reading():
        return AnalysisResult(
            source="synthetic",
            duration_s=2.0,
            notes=[Note(0.2, 0.7, 60, 0.9)],
            tempo=TempoResult(bpm=120.0, beats=np.arange(0.0, 2.0, 0.5)),
            key=KeyResult(KeyCandidate("C", "major", 0.9), []),
            grid=BeatGrid(120.0),
        )

    degraded = reading()
    degraded.degraded = ("rests",)
    rep = export_result(degraded, tmp_path / "take")
    assert rep["degraded"] == ["rests"]

    # a clean reading publishes no key: its export keeps every byte it had
    assert "degraded" not in export_result(reading(), tmp_path / "clean")


def test_wav_file_roundtrip(tmp_path):
    """E2E: writes a WAV, analyzes it through the file path."""
    from v2m.core.audio_io import load_file

    wav_path = str(tmp_path / "melody.wav")
    sf.write(wav_path, _melody(), SR)
    y = load_file(wav_path)
    res = analyze_signal(y, SR, source=wav_path)
    assert [n.midi for n in res.notes] == [57, 60, 64, 67]


def test_threshold_policy_has_one_owner():
    """The remaining thresholds have ONE owner; min_conf is retired.

    The regression to refuse: a default rewritten locally — changing the
    policy would become a copy hunt. min_note_s belongs to notes.py (the
    domain), bpm_range to tempo.py (the fallback is its trade): the CLI
    and the dataclass read them, nobody rewrites them. The inert
    confidence threshold (ADR 0005) is gone from every layer instead of
    masquerading as a knob.
    """
    import inspect

    from v2m import cli
    from v2m.core.live_session import LiveTake
    from v2m.core.notes import DEFAULT_MIN_NOTE_S
    from v2m.core.observation import VoiceObservation, clean_pitch
    from v2m.core.pipeline import AnalyzeOptions
    from v2m.core.tempo import BPM_RANGE

    assert AnalyzeOptions().min_note_s == DEFAULT_MIN_NOTE_S
    assert AnalyzeOptions().bpm_range == BPM_RANGE
    assert not hasattr(AnalyzeOptions(), "min_conf")
    assert not hasattr(LiveTake(), "min_conf")
    assert "min_conf" not in inspect.signature(clean_pitch).parameters
    assert "min_conf" not in inspect.signature(VoiceObservation.from_signal).parameters
    parser = cli.build_parser()
    analyzed = parser.parse_args(["analyze", "x.wav"])
    live = parser.parse_args(["live"])
    assert analyzed.min_note == int(DEFAULT_MIN_NOTE_S * 1000)
    assert not hasattr(analyzed, "min_conf")
    assert not hasattr(live, "min_conf")


def test_retired_min_conf_flag_is_refused():
    """`--min-conf` is unknown: argparse refuses it on both commands."""
    import pytest

    from v2m import cli

    parser = cli.build_parser()
    for argv in (
        ["analyze", "x.wav", "--min-conf", "0.5"],
        ["live", "--min-conf", "0.5"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv)
        assert exc.value.code == 2

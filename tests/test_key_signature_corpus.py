"""The key-signature corpus measurement: counts, respellings, signature changes.

The figures in `docs/agents/notation-and-export.md` are the script's output, so
this module pins the definitions it relies on: what makes a report readable,
which folders have none, and how a note is scored against the pre-fix export rule
(HEAD at 2026-12-03).
Every corpus is synthetic; the real `prises_live/` is gitignored and absent
from a clone.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent

SPEC = importlib.util.spec_from_file_location(
    "key_signature_corpus", ROOT / "scripts" / "key_signature_corpus.py"
)
assert SPEC is not None and SPEC.loader is not None  # narrows for the reader
corpus = importlib.util.module_from_spec(SPEC)
sys.modules.setdefault("key_signature_corpus", corpus)
SPEC.loader.exec_module(corpus)


def _report(label: str, midis: list[int]) -> dict:
    return {"key": {"best": label}, "notes": [{"midi": midi} for midi in midis]}


def _take(root: Path, name: str, report: dict | None = None) -> Path:
    folder = root / name
    folder.mkdir()
    if report is not None:
        (folder / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def test_folders_are_bucketed_by_the_report_they_hold(tmp_path):
    """A readable report needs notes AND a parseable key; the rest have a bucket."""
    root = tmp_path / "prises_live"
    root.mkdir()
    _take(root, "live_20260101_120000", _report("C major", [60]))
    (root / "live_20260101_130000").mkdir()  # empty
    compared = _take(root, "live_20260101_140000")
    (compared / f"{compared.name}.live_vs_final.json").write_text("{}", encoding="utf-8")
    traced = _take(root, "live_20260101_150000")
    (traced / f"{traced.name}.trace.json").write_text("{}", encoding="utf-8")
    broken = _take(root, "live_20260101_160000")
    (broken / f"{broken.name}.json").write_text("{broken", encoding="utf-8")
    _take(root, "live_20260101_170000", {"key": {"best": "C major"}, "notes": []})
    _take(root, "live_20260101_180000", {"notes": [{"midi": 60}], "key": {"best": ""}})
    _take(
        root,
        "live_20260101_200000",
        {"key": {"best": "C major"}, "notes": [{"midi": 60.5}]},
    )
    _take(root, "live_20260101_210000", _report("H major", [60]))
    other = _take(root, "live_20260101_190000")
    (other / "take.wav").write_text("", encoding="utf-8")

    counts, readings = corpus.read_folders(root)

    assert counts == corpus.FolderCounts(
        total=10,
        readable=1,
        empty=1,
        comparison_only=1,
        trace_only=1,
        unreadable=5,
        other=1,
    )
    assert counts.without_report == 9
    assert counts.total == counts.readable + counts.without_report
    assert [reading.label for reading in readings] == ["C major"]
    assert readings[0].midis == (60,)


def test_the_measurement_counts_flat_respellings_and_signature_changes():
    """C# is flat-side in F, B#/E# sharp-side in C#, and F minor changes signature."""
    measured = corpus.measure(
        [
            corpus.Reading("F major", (61, 65)),
            corpus.Reading("F minor", (61, 60)),
            corpus.Reading("C# major", (60, 65)),
            corpus.Reading("C major", (60,)),
        ]
    )

    assert measured.notes == 7
    assert measured.flat == 2  # C# -> Db in F major and F minor
    assert measured.sharp == 2  # C -> B# and F -> E# in C# major
    assert measured.natural == 0
    assert measured.unchanged == 3
    assert measured.changed == 4
    assert measured.flat_spellings == Counter({"Db": 2})
    assert measured.sharp_spellings == Counter({"B#": 1, "E#": 1})
    assert measured.distribution == Counter(
        {"F major": 1, "F minor": 1, "C# major": 1, "C major": 1}
    )
    # The pre-fix relative-major lookup missed G# (F minor), so it answered
    # C major; the current rule answers four flats.
    assert measured.signature_changes == Counter({"F minor": 1})
    assert measured.signatures_changed == 1


def test_main_prints_every_quoted_figure(tmp_path, capsys):
    root = tmp_path / "prises_live"
    root.mkdir()
    _take(root, "live_20260101_120000", _report("F major", [61]))
    (root / "live_20260101_130000").mkdir()
    compared = _take(root, "live_20260101_140000")
    (compared / f"{compared.name}.live_vs_final.json").write_text("{}", encoding="utf-8")

    assert corpus.main(["--corpus", str(root), "--reference"]) == 0
    out = capsys.readouterr().out

    assert f"Corpus: {root}" in out
    assert "folders: 3" in out
    assert "readable reports: 1" in out
    assert "without a readable report: 2" in out
    assert "empty: 1" in out
    assert "comparison-only (live/final JSON): 1" in out
    assert "Reference takes: none" in out
    assert "Readings: 1 (1 note)" in out
    assert "Key distribution (1 reading):" in out
    assert "F major" in out
    assert "Respellings against the pre-fix rule (1 note):" in out
    assert "to the flat side: 1 (Db 1)" in out
    assert "Signature changes: none" in out


def test_main_reads_the_default_references_beside_the_corpus(tmp_path, monkeypatch):
    """Without `--reference`, main wires the three paths beside the corpus."""
    root = tmp_path / "prises_live"
    root.mkdir()
    (root / "live_empty").mkdir()
    seen: list[Path] = []

    def fake_read_references(paths, analyze=None):
        seen.extend(paths)
        return (), ()

    monkeypatch.setattr(corpus, "read_references", fake_read_references)
    assert corpus.main(["--corpus", str(root)]) == 0
    assert seen == [
        tmp_path / "chant.wav",
        tmp_path / "demo.wav",
        tmp_path / "prise2.wav",
    ]


def test_default_references_sit_beside_the_corpus(tmp_path):
    root = tmp_path / "prises_live"
    assert corpus.reference_paths(root, None) == [
        tmp_path / "chant.wav",
        tmp_path / "demo.wav",
        tmp_path / "prise2.wav",
    ]
    override = [tmp_path / "other.wav"]
    assert corpus.reference_paths(root, override) == override
    assert corpus.reference_paths(root, []) == []


def test_the_pre_fix_rule_keeps_the_documented_failures():
    """The baseline's relative-major lookup missed D#/G#/A#, answering C."""
    labels = [
        "F minor",
        "C minor",
        "G minor",
        "D# major",
        "A# major",
        "D# minor",
        "A# minor",
        "G# minor",
    ]
    old = [corpus._old_key_fifths(*corpus._split_label(label)) for label in labels]
    current = [corpus.key_fifths(label) for label in labels]

    assert old == [0, 0, 0, 0, 0, 6, 7, 5]
    assert current == [-4, -3, -2, -3, -2, -6, -5, -7]
    assert all(before != after for before, after in zip(old, current, strict=True))


def test_a_missing_corpus_names_the_folder_and_exits_2(tmp_path, capsys):
    missing = tmp_path / "absent"
    assert corpus.main(["--corpus", str(missing), "--reference"]) == 2
    assert f"no take folder: {missing}" in capsys.readouterr().out


def test_reference_takes_are_read_through_the_analyzer(tmp_path):
    audio = tmp_path / "chant.wav"
    audio.write_bytes(b"")
    seen: list[str] = []

    def analyze(path: str):
        seen.append(path)
        return SimpleNamespace(
            analysis=SimpleNamespace(
                key=SimpleNamespace(best=SimpleNamespace(label="F major")),
                notes=[SimpleNamespace(midi=61), SimpleNamespace(midi=65)],
            )
        )

    names, readings = corpus.read_references(
        [audio, tmp_path / "missing.wav"], analyze=analyze
    )

    assert names == ("chant.wav",)
    assert seen == [str(audio)]  # the missing file is never decoded
    assert readings[0].label == "F major"
    assert readings[0].midis == (61, 65)


def test_reference_readings_need_a_known_key_and_integral_midi(tmp_path):
    audio = tmp_path / "chant.wav"
    audio.write_bytes(b"")

    def analyzed(label: str | None, midi: float):
        key = None if label is None else SimpleNamespace(
            best=SimpleNamespace(label=label)
        )
        return SimpleNamespace(
            analysis=SimpleNamespace(key=key, notes=[SimpleNamespace(midi=midi)])
        )

    assert corpus.read_reference(audio, lambda _: analyzed(None, 60)) is None
    assert corpus.read_reference(audio, lambda _: analyzed("H major", 60)) is None
    assert corpus.read_reference(audio, lambda _: analyzed("F major", 60.9)) is None
    reading = corpus.read_reference(audio, lambda _: analyzed("F major", 60))
    assert reading is not None and reading.midis == (60,)

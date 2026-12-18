"""The diagnostic's --compare/--golden mode replays the SAME analysis.

The script replays the whole segmentation (decoding included) and
compares the numbers' fingerprint: this test checks the stable case on
synthetic audio (determinism = zero difference, exit 0), then that the
comparison BITES — a script that compared badly (always "stable")
would guarantee less than nothing. Same choice as test_profile_analysis:
the real script is executed, never copied — IN-PROCESS (`main()`
imported via importlib, `redirect_stdout` captures what it prints): six
subprocess boots paid librosa/numba imports six times (~20 s of the
suite measured); in-process the file analysis remains and the boots
disappear.

The repo's REAL takes (demo.wav, chant.wav — gitignored) are replayed
against their golden fingerprint when present: a segmentation drift on
a real take is then seen by the full suite, not only when we think of
it. These replays cost ~16 s out of ~47 s (~34% of the suite —
measured): they are marked `slow` (deselect with
`-m "not slow"` for a fast loop), but stay IN the suite by default — a
net that no longer runs is not a net.

`--truth` reads the guide's ear-verified `<take>.truth.json` through
`core.truth` and follows the report's `--no-attacks` choice.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import SR, silence, sine_note

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_accuracy.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("score_accuracy", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import the score_accuracy script: {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_script = _load_script()
main = _script.main

# The audit engine moved to the core (v2m.core.audit): the script only
# imports and prints it. The suite's drift nets read the engine from the
# core; the aliases below PIN the script to it — a local redefinition in
# the script would silently fork the frozen format.
from v2m.core.audit import compare_fingerprints as _core_compare  # noqa: E402

compare_fingerprints = _core_compare


def _wav(tmp_path) -> str:
    parts: list[np.ndarray] = []
    for hz in (220.0, 261.63, 329.63):
        parts.append(sine_note(hz, 0.4))
        parts.append(silence(0.1))
    path = tmp_path / "melody.wav"
    sf.write(str(path), np.concatenate(parts), SR)
    return str(path)


def _run(*args: str) -> tuple[int, str]:
    """Run the script's main() in-process; capture what it prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = main(list(args))
    return rc, out.getvalue()


def _expect(cond: bool, msg: str, out: str) -> None:
    """Flake capture: the first broken condition dumps the full stdout.

    The subprocess console encoding (cp1252 on Windows) no longer
    matters — the capture is an in-process StringIO, so assertions may
    target accented substrings directly (ASCII-safe only before).
    """
    if cond:
        return
    raise AssertionError(f"FLAKE CAPTURE — {msg}\n--- stdout:\n{out}")


# --------------------------------------------------------------------------- #
# --diagnose: the audit of the thresholds actually exercised
# --------------------------------------------------------------------------- #


def test_diagnose_reports_the_thresholds_a_take_exercised(tmp_path):
    """The --diagnose mode prints the take's ranges: pitch curve vs reading
    bounds, the measured tuning offset and its ambiguity, attack strengths
    (and how many under the floor), ambiguous deviations, and the live path.
    Every announced section must exist in the output — an audit that says
    nothing diagnoses nothing."""
    wav = _wav(tmp_path)
    rc, out = _run(wav, "--diagnose")
    _expect(rc == 0, "--diagnose failed", out)
    # ASCII-safe substrings only: the subprocess console encoding (cp1252
    # on Windows) mangles accents in the captured bytes, not the content
    assert "diagnosis" in out
    assert "65.0-2100.0" in out  # the reading bounds, FMIN-FMAX
    assert "confirm_s=0.09" in out  # the live path replayed
    assert "offset" in out or "tuning" in out
    assert "0.2" in out  # the strength floor appears in the report


def test_the_diagnosis_reads_the_measured_offset_and_its_ambiguity():
    """The audit reads the interpretation's offset, not a re-measured zero."""
    from types import SimpleNamespace

    result = SimpleNamespace(
        pitch=None,
        notes=[],
        tuning_offset_st=0.45,
        tuning_offset_ambiguous=True,
    )

    diagnosed = _script.diagnose_thresholds(result)

    assert diagnosed["tuning_offset_cents"] == 45.0
    assert diagnosed["tuning_offset_ambiguous"] is True


def test_the_diagnosis_keeps_key_snap_semitones_and_fine_cents_apart():
    """A 0.35 st key-snap deviation is not a 35-cent fine reading in a 0.3 band.

    The coarse pYIN values decide `notes_in_ambiguous_band`; the fine values
    are the report's cents and get their own deciles. Mixing the units made
    every ordinary sung note look glued to its semitone on chant.wav.
    """
    from types import SimpleNamespace

    from v2m.core.notes import Note

    notes = [
        Note(start=0.0, end=0.4, midi=60, confidence=0.9, deviation=0.35, fine_deviation=0.02),
        Note(start=0.5, end=0.9, midi=62, confidence=0.9, deviation=0.10, fine_deviation=0.04),
        Note(start=1.0, end=1.4, midi=64, confidence=0.9, deviation=-0.40, fine_deviation=-0.03),
    ]
    diagnosed = _script.diagnose_thresholds(
        SimpleNamespace(pitch=None, notes=notes, tuning_offset_st=0.0)
    )
    assert diagnosed["notes_in_ambiguous_band"] == 2  # 0.35 and -0.40 st
    assert max(diagnosed["deviations_deciles"]) == 0.35
    assert max(diagnosed["fine_deviations_cents_deciles"]) == 4.0


def test_the_diagnosis_reads_the_pre_snap_notes_and_only_real_fine_readings():
    """The key-snap band belongs to `raw_notes`; fine deciles exclude fallbacks."""
    from types import SimpleNamespace

    from v2m.core.notes import Note

    raw = [Note(start=0.0, end=0.4, midi=60, confidence=0.9, deviation=0.40)]
    final = [
        Note(start=0.0, end=0.4, midi=59, confidence=0.9, deviation=0.10, fine_deviation=0.02),
        Note(start=0.5, end=0.9, midi=62, confidence=0.9, deviation=0.05),  # pYIN fallback
    ]
    diagnosed = _script.diagnose_thresholds(
        SimpleNamespace(pitch=None, raw_notes=raw, notes=final, tuning_offset_st=0.0)
    )
    assert diagnosed["notes_in_ambiguous_band"] == 1  # raw +0.40, not final +0.10
    assert max(diagnosed["deviations_deciles"]) == 0.4
    assert diagnosed["fine_readings"] == 1
    assert diagnosed["fine_fallback_notes"] == 1
    assert diagnosed["fine_deviations_cents_deciles"] == [2.0] * 11


@pytest.mark.slow
def test_golden_saves_then_detects_the_same_take(tmp_path):
    """First visit: the fingerprint is created (file beside the audio).
    Second visit: identical, exit 0 — the audit is green on a stable
    take.
    """
    wav = _wav(tmp_path)
    first_rc, first_out = _run(wav, "--golden")
    _expect(first_rc == 0, "--golden first visit failed", first_out)
    _expect("created" in first_out, "the fingerprint was not created", first_out)
    golden = tmp_path / "melody.golden.json"
    assert golden.exists()

    second_rc, second_out = _run(wav, "--golden")
    _expect(second_rc == 0, "--golden second visit failed", second_out)
    _expect(
        "identical to the reference" in second_out,
        "the second visit must be identical",
        second_out,
    )


@pytest.mark.slow
def test_golden_catches_a_drift(tmp_path):
    """The audit BITES: the stored fingerprint cannot be fooled by a
    drifting engine (the reference segmentation changed) — exit 1 and
    the difference named.
    """
    wav = _wav(tmp_path)
    base_rc, base_out = _run(wav, "--golden")
    _expect(base_rc == 0, "--golden baseline failed", base_out)
    golden = tmp_path / "melody.golden.json"
    data = json.loads(golden.read_text(encoding="utf-8"))
    data["tempo_bpm"] = 119.0
    data["notes"][0][0] = 0.37
    golden.write_text(json.dumps(data), encoding="utf-8")

    drifted_rc, drifted_out = _run(wav, "--golden")
    _expect(drifted_rc == 1, "a forged fingerprint must exit 1", drifted_out)
    _expect("tempo_bpm" in drifted_out, "the forged tempo must be named", drifted_out)


def test_compare_reports_stable_segmentation(tmp_path):
    """Two passes on the same file: identical numbers, exit 0."""
    rc, out = _run(_wav(tmp_path), "--compare")
    _expect(rc == 0, "--compare failed", out)
    _expect("identical" in out, "the two passes must agree", out)


def test_compare_fingerprints_bites_on_a_drift():
    """The comparison reports ANY drift — tempo, note, strength, rest.

    Also pins the script as a thin adapter: its name binds the CORE
    engine (a local redefinition would fork the frozen format).
    """
    stable = {
        "tempo_bpm": 120.0,
        "meter": "4/4",
        "key": "C",
        "notes": [(0.0, 0.5, 60, "noire", 0.1)],
        "rests": [],
    }
    assert compare_fingerprints(stable, dict(stable)) == []
    # the script re-exports the core engine, never a copy
    assert _script.compare_fingerprints is _core_compare

    drifted = dict(stable, tempo_bpm=119.0, notes=[(0.0, 0.5, 60, "noire", 0.9)])
    diffs = compare_fingerprints(stable, drifted)
    assert diffs and len(diffs) == 2  # the tempo AND note 1's strength


def test_truth_reads_an_ear_verified_take_from_prises_verite(tmp_path):
    """The guide's `<take>.truth.json` is the truth `--truth` must read.

    A guide-verified take carries `audio`/`checked_by` and per-note
    `start`/`end`; the diagnostic reads that native format, converts it
    through the core seam and measures it without a second schema.
    """
    wav = _wav(tmp_path)
    # the truth filename differs from the audio: the script must pass the
    # take's real name, not derive one from the truth's stem
    truth = tmp_path / "verite.truth.json"
    truth.write_text(
        json.dumps(
            {
                "name": "melody",
                "audio": "melody.wav",
                "recorded": "2026-12-03",
                "checked_by": "humain",
                "notes": [
                    {"midi": 57, "start": 0.0, "end": 0.4},
                    {"midi": 60, "start": 0.5, "end": 0.9},
                    {"midi": 64, "start": 1.0, "end": 1.4},
                ],
            }
        ),
        encoding="utf-8",
    )

    rc, out = _run(wav, "--truth", str(truth))

    _expect(rc == 0, "--truth refused the guide's verified format", out)
    assert "Ground truth" in out
    assert "KeyError" not in out


@pytest.mark.parametrize("no_attacks", [False, True])
def test_truth_fidelity_is_identical_to_the_raw_detection(tmp_path, no_attacks):
    """The pipeline's unsnapped notes keep the historical score exactly."""
    import voicetruth

    wav = _wav(tmp_path)
    truth_notes = [
        voicetruth.SungNote(57, 0.0, 0.4),
        voicetruth.SungNote(60, 0.5, 0.4),
        voicetruth.SungNote(64, 1.0, 0.4),
    ]
    truth = tmp_path / "melody.truth.json"
    truth.write_text(
        json.dumps(
            {
                "audio": "melody.wav",
                "checked_by": "humain",
                "notes": [
                    {"midi": 57, "start": 0.0, "end": 0.4},
                    {"midi": 60, "start": 0.5, "end": 0.9},
                    {"midi": 64, "start": 1.0, "end": 1.4},
                ],
            }
        ),
        encoding="utf-8",
    )
    expected = voicetruth.describe(
        voicetruth.measure(
            voicetruth.detect_notes(
                _script.audio_io.load_file(wav), SR, with_attacks=not no_attacks
            ),
            truth_notes,
        )
    )
    args = [wav, "--truth", str(truth)]
    if no_attacks:
        args.append("--no-attacks")

    rc, out = _run(*args)

    _expect(rc == 0, "--truth failed", out)
    assert expected in out


def test_truth_does_not_re_run_detection(tmp_path, monkeypatch):
    """The score reads the pipeline's raw notes; it never detects them twice."""
    import voicetruth

    wav = _wav(tmp_path)
    truth = tmp_path / "melody.truth.json"
    truth.write_text(
        json.dumps(
            {
                "audio": "melody.wav",
                "checked_by": "humain",
                "notes": [{"midi": 57, "start": 0.0, "end": 0.4}],
            }
        ),
        encoding="utf-8",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("--truth re-ran detect_notes instead of reading raw_notes")

    monkeypatch.setattr(voicetruth, "detect_notes", forbidden)

    rc, out = _run(wav, "--truth", str(truth))

    _expect(rc == 0, "--truth must reuse the pipeline's raw notes", out)
    assert "Ground truth" in out


def test_raw_notes_match_the_historical_reading_on_a_real_take():
    """A real take proves the exposed copy is pre-snap and unchanged.

    The synthetic fidelity test pins the score; this replay pins the seam on
    a real voice: the raw copy must equal `detect_notes`, while at least one
    post-snap label must differ (otherwise the take would not prove the key
    snap happened after the copy). `chant.wav` is gitignored, so a clone
    without it skips rather than inventing a take.
    """
    import voicetruth

    audio = Path(__file__).resolve().parents[1] / "chant.wav"
    if not audio.exists():
        pytest.skip("chant.wav absent (gitignored) — real-take raw-notes pin skipped")
    signal = _script.audio_io.load_file(str(audio))
    result = _script.analyze_signal(signal, SR, source=str(audio))
    historical = voicetruth.detect_notes(signal, SR)

    assert result.raw_notes is not None
    assert [(n.midi, round(n.start, 4)) for n in result.raw_notes] == [
        (n.midi, round(n.start, 4)) for n in historical
    ]
    assert any(n.midi != raw.midi for n, raw in zip(result.notes, result.raw_notes, strict=True))


def test_score_reuses_the_pipeline_attack_evidence(tmp_path, monkeypatch):
    """The report's diagnostics do not make a second attack pass either."""
    wav = _wav(tmp_path)
    truth = tmp_path / "melody.truth.json"
    truth.write_text(
        json.dumps(
            {
                "audio": "melody.wav",
                "checked_by": "humain",
                "notes": [{"midi": 57, "start": 0.0, "end": 0.4}],
            }
        ),
        encoding="utf-8",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("the report re-ran detect_attacks")

    monkeypatch.setattr(_script, "detect_attacks", forbidden)

    rc, out = _run(wav, "--truth", str(truth))

    _expect(rc == 0, "--truth must reuse the observation's attacks", out)
    assert "attaques" in out


def test_truth_refuses_a_machine_draft_and_names_the_reason(tmp_path):
    """A draft is not a truth: the diagnostic refuses it, it does not crash."""
    wav = _wav(tmp_path)
    truth = tmp_path / "melody.truth.json"
    truth.write_text(
        json.dumps(
            {
                "audio": "melody.wav",
                "checked_by": "machine",
                "notes": [{"midi": 57, "start": 0.0, "end": 0.4}],
            }
        ),
        encoding="utf-8",
    )

    rc, out = _run(wav, "--truth", str(truth))

    assert rc == 2
    assert "checked_by" in out and "humain" in out


def _private_take(tmp_path, take: str) -> Path | None:
    """A private copy of a repo take and its golden, when the take is present.

    The replay reads and writes the golden fingerprint and the evidence
    cache (<take>.observation.npz) beside the audio: a private copy keeps
    parallel workers off the shared repo files.
    """
    source = Path(__file__).resolve().parents[1] / take
    if not source.exists():
        return None
    copy = tmp_path / take
    copy.write_bytes(source.read_bytes())
    golden = source.with_suffix(".golden.json")
    if golden.exists():
        (tmp_path / golden.name).write_bytes(golden.read_bytes())
    return copy


@pytest.mark.slow
@pytest.mark.parametrize("take", ["demo.wav", "chant.wav"])
def test_real_takes_match_their_golden_fingerprint(take: str, tmp_path):
    """The repo's real takes replay their golden fingerprint (when present).

    demo.wav is regenerable (scripts/make_demo.py, see README) and
    chant.wav is the local reference take: both are gitignored, hence
    the silent skip where they are absent. An existing golden
    fingerprint that drifts = hard failure: that is the --golden net
    wired into the full suite.
    """
    audio = _private_take(tmp_path, take)
    if audio is None:
        pytest.skip(f"{take} absent (gitignored, regenerable) — fingerprint not replayed")
    rc, out = _run(str(audio), "--golden")
    if not audio.with_suffix(".golden.json").exists():
        # first visit: the test just created the fingerprint, nothing to replay
        _expect(rc == 0, "--golden creation failed on " + take, out)
        pytest.skip(f"{take}'s golden fingerprint created on this pass; replay to verify")
    _expect(
        rc == 0,
        "segmentation drift on " + take,
        out,
    )

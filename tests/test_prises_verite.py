"""The `prises_verite/` corpus replayed on every suite run.

Every ear-verified take (`<name>.wav` + `<name>.truth.json`, format
documented in the folder's README) is ANALYZED and compared to its
truth: it is the non-drift net on real voices — the equivalent of
`test_real_take_segmentation_does_not_drift` (golden fingerprint), but
judged against a human rather than against the machine's own past.

The test does NOT demand accuracy (a real voice may reveal a
segmentation defect; the score is printed), it demands STABILITY: a
first run freezes the per-take fingerprint (in
`prises_verite/<name>.fingerprint.json`, gitignored), and any later
divergence fails the test — conscious re-freeze via
`rm <name>.fingerprint.json` after reading the diff, like the golden
fingerprints of `chant.wav`/`demo.wav`.

Missing takes (empty folder, cloned repo): the test skips. A take whose
truth is still a `--annotate` DRAFT also skips, and says so by name: the
draft waits for the ear without freezing a machine reading as the net's
reference, and without turning the suite red while the human listens —
but a folder holding takes and NOT ONE ear-checked truth fails: a net that
replays nothing must not pass as one. A truth outside the folder README's
4–12-note phrase rule is not a reference either.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from v2m.core import audio_io  # noqa: E402
from v2m.core.pipeline import analyze_signal  # noqa: E402
from v2m.core.truth import (  # noqa: E402
    CORPUS_MAX_NOTES,
    CORPUS_MIN_NOTES,
    TruthTake,
    in_corpus_note_range,
    load_truth,
)

TRUTH_DIR = ROOT / "prises_verite"


def _truth_notes(count: int) -> list[dict[str, object]]:
    """A minimal, ordered truth note list for a corpus fixture."""
    return [
        {"midi": 60 + index % 12, "start": index * 0.5, "end": index * 0.5 + 0.4}
        for index in range(count)
    ]


def _truth_path(take: Path) -> Path:
    """The truth file a take's WAV owns."""
    return take.with_name(take.stem + ".truth.json")


def _write_truth(take: Path, count: int, *, checked_by: str = "humain") -> Path:
    """Write `<take>.truth.json` beside its WAV and return the truth path."""
    truth_path = _truth_path(take)
    truth_path.write_text(
        json.dumps(
            {
                "audio": take.name,
                "checked_by": checked_by,
                "notes": _truth_notes(count),
            }
        ),
        encoding="utf-8",
    )
    return truth_path


def _fingerprint(res) -> dict:
    """A take's compared landmark: note count + their fingerprint."""
    return {
        "n_notes": len(res.notes),
        "notes": [[round(n.start, 2), round(n.end, 2), n.midi] for n in res.notes],
    }


def _corpus() -> list[Path]:
    if not TRUTH_DIR.exists():
        return []
    return sorted(p for p in TRUTH_DIR.glob("*.wav") if _truth_path(p).exists())


def _draft_reason(path: Path) -> str | None:
    """Why this truth is still a draft (None when a human checked it).

    `guide_capture.py --annotate` writes the engine's own reading as a
    skeleton for the human to correct, and marks it `checked_by: "machine"`.
    A draft silently entering the corpus would freeze a machine reading as
    the net's reference — the exact opposite of what this folder is for.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return f"{path.name}: a truth must be a JSON object"
    if data.get("checked_by") == "humain":
        return None
    return (
        f"{path.name}: checked_by={data.get('checked_by')!r} — a draft is not a truth "
        '(check the notes by ear, then set checked_by to "humain")'
    )


def _verified_truth(path: Path) -> TruthTake:
    """A take's EAR-CHECKED truth through the core contract; drafts refused."""
    reason = _draft_reason(path)
    if reason is not None:
        raise ValueError(reason)
    return load_truth(path)


def _note_range_reason(path: Path, count: int) -> str | None:
    """The README's 4–12-note rule, in ONE place for the gate and the net."""
    if in_corpus_note_range(count):
        return None
    return (
        f"{path.name}: {count} note(s) — the corpus README requires "
        f"{CORPUS_MIN_NOTES} to {CORPUS_MAX_NOTES}"
    )


def _arm_reason(path: Path) -> tuple[str, bool] | None:
    """Why this truth cannot arm the drift net (None when it can).

    The boolean is True for a DRAFT: it may wait beside a valid take without
    failing the folder. A malformed file or a verified truth outside the
    phrase range is False — broken corpus data must not hide behind a valid
    neighbour.
    """
    try:
        draft = _draft_reason(path)
        if draft is not None:
            return draft, True
        truth = load_truth(path)
    except (OSError, ValueError) as exc:
        return f"{path.name}: {exc}", False
    reason = _note_range_reason(path, len(truth.notes))
    return (reason, False) if reason is not None else None


def _net_gap(takes: list[Path]) -> str | None:
    """Why a corpus of these takes runs no drift net (None when it does).

    A take's truth is the net's REFERENCE, and a `--annotate` draft is not
    one: a folder holding takes and not one ear-checked truth replays nothing
    while every run stays green. The net exists for real voices and this
    folder is the only place it is armed, so the folder owes at least one
    verified take; an EMPTY folder is a clone, not a gap. A DRAFT may wait
    beside a valid take, but a verified truth outside the README's 4–12-note
    rule (or an unreadable file) is broken corpus data and refuses the folder.
    """
    if not takes:
        return None
    arms = [arm for take in takes if (arm := _arm_reason(_truth_path(take)))]
    invalid = [reason for reason, draft in arms if not draft]
    if invalid:
        names = "; ".join(invalid)
        return (
            f"{len(takes)} take(s) in prises_verite/ but broken corpus truth(s): "
            f"the drift net cannot trust the folder ({names}). "
            "Fix or remove the unusable file(s); a corpus truth is an ear-verified "
            "phrase of 4 to 12 notes."
        )
    reasons = [reason for reason, _draft in arms]
    if len(reasons) < len(takes):
        return None
    names = "; ".join(reasons)
    return (
        f"{len(takes)} take(s) in prises_verite/ but no usable ear-verified truth: "
        f"the drift net on real voice runs on nothing ({names}). "
        'Check the draft by ear and set checked_by to "humain", or move it out.'
    )


def test_the_corpus_never_passes_without_one_ear_verified_take():
    """The folder refuses to look armed without a usable verified truth."""
    takes = _corpus()
    if not takes:
        pytest.skip("no local take in prises_verite/: a clone carries the README only")
    gap = _net_gap(takes)
    assert gap is None, gap


def test_a_folder_of_drafts_refuses_to_arm_and_one_verified_take_arms_it(tmp_path: Path):
    """The rule itself: empty passes, drafts alone refuse, one ear is enough."""
    draft = tmp_path / "brouillon.wav"
    verified = tmp_path / "verifie.wav"
    draft.write_bytes(b"")
    verified.write_bytes(b"")
    _write_truth(draft, 4, checked_by="machine")
    _write_truth(verified, 4)

    assert _net_gap([]) is None, "an empty folder is a clone, never a refused arm"
    gap = _net_gap([draft])
    assert gap is not None and "no usable ear-verified" in gap and "brouillon" in gap
    assert _net_gap([draft, verified]) is None, "one ear-verified take IS the net"


@pytest.mark.parametrize(
    ("count", "arms"),
    [(3, False), (4, True), (12, True), (13, False)],
    ids=["3-refused", "4-inclusive", "12-inclusive", "13-refused"],
)
def test_only_a_4_to_12_note_truth_can_arm_the_net(
    tmp_path: Path, count: int, arms: bool
):
    """The README's 4–12 rule is the gate, inclusive at both ends.

    The 3-note case is the original regression: it must never arm the net.
    """
    take = tmp_path / f"{count}.wav"
    take.write_bytes(b"")
    _write_truth(take, count)

    gap = _net_gap([take])

    if arms:
        assert gap is None, f"{count} notes must arm the net"
    else:
        assert gap is not None, f"{count} notes must not arm the drift net"
        assert f"{count} note(s)" in gap and "4 to 12" in gap, gap


def test_an_out_of_range_truth_cannot_hide_behind_a_valid_one(tmp_path: Path):
    """The 4–12 rule applies to EVERY verified truth in the folder."""
    short = tmp_path / "court.wav"
    valid = tmp_path / "valide.wav"
    short.write_bytes(b"")
    valid.write_bytes(b"")
    _write_truth(short, 3)
    _write_truth(valid, 4)

    gap = _net_gap([short, valid])

    assert gap is not None and "brouillon" not in gap and "3 note(s)" in gap, gap
    assert "broken corpus truth" in gap, gap


def test_a_malformed_truth_is_refused_by_the_gate_without_crashing(tmp_path: Path):
    """The gate answers a reason for unreadable JSON instead of raising."""
    take = tmp_path / "casse.wav"
    take.write_bytes(b"")
    truth_path = _write_truth(take, 3)

    for payload in ("{not json", "[]"):
        truth_path.write_text(payload, encoding="utf-8")
        gap = _net_gap([take])
        assert gap is not None and "casse.truth.json" in gap, gap


def test_the_corpus_folder_documents_its_format():
    """The folder exists in the repo with its README committing to the format."""
    assert (TRUTH_DIR / "README.md").exists()


def test_a_machine_draft_is_not_a_truth(tmp_path: Path):
    """The --annotate draft must never pass as the corpus' reference."""
    wav = tmp_path / "ma_prise.wav"
    p = _write_truth(wav, 4, checked_by="machine")
    with pytest.raises(ValueError, match="a draft is not a truth"):
        _verified_truth(p)
    # ...and a checked file goes through (the refusal is not a blanket one)
    _write_truth(wav, 4)
    assert _verified_truth(p).checked_by == "humain"


def test_a_machine_draft_waits_for_the_ear_without_freezing(tmp_path: Path):
    """A draft must not red the suite, nor ever become the reference."""
    wav = tmp_path / "attente.wav"
    p = _write_truth(wav, 4, checked_by="machine")
    reason = _draft_reason(p)
    assert reason is not None and "machine" in reason
    _write_truth(wav, 4)
    assert _draft_reason(p) is None


@pytest.mark.parametrize("audio", _corpus(), ids=lambda p: p.stem)
def test_each_verified_take_does_not_drift(audio: Path):
    """Replays the take's analysis and compares to the frozen fingerprint.

    The first run WRITES the fingerprint (and fails on purpose to force a
    human read of the first score — a take nobody looked at is not a
    net).
    """
    truth_path = _truth_path(audio)
    fp_path = audio.with_name(audio.stem + ".fingerprint.json")

    try:
        draft = _draft_reason(truth_path)
    except (OSError, ValueError) as exc:
        pytest.fail(f"unreadable truth {truth_path.name}: {exc}")
    if draft is not None:
        pytest.skip(f"waiting for an ear: {draft}")
    truth = _verified_truth(truth_path)
    range_reason = _note_range_reason(truth_path, len(truth.notes))
    if range_reason is not None:
        pytest.skip(f"outside the corpus rule: {range_reason}")
    res = analyze_signal(audio_io.load_file(str(audio)), audio_io.SR, source=str(audio))
    fp = _fingerprint(res)

    # accuracy is REPORTED (the test harness, like score_accuracy),
    # never demanded here: the fingerprint judges drift
    from voicetruth import measure

    acc = measure(res.notes, list(truth.notes), tol_s=0.15)
    print(f"\n{audio.name}: {acc.line()}")

    if not fp_path.exists():
        fp_path.write_text(json.dumps(fp, indent=2), encoding="utf-8")
        pytest.fail(
            f"first run for {audio.name} : fingerprint frozen "
            f"({fp['n_notes']} notes) — re-read the score above, "
            f"run again to arm the net"
        )
    saved = json.loads(fp_path.read_text(encoding="utf-8"))
    assert fp == saved, (
        f"segmentation drift on {audio.name} :\n"
        f"  expected {saved['n_notes']} notes, got {fp['n_notes']}\n"
        f"  (conscious re-freeze: rm {fp_path.name} after reading the diff)"
    )

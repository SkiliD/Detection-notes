"""The E0 corpus gate: six required families, their truths and fingerprints.

``E0_FAMILIES`` is the Skill 9 family table. A family is structurally
complete only when its WAV decodes, its truth is ear-checked and within the
corpus note range, its last truth note fits inside the WAV, and its frozen
fingerprint is a valid sequence of note triples inside that duration. The
status report also lists takes outside the six families and machine drafts
waiting under ``attente_oreille/``.

The gate reads corpus files and never imports the pipeline;
``scripts/measure_transcription.py`` is its display adapter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np
import soundfile as sf

from v2m.core.i18n import format_number, tr
from v2m.core.music import PIANO_MAX_MIDI, PIANO_MIN_MIDI
from v2m.core.truth import (
    CORPUS_MAX_NOTES,
    CORPUS_MIN_NOTES,
    TRUTH_SUFFIX,
    TruthError,
    TruthTake,
    in_corpus_note_range,
    load_truth,
)

E0_FAMILIES = (
    "legato_glue",
    "closure_pair",
    "vibrato_hold",
    "glide_arrival",
    "breath_pair",
    "rumble_then_note",
)


class FamilyStatus(TypedDict):
    """One expected E0 family and every gate it still misses."""

    family: str
    wav: bool
    wav_duration_s: float | None
    truth: str
    fingerprint: bool
    notes: int | None
    structurally_complete: bool
    detail: str
    missing: list[str]


class E0Status(TypedDict):
    """The complete E0 inventory, also used as the JSON report."""

    folder: str
    families: list[FamilyStatus]
    extra_takes: list[str]
    drafts_out_of_place: list[str]
    verified_families: int
    structurally_complete_families: int
    required_families: int
    structurally_complete: bool


def inspect_truth(path: Path) -> tuple[str, TruthTake | None, str]:
    """Classify a truth file without ever treating a draft as reference.

    Returns ``(state, truth, detail)`` where state is one of ``missing``,
    ``draft``, ``invalid`` or ``verified``.
    """
    if not path.exists():
        return "missing", None, tr("e0 truth missing")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return "invalid", None, tr("e0 truth unreadable").format(error=exc)
    if not isinstance(data, dict):
        return "invalid", None, tr("e0 truth object")
    if data.get("checked_by") != "humain":
        return (
            "draft",
            None,
            tr("e0 truth draft").format(checked_by=data.get("checked_by")),
        )
    try:
        truth = load_truth(str(path))
    except (OSError, ValueError, TruthError) as exc:
        return "invalid", None, str(exc)
    if not in_corpus_note_range(len(truth.notes)):
        return (
            "invalid",
            truth,
            tr("e0 truth range").format(
                count=len(truth.notes), low=CORPUS_MIN_NOTES, high=CORPUS_MAX_NOTES
            ),
        )
    return "verified", truth, tr("e0 truth verified").format(count=len(truth.notes))


def _wav_state(path: Path) -> tuple[bool, str, float | None]:
    """Decode a corpus WAV and return its duration, not just its header.

    ``sf.info`` accepts a truncated file whose header promises more frames;
    the status gate must not call such a take complete. Reading the samples
    also gives the duration the truth and fingerprint are checked against.
    """
    try:
        data, samplerate = sf.read(str(path), dtype="float32", always_2d=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return False, tr("e0 wav unreadable").format(error=exc), None
    if samplerate <= 0:
        return False, tr("e0 wav no rate"), None
    if data.size == 0:
        return False, tr("e0 wav empty"), None
    if not np.isfinite(data).all():
        return False, tr("e0 wav nonfinite"), None
    duration_s = len(data) / samplerate
    return True, f"{duration_s:.2f} s, {samplerate} Hz", duration_s


def _fingerprint_state(path: Path, duration_s: float | None = None) -> tuple[bool, str]:
    """Check the frozen format, not just that a file exists.

    The suite's fingerprint is ``n_notes`` plus one ``[start, end, midi]``
    per note. An empty ``{}`` must not make E0 look complete.
    """
    if not path.exists():
        return False, tr("e0 fingerprint missing")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, tr("e0 fingerprint unreadable").format(error=exc)
    if not isinstance(data, dict):
        return False, tr("e0 fingerprint object")
    count = data.get("n_notes")
    notes = data.get("notes")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return False, tr("e0 fingerprint count")
    if not isinstance(notes, list) or len(notes) != count:
        return False, tr("e0 fingerprint notes")
    previous_end = 0.0
    for index, note in enumerate(notes):
        if not isinstance(note, list) or len(note) != 3:
            return False, tr("e0 fingerprint note").format(index=index)
        start, end, midi = note
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(float(start))
            or not math.isfinite(float(end))
            or isinstance(midi, bool)
            or not isinstance(midi, int)
            or not PIANO_MIN_MIDI <= midi <= PIANO_MAX_MIDI
        ):
            return False, tr("e0 fingerprint note").format(index=index)
        if start < 0 or end <= start:
            return False, tr("e0 fingerprint note").format(index=index)
        if start < previous_end - 1e-6:
            return False, tr("e0 fingerprint overlap").format(index=index)
        if duration_s is not None and end > duration_s + 0.1:
            return False, tr("e0 fingerprint outside").format(index=index)
        previous_end = end
    return True, f"{count} note(s)"


def build_status(folder: Path) -> E0Status:
    """Inventory the six E0 families and the takes that do not map to one."""
    families: list[FamilyStatus] = []
    for family in E0_FAMILIES:
        wav = folder / f"{family}.wav"
        truth_path = folder / f"{family}{TRUTH_SUFFIX}"
        fingerprint = folder / f"{family}.fingerprint.json"
        state, truth, detail = inspect_truth(truth_path)
        wav_ok, wav_detail, wav_duration = (
            _wav_state(wav) if wav.exists() else (False, tr("e0 wav missing"), None)
        )
        fingerprint_ok, fingerprint_detail = _fingerprint_state(fingerprint, wav_duration)
        missing: list[str] = []
        if not wav_ok:
            missing.append(wav_detail)
            detail = wav_detail
        if state == "missing":
            missing.append(tr("e0 truth missing"))
        elif state == "draft":
            missing.append(detail)
        elif state == "invalid":
            missing.append(detail)
        if truth is not None and wav_duration is not None:
            last_end = max(note.start_s + note.dur_s for note in truth.notes)
            if last_end > wav_duration + 0.05:
                missing.append(
                    tr("e0 wav too short").format(
                        wav_duration=format_number(wav_duration, 2),
                        last_end=format_number(last_end, 2),
                    )
                )
        if truth is not None and not fingerprint_ok:
            missing.append(fingerprint_detail)
        if not missing and truth is not None:
            detail = tr("e0 family armed").format(count=len(truth.notes))
        families.append(
            {
                "family": family,
                "wav": wav_ok,
                "wav_duration_s": wav_duration,
                "truth": state,
                "fingerprint": fingerprint_ok,
                "notes": len(truth.notes) if truth is not None else None,
                "structurally_complete": not missing,
                "detail": detail,
                "missing": missing,
            }
        )

    family_names = set(E0_FAMILIES)
    extra = sorted(wav.name for wav in folder.glob("*.wav") if wav.stem not in family_names)
    drafts: list[str] = []
    waiting = folder / "attente_oreille"
    if waiting.is_dir():
        for truth_path in sorted(waiting.glob(f"*{TRUTH_SUFFIX}")):
            state, _, detail = inspect_truth(truth_path)
            try:
                raw = json.loads(truth_path.read_text(encoding="utf-8"))
                notes_raw = raw.get("notes") if isinstance(raw, dict) else None
                count = len(notes_raw) if isinstance(notes_raw, list) else 0
            except (OSError, ValueError):
                count = 0
            label = tr("e0 draft label") if state == "draft" else state
            drafts.append(
                tr("e0 draft row").format(
                    name=truth_path.name, label=label, count=count, detail=detail
                )
            )
    verified_n = sum(1 for family in families if family["truth"] == "verified")
    complete_n = sum(1 for family in families if family["structurally_complete"])
    return {
        "folder": str(folder),
        "families": families,
        "extra_takes": extra,
        "drafts_out_of_place": drafts,
        "verified_families": verified_n,
        "structurally_complete_families": complete_n,
        "required_families": len(E0_FAMILIES),
        "structurally_complete": complete_n == len(E0_FAMILIES),
    }

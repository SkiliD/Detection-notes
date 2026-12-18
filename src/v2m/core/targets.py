"""The target file: what each truth note SHOULD be, never what was sung.

`prises_verite/<take>.truth.json` says what the singer SANG. This module owns
the other half, `<take>.targets.json`: the explicit target of every note, its
action, and the vibrato an annotator heard. The two files stay separate so a
target can never move a segmentation boundary or a label: every `start` and
`end` here is a copy of the truth, and `label_midi` is the truth's own pitch.

The format is CLOSED, like the truth writer. An unknown field is refused, not
ignored: a typo (`target_cent`) would otherwise annotate nothing and look
valid. The document is bound to its files by two SHA-256 hashes, so changing
the take or the truth invalidates the targets instead of silently re-using
them on another recording.

`validate_targets` is the one validator; the annotation guide and the future
render-plan adapter are its callers. It reports errors that REFUSE the file
and warnings that never do (`target_cents` beyond ±50, a vibrato value outside
the expected range, a low-confidence correct note): a warning is read before
the listening session, never turned into a correction here. `load_targets`
adds the file access and the hash computation, and returns the parsed
`TargetTake`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

from .i18n import format_number, tr
from .truth import TRUTH_SUFFIX, TruthTake, load_truth

TARGETS_SUFFIX = ".targets.json"
TARGETS_FORMAT = "v2m-targets/1"
# A target is a replacement label in cents, not a note change. The annotation
# bound is ±99.9 cents; beyond that the note changes, which is an edit.
TARGET_MAX_CENTS = 99.9
TARGET_WARN_CENTS = 50.0
# Every correct note at or beyond this needs a second listener.
REVIEW_TARGET_CENTS = 50.0
# Boundaries are copied, never re-annotated: 1 ms is float noise, not a move.
BOUNDARY_TOL_S = 0.001
# A reference target in Hz and in cents are two spellings of one value.
TARGET_HZ_TOL_CENTS = 0.5
# `method: "measured"` ties a4 to the take's offset; 0.01 Hz is exact enough.
A4_TOL_HZ = 0.01
DEFAULT_ALIGNMENT_MS = 30.0
# The annotation guide's expected vibrato range; outside it a value is read
# as a warning, never corrected.
VIBRATO_P2P_MIN = 10.0
VIBRATO_P2P_MAX = 100.0
VIBRATO_RATE_MIN = 4.0
VIBRATO_RATE_MAX = 8.0

Action = Literal["correct", "keep", "freeze"]
Source = Literal["score", "reference", "user"]
Confidence = Literal["high", "medium", "low"]
Intent = Literal["natural", "ornament", "none", "uncertain"]
Method = Literal["measured", "supplied"]

_HEX64 = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_TOP_FIELDS = frozenset(
    {
        "format",
        "take",
        "take_sha256",
        "truth",
        "truth_sha256",
        "created",
        "annotator",
        "checked_by",
        "reviewed_by",
        "reviewed_at",
        "reviewed_notes",
        "reference",
        "notes",
    }
)
_REFERENCE_FIELDS = frozenset(
    {
        "a4_hz",
        "method",
        "tuning_offset_cents",
        "take",
        "take_sha256",
        "truth",
        "truth_sha256",
        "alignment",
    }
)
_ALIGNMENT_FIELDS = frozenset({"offset_s", "tolerance_ms"})
_NOTE_FIELDS = frozenset(
    {
        "index",
        "start",
        "end",
        "label_midi",
        "source",
        "target_cents",
        "action",
        "reason",
        "confidence",
        "vibrato",
        "reference_note_index",
        "target_hz",
    }
)
_NOTE_REQUIRED = (
    "index",
    "start",
    "end",
    "label_midi",
    "source",
    "target_cents",
    "action",
    "confidence",
    "vibrato",
)
_VIBRATO_FIELDS = frozenset(
    {"present", "peak_to_peak_cents", "rate_hz", "intent"}
)
_ACTIONS = frozenset({"correct", "keep", "freeze"})
_SOURCES = frozenset({"score", "reference", "user"})
_CONFIDENCES = frozenset({"high", "medium", "low"})
_INTENTS = frozenset({"natural", "ornament", "none", "uncertain"})


@dataclass(frozen=True)
class Vibrato:
    """What the annotator heard on one note, never a target to copy."""

    present: bool
    peak_to_peak_cents: float
    rate_hz: float | None
    intent: Intent


@dataclass(frozen=True)
class Reference:
    """The tuning reference of the take, and the optional aligned take."""

    a4_hz: float
    method: Method
    tuning_offset_cents: float
    take: str | None = None
    take_sha256: str | None = None
    truth: str | None = None
    truth_sha256: str | None = None
    offset_s: float = 0.0
    tolerance_ms: float = DEFAULT_ALIGNMENT_MS


@dataclass(frozen=True)
class TargetNote:
    """One truth note's target, in the truth's own order and span."""

    index: int
    start: float
    end: float
    label_midi: int
    source: Source
    target_cents: float | None
    action: Action
    reason: str
    confidence: Confidence
    vibrato: Vibrato
    reference_note_index: int | None = None
    target_hz: float | None = None


@dataclass(frozen=True)
class TargetTake:
    """One validated target file, parsed. Warnings never block a render."""

    take: str
    take_sha256: str
    truth: str
    truth_sha256: str
    reference: Reference
    notes: tuple[TargetNote, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class TargetFiles:
    """The files a targets document is checked against, already hashed.

    `reference_truth` and its hash are required only when a note uses
    `source: "reference"`; the validator says so instead of skipping the
    check, because an unchecked hash is not a verified reference.
    """

    audio: str
    truth: str
    audio_sha256: str
    truth_sha256: str
    reference_truth: TruthTake | None = None
    reference_truth_sha256: str | None = None
    reference_audio_sha256: str | None = None


@dataclass(frozen=True)
class TargetReport:
    """A validation pass: blocking errors, readable warnings, nothing else."""

    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


class TargetError(ValueError):
    """A targets file the contract refuses; `errors` names every reason."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


def target_hz(label_midi: int, target_cents: float, a4_hz: float) -> float:
    """The annotation's one formula: a label plus cents at the take's a4."""
    return a4_hz * 2.0 ** ((label_midi - 69) / 12.0) * 2.0 ** (target_cents / 1200.0)


def sha256_file(path: Path | str) -> str:
    """The 64 lowercase hex characters a targets file records."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_targets(
    data: object, truth: TruthTake, files: TargetFiles
) -> TargetReport:
    """Every refusal and warning of the targets contract, in one pass.

    The checks are the fourteen rules of
    `docs/project/correction-justesse-cibles.md`. A malformed shape stops the
    pass where continuing would read a missing field; every other problem is
    collected, so an annotator sees the whole list at once.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        return TargetReport((tr("err targets object"),), ())

    errors.extend(_unknown_errors(data, _TOP_FIELDS, "targets"))
    if data.get("format") != TARGETS_FORMAT:
        errors.append(tr("err targets format").format(actual=data.get("format")))
    if data.get("take") != files.audio:
        errors.append(
            tr("err targets take").format(
                field="take", actual=data.get("take"), expected=files.audio
            )
        )
    if data.get("truth") != files.truth:
        errors.append(
            tr("err targets take").format(
                field="truth", actual=data.get("truth"), expected=files.truth
            )
        )
    errors.extend(_hash_errors(data, "take_sha256", files.audio_sha256))
    errors.extend(_hash_errors(data, "truth_sha256", files.truth_sha256))

    if data.get("checked_by") != "humain":
        errors.append(tr("err targets checked_by"))
    annotator = data.get("annotator")
    if not isinstance(annotator, str) or not annotator.strip():
        errors.append(tr("err targets annotator"))
    reviewer = data.get("reviewed_by")
    if not isinstance(reviewer, str) or not reviewer.strip():
        errors.append(tr("err targets reviewer"))
    elif isinstance(annotator, str) and reviewer.strip() == annotator.strip():
        errors.append(tr("err targets reviewer"))

    reviewed: set[int] | None = set()
    reviewed_raw = data.get("reviewed_notes")
    if not isinstance(reviewed_raw, list):
        reviewed = None
        errors.append(tr("err targets reviewed list"))
    else:
        for value in reviewed_raw:
            if isinstance(value, bool) or not isinstance(value, int):
                reviewed = None
                errors.append(tr("err targets reviewed list"))
                break
            reviewed.add(value)

    reference = data.get("reference")
    offset_s, tolerance_ms = 0.0, DEFAULT_ALIGNMENT_MS
    if not isinstance(reference, dict):
        errors.append(tr("err targets reference block"))
        reference = None
    else:
        errors.extend(_reference_errors(reference))
        offset_s, tolerance_ms = _alignment(reference, errors)

    notes = data.get("notes")
    if not isinstance(notes, list) or not notes:
        errors.append(tr("err targets notes"))
        return TargetReport(tuple(errors), tuple(warnings))
    if len(notes) != len(truth.notes):
        errors.append(
            tr("err targets note count").format(
                actual=len(notes), expected=len(truth.notes)
            )
        )
        return TargetReport(tuple(errors), tuple(warnings))

    reference_used = any(
        isinstance(raw, dict) and raw.get("source") == "reference" for raw in notes
    )
    if reference_used:
        errors.extend(_reference_files_errors(reference, files))

    required_review: set[int] = set()
    previous_end = -1.0
    for index, raw in enumerate(notes):
        if not isinstance(raw, dict):
            errors.append(tr("err targets note").format(index=index))
            continue
        truth_note = truth.notes[index]
        _check_note(
            raw,
            index,
            truth_note,
            reference,
            files,
            offset_s,
            tolerance_ms,
            errors,
            warnings,
            required_review,
            previous_end,
        )
        end = _number(raw.get("end"))
        if end is not None:
            previous_end = max(previous_end, end)

    if reviewed is not None:
        unreviewed = sorted(
            required_review
            - reviewed
            | {index for index in reviewed if index < 0 or index >= len(truth.notes)}
        )
        if unreviewed:
            errors.append(tr("err targets reviewed").format(indexes=unreviewed))

    return TargetReport(tuple(errors), tuple(warnings))


def load_targets(
    path: Path | str,
    *,
    truth_path: Path | str | None = None,
    audio_path: Path | str | None = None,
) -> TargetTake:
    """Read, hash-verify and parse one targets file.

    The WAV and the truth default to the names beside the targets file (the
    corpus layout). A broken truth raises `TruthError` from its own owner: a
    target on a truth nobody checked by ear has no reference notes, and this
    loader must not invent one.
    """
    path = Path(path)
    stem = (
        path.name[: -len(TARGETS_SUFFIX)]
        if path.name.endswith(TARGETS_SUFFIX)
        else path.stem
    )
    audio = Path(audio_path) if audio_path else path.with_name(stem + ".wav")
    truth_file = (
        Path(truth_path) if truth_path else path.with_name(stem + TRUTH_SUFFIX)
    )
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TargetError([str(exc)]) from exc

    missing: list[str] = []
    if not audio.is_file():
        missing.append(tr("err targets missing file").format(field="audio", path=audio.name))
    if not truth_file.is_file():
        missing.append(
            tr("err targets missing file").format(field="truth", path=truth_file.name)
        )
    if missing:
        raise TargetError(missing)

    truth = load_truth(truth_file, audio_name=audio.name)
    reference_truth, reference_truth_sha, reference_audio_sha = _reference_files(
        path, data
    )
    files = TargetFiles(
        audio=audio.name,
        truth=truth_file.name,
        audio_sha256=sha256_file(audio),
        truth_sha256=sha256_file(truth_file),
        reference_truth=reference_truth,
        reference_truth_sha256=reference_truth_sha,
        reference_audio_sha256=reference_audio_sha,
    )
    report = validate_targets(data, truth, files)
    if report.errors:
        raise TargetError(list(report.errors))
    return _parse(data, report.warnings)


def _reference_files(
    path: Path, data: object
) -> tuple[TruthTake | None, str | None, str | None]:
    """The aligned take's truth and audio, when the document names them."""
    if not isinstance(data, dict):
        return None, None, None
    reference = data.get("reference")
    if not isinstance(reference, dict):
        return None, None, None
    take_name = reference.get("take")
    truth_name = reference.get("truth")
    reference_truth = None
    reference_truth_sha = None
    reference_audio_sha = None
    if isinstance(truth_name, str):
        truth_file = path.with_name(truth_name)
        if truth_file.is_file():
            reference_truth_sha = sha256_file(truth_file)
            reference_truth = load_truth(
                truth_file,
                audio_name=take_name if isinstance(take_name, str) else None,
            )
    if isinstance(take_name, str):
        audio_file = path.with_name(take_name)
        if audio_file.is_file():
            reference_audio_sha = sha256_file(audio_file)
    return reference_truth, reference_truth_sha, reference_audio_sha


def _reference_files_errors(
    reference: dict[str, Any] | None, files: TargetFiles
) -> list[str]:
    """The aligned take must be named AND verifiable, never only named."""
    if reference is None:
        return [tr("err targets reference block")]
    errors: list[str] = []
    take = reference.get("take")
    take_sha = reference.get("take_sha256")
    truth = reference.get("truth")
    truth_sha = reference.get("truth_sha256")
    if not isinstance(take, str) or not isinstance(truth, str):
        return [tr("err targets reference block")]
    if not _is_hex(take_sha):
        return [tr("err targets sha").format(field="reference.take_sha256")]
    if not _is_hex(truth_sha):
        return [tr("err targets sha").format(field="reference.truth_sha256")]

    if (
        files.reference_truth is None
        or files.reference_truth_sha256 is None
        or files.reference_audio_sha256 is None
    ):
        return [tr("err targets reference unchecked")]
    if take_sha.lower() != files.reference_audio_sha256.lower():
        errors.append(tr("err targets sha mismatch").format(field="reference.take_sha256"))
    if truth_sha.lower() != files.reference_truth_sha256.lower():
        errors.append(tr("err targets sha mismatch").format(field="reference.truth_sha256"))
    return errors


def _reference_errors(reference: dict[str, Any]) -> list[str]:
    errors = _unknown_errors(reference, _REFERENCE_FIELDS, "reference")
    method = reference.get("method")
    a4 = _number(reference.get("a4_hz"))
    offset = _number(reference.get("tuning_offset_cents"))
    if method not in ("measured", "supplied"):
        errors.append(tr("err targets reference method"))
    if a4 is None or a4 <= 0.0:
        errors.append(tr("err targets reference number").format(field="a4_hz"))
    if offset is None:
        errors.append(
            tr("err targets reference number").format(field="tuning_offset_cents")
        )
    if method == "measured" and a4 is not None and a4 > 0.0 and offset is not None:
        expected = 440.0 * 2.0 ** (offset / 1200.0)
        if abs(a4 - expected) > A4_TOL_HZ:
            errors.append(
                tr("err targets reference a4 measured").format(
                    actual=format_number(a4, 2), expected=format_number(expected, 2)
                )
            )
    for field in ("take", "truth"):
        value = reference.get(field)
        if value is not None and (not isinstance(value, str) or not value):
            errors.append(tr("err targets reference block"))
    for field in ("take_sha256", "truth_sha256"):
        value = reference.get(field)
        if value is not None and not _is_hex(value):
            errors.append(tr("err targets sha").format(field=f"reference.{field}"))
    alignment = reference.get("alignment")
    if alignment is not None:
        if not isinstance(alignment, dict):
            errors.append(tr("err targets reference block"))
        else:
            errors.extend(_unknown_errors(alignment, _ALIGNMENT_FIELDS, "reference.alignment"))
            for field in ("offset_s", "tolerance_ms"):
                if field in alignment and not _is_number(alignment[field]):
                    errors.append(
                        tr("err targets reference number").format(field=f"alignment.{field}")
                    )
            tolerance = _number(alignment.get("tolerance_ms"))
            if tolerance is not None and tolerance <= 0.0:
                errors.append(
                    tr("err targets reference number").format(field="alignment.tolerance_ms")
                )
    return errors


def _alignment(
    reference: dict[str, Any], errors: list[str]
) -> tuple[float, float]:
    """The reference alignment, defaulted to 0 s and 30 ms."""
    alignment = reference.get("alignment")
    if not isinstance(alignment, dict):
        return 0.0, DEFAULT_ALIGNMENT_MS
    offset = _number(alignment.get("offset_s", 0.0))
    tolerance = _number(alignment.get("tolerance_ms", DEFAULT_ALIGNMENT_MS))
    if offset is None or tolerance is None:
        return 0.0, DEFAULT_ALIGNMENT_MS
    return offset, tolerance


def _check_note(
    raw: dict[str, Any],
    index: int,
    truth_note,
    reference: dict[str, Any] | None,
    files: TargetFiles,
    offset_s: float,
    tolerance_ms: float,
    errors: list[str],
    warnings: list[str],
    required_review: set[int],
    previous_end: float,
) -> None:
    """One note's rules; `errors`/`warnings`/`required_review` are appended to."""
    errors.extend(_unknown_errors(raw, _NOTE_FIELDS, f"note {index}"))
    if raw.get("index") != index:
        errors.append(tr("err targets index").format(index=index, actual=raw.get("index")))
    missing = [key for key in _NOTE_REQUIRED if key not in raw]
    if missing:
        errors.append(tr("err targets missing").format(index=index, missing=missing))
        return

    start = _number(raw.get("start"))
    end = _number(raw.get("end"))
    start_ok = start is not None and start >= 0.0
    end_ok = end is not None and end >= 0.0
    if not start_ok:
        errors.append(tr("err targets numeric").format(index=index, field="start"))
    if not end_ok:
        errors.append(tr("err targets numeric").format(index=index, field="end"))
    if start is not None and end is not None and end <= start:
        errors.append(tr("err targets numeric").format(index=index, field="end"))
        start_ok = end_ok = False
    if start_ok and start is not None:
        if round(abs(start - truth_note.start_s), 6) > BOUNDARY_TOL_S:
            errors.append(tr("err targets bounds").format(index=index, field="start"))
    if end_ok and end is not None:
        truth_end = truth_note.start_s + truth_note.dur_s
        if round(abs(end - truth_end), 6) > BOUNDARY_TOL_S:
            errors.append(tr("err targets bounds").format(index=index, field="end"))
    if start_ok and start is not None and start < previous_end:
        errors.append(
            tr("err targets overlap").format(
                index=index,
                start=format_number(start, 3),
                previous=format_number(previous_end, 3),
            )
        )

    label = raw.get("label_midi")
    if isinstance(label, bool) or not isinstance(label, int):
        errors.append(tr("err targets numeric").format(index=index, field="label_midi"))
    elif label != truth_note.midi:
        errors.append(
            tr("err targets label").format(index=index, actual=label, expected=truth_note.midi)
        )

    action = raw.get("action")
    action_ok = isinstance(action, str) and action in _ACTIONS
    if not action_ok:
        errors.append(tr("err targets action").format(index=index, actual=action))
    source = raw.get("source")
    source_ok = isinstance(source, str) and source in _SOURCES
    if not source_ok:
        errors.append(tr("err targets source").format(index=index, actual=source))
    confidence = raw.get("confidence")
    if not isinstance(confidence, str) or confidence not in _CONFIDENCES:
        errors.append(tr("err targets confidence").format(index=index, actual=confidence))

    target_raw = raw.get("target_cents")
    target_ok = target_raw is None or _is_number(target_raw)
    target = _number(target_raw)
    if not target_ok:
        errors.append(tr("err targets target").format(index=index, value=target_raw))
    elif target is not None and abs(target) > TARGET_MAX_CENTS:
        errors.append(tr("err targets target").format(index=index, value=target_raw))
        target_ok = False
        target = None
    if target_raw is None and action == "correct":
        errors.append(tr("err targets target null").format(index=index))

    reason = raw.get("reason", "")
    if not isinstance(reason, str):
        errors.append(tr("err targets reason string").format(index=index))
        reason_ok = False
    else:
        reason_ok = True
    if action in ("keep", "freeze") and not (reason_ok and reason.strip()):
        errors.append(tr("err targets reason").format(index=index, action=action))
    if source == "user" and not (reason_ok and reason.strip()):
        errors.append(tr("err targets source reason").format(index=index))

    if action == "correct" and target is not None and target_ok:
        if abs(target) >= REVIEW_TARGET_CENTS:
            required_review.add(index)
        if confidence == "low":
            warnings.append(tr("warn targets low confidence").format(index=index))
    if action in ("keep", "freeze"):
        required_review.add(index)

    if target is not None and target_ok and abs(target) > TARGET_WARN_CENTS:
        warnings.append(
            tr("warn targets target").format(
                index=index, cents=format_number(target, 1, sign=True)
            )
        )

    _check_vibrato(raw.get("vibrato"), index, errors, warnings)

    if source == "reference":
        _check_reference_note(
            raw,
            index,
            start if start_ok and start is not None else None,
            target if target_ok else None,
            reference,
            files,
            offset_s,
            tolerance_ms,
            errors,
        )


def _check_reference_note(
    raw: dict[str, Any],
    index: int,
    start: float | None,
    target: float | None,
    reference: dict[str, Any] | None,
    files: TargetFiles,
    offset_s: float,
    tolerance_ms: float,
    errors: list[str],
) -> None:
    """A reference target is an index into the reference truth, and a time."""
    ref_index = raw.get("reference_note_index")
    hz = _number(raw.get("target_hz"))
    block_ok = reference is not None and all(
        isinstance(reference.get(field), str)
        for field in ("take", "take_sha256", "truth", "truth_sha256")
    )
    if isinstance(ref_index, bool) or not isinstance(ref_index, int) or not block_ok:
        errors.append(tr("err targets reference fields").format(index=index))
        return
    if hz is None or hz <= 0.0:
        errors.append(tr("err targets reference fields").format(index=index))
        return
    if files.reference_truth is None:
        return
    if ref_index < 0 or ref_index >= len(files.reference_truth.notes):
        errors.append(
            tr("err targets reference index").format(index=index, ref=ref_index)
        )
        return
    assert reference is not None
    a4 = _number(reference.get("a4_hz"))
    label = raw.get("label_midi")
    if (
        target is not None
        and a4 is not None
        and a4 > 0.0
        and isinstance(label, int)
        and not isinstance(label, bool)
    ):
        expected = target_hz(label, target, a4)
        if abs(1200.0 * math.log2(hz / expected)) > TARGET_HZ_TOL_CENTS:
            errors.append(tr("err targets target_hz").format(index=index))
    if start is not None:
        reference_start = files.reference_truth.notes[ref_index].start_s + offset_s
        distance_ms = round(abs(reference_start - start) * 1000.0, 6)
        if distance_ms > tolerance_ms:
            errors.append(
                tr("err targets alignment").format(
                    index=index,
                    actual=format_number(reference_start, 3),
                    tolerance=format_number(tolerance_ms, 1),
                )
            )


def _check_vibrato(
    raw: object, index: int, errors: list[str], warnings: list[str]
) -> None:
    """Presence, amplitude and rate must tell one story, not three."""
    if not isinstance(raw, dict):
        errors.append(tr("err targets vibrato object").format(index=index))
        return
    errors.extend(_unknown_errors(raw, _VIBRATO_FIELDS, f"note {index}.vibrato"))
    missing = [key for key in _VIBRATO_FIELDS if key not in raw]
    if missing:
        errors.append(tr("err targets vibrato object").format(index=index))
        return
    present = raw.get("present")
    if not isinstance(present, bool):
        errors.append(tr("err targets vibrato object").format(index=index))
        return
    p2p = _number(raw.get("peak_to_peak_cents"))
    if p2p is None or p2p < 0.0:
        errors.append(tr("err targets vibrato amplitude").format(index=index))
        return
    intent = raw.get("intent")
    if not isinstance(intent, str) or intent not in _INTENTS:
        errors.append(tr("err targets vibrato intent").format(index=index, actual=intent))
    rate_raw = raw.get("rate_hz")
    rate = _number(rate_raw)
    if present:
        if rate_raw is None or rate is None or rate < 0.0:
            errors.append(
                tr("err targets vibrato rate").format(
                    index=index, present=present, rate=rate_raw
                )
            )
        else:
            if not VIBRATO_RATE_MIN <= rate <= VIBRATO_RATE_MAX:
                warnings.append(
                    tr("warn targets vibrato rate").format(
                        index=index, rate=format_number(rate, 1)
                    )
                )
            if not VIBRATO_P2P_MIN <= p2p <= VIBRATO_P2P_MAX:
                warnings.append(
                    tr("warn targets vibrato p2p").format(
                        index=index, cents=format_number(p2p, 1)
                    )
                )
    else:
        if rate_raw is not None:
            errors.append(
                tr("err targets vibrato rate").format(
                    index=index, present=present, rate=rate_raw
                )
            )
        if p2p != 0.0:
            warnings.append(
                tr("warn targets vibrato amplitude").format(
                    index=index, cents=format_number(p2p, 1)
                )
            )


def _hash_errors(data: dict[str, Any], field: str, expected: str) -> list[str]:
    value = data.get(field)
    if not _is_hex(value):
        return [tr("err targets sha").format(field=field)]
    if value.lower() != expected.lower():
        return [tr("err targets sha mismatch").format(field=field)]
    return []


def _unknown_errors(
    raw: dict[str, Any], allowed: frozenset[str], where: str
) -> list[str]:
    unknown = sorted(set(raw) - allowed)
    if not unknown:
        return []
    return [tr("err targets field").format(where=where, fields=unknown)]


def _is_number(value: object) -> TypeGuard[int | float]:
    """True for a finite int/float; bools and strings are not numbers here."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _number(value: object) -> float | None:
    """The value as a float when it is a finite number, else None."""
    if _is_number(value):
        return float(value)
    return None


def _as_float(value: object) -> float:
    """A validated value, or a programming error the validator should prevent."""
    number = _number(value)
    if number is None:
        raise ValueError("a finite number is required")
    return number


def _is_hex(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _HEX64.match(value) is not None


def _parse(data: dict[str, Any], warnings: tuple[str, ...]) -> TargetTake:
    """Build the dataclasses; the validator already proved every field."""
    reference_raw = data["reference"]
    alignment = reference_raw.get("alignment")
    if not isinstance(alignment, dict):
        alignment = {}
    reference = Reference(
        a4_hz=_as_float(reference_raw["a4_hz"]),
        method=cast(Method, reference_raw["method"]),
        tuning_offset_cents=_as_float(reference_raw["tuning_offset_cents"]),
        take=reference_raw.get("take"),
        take_sha256=reference_raw.get("take_sha256"),
        truth=reference_raw.get("truth"),
        truth_sha256=reference_raw.get("truth_sha256"),
        offset_s=_as_float(alignment.get("offset_s", 0.0)),
        tolerance_ms=_as_float(alignment.get("tolerance_ms", DEFAULT_ALIGNMENT_MS)),
    )
    notes = tuple(_parse_note(raw) for raw in data["notes"])
    return TargetTake(
        take=str(data["take"]),
        take_sha256=str(data["take_sha256"]),
        truth=str(data["truth"]),
        truth_sha256=str(data["truth_sha256"]),
        reference=reference,
        notes=notes,
        warnings=warnings,
    )


def _parse_note(raw: Mapping[str, Any]) -> TargetNote:
    vibrato_raw = raw["vibrato"]
    vibrato = Vibrato(
        present=bool(vibrato_raw["present"]),
        peak_to_peak_cents=_as_float(vibrato_raw["peak_to_peak_cents"]),
        rate_hz=(
            None
            if vibrato_raw.get("rate_hz") is None
            else _as_float(vibrato_raw["rate_hz"])
        ),
        intent=cast(Intent, vibrato_raw["intent"]),
    )
    return TargetNote(
        index=int(raw["index"]),
        start=_as_float(raw["start"]),
        end=_as_float(raw["end"]),
        label_midi=int(raw["label_midi"]),
        source=cast(Source, raw["source"]),
        target_cents=(
            None if raw.get("target_cents") is None else _as_float(raw["target_cents"])
        ),
        action=cast(Action, raw["action"]),
        reason=str(raw.get("reason", "")),
        confidence=cast(Confidence, raw["confidence"]),
        vibrato=vibrato,
        reference_note_index=(
            None
            if raw.get("reference_note_index") is None
            else int(raw["reference_note_index"])
        ),
        target_hz=(
            None if raw.get("target_hz") is None else _as_float(raw["target_hz"])
        ),
    )


__all__ = [
    "BOUNDARY_TOL_S",
    "DEFAULT_ALIGNMENT_MS",
    "REVIEW_TARGET_CENTS",
    "Reference",
    "TARGETS_FORMAT",
    "TARGETS_SUFFIX",
    "TARGET_MAX_CENTS",
    "TARGET_WARN_CENTS",
    "TargetError",
    "TargetFiles",
    "TargetNote",
    "TargetReport",
    "TargetTake",
    "Vibrato",
    "load_targets",
    "sha256_file",
    "target_hz",
    "validate_targets",
]

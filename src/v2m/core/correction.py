"""The correction plan: explicit targets, a shared drift, one shift per note.

This module PLANS; it does not render. It reads the analysis notes and their
measurements, never writes a label, a MIDI event or a sample. The renderer and
the annotation adapter consume a `CorrectionPlan` later.

Three rules decide every shift (all values in cents, against the note's label):

- a `correct` note lands on its explicit target: `shift = target - measured`;
- a `keep` note follows the shared drift only: `shift = -drift`, so its local
  deviation survives;
- a `freeze` note does not move: `shift = 0`.

The drift is the slow component shared by the take: per measure (or a 2 s
window without a grid), the median residual of the CORRECT measured notes,
filled across empty measures and smoothed by a moving median. The design's 2-4
measure window is fixed at its middle, 3: an even window has no centred
measure. `keep`/`freeze` notes are excluded from the estimate: an intentionally
sharp note must not drag the ensemble. A note with no target, or a `correct`
note with no measurement, gets no shift; the plan names why.

The study's matrix asks for two drift treatments. `drift="none"` drops the
shared drift: a `keep` note then stays exactly where it was sung, while a
`correct` note still lands on its target (its shift never depended on the
drift). The two treatments share every other rule.

A shift beyond ±50 cents is warned; beyond ±100 it is refused (`refused`, shift
0), without an override. The status names are the render plan's: `applied`,
`kept`, `frozen`, `unmatched`, `refused`. The annotation adapter matches truth
notes to analysis indices and checks labels; this layer trusts matched targets.

A correct note's shift is the whole residual, so the drift does not change its
destination; the split names the shared part and the local remainder. The drift
is what a `keep` note applies, and what the report explains.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .grid import BeatGrid
from .intonation import deviation_cents
from .notes import Note

Action = Literal["correct", "keep", "freeze"]
Status = Literal["applied", "kept", "frozen", "unmatched", "refused"]
DriftMode = Literal["smoothed", "none"]

# A target is a replacement label in cents, not a note change. The annotation
# bound is ±99.9 cents; beyond that the note changes, which is another edit.
TARGET_MAX_CENTS = 99.9
# Beyond this the target or the applied shift is legal but unusual enough to report.
TARGET_WARN_CENTS = 50.0
SHIFT_WARN_CENTS = 50.0
# A shift beyond this is refused: the plan is the render's only source, so it
# cannot hand out a value the renderer would have to second-guess.
SHIFT_MAX_CENTS = 100.0
# The middle of the design's 2-4 measure smoothing; an even window has no centre.
DRIFT_SMOOTH_MEASURES = 3
# Without a grid, a 2 s window is the smallest useful drift unit.
DRIFT_WINDOW_S = 2.0


@dataclass(frozen=True)
class NoteTarget:
    """One note's explicit target and the action that applies it.

    `target_cents` is relative to the note's existing label (`midi`), at the
    take's reference. `correct` requires a value; `keep` and `freeze` may omit
    it because their shift does not depend on it.
    """

    index: int
    target_cents: float | None
    action: Action = "correct"

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise ValueError("target index must be an integer")
        if self.index < 0:
            raise ValueError("target index must be zero or positive")
        if self.action not in ("correct", "keep", "freeze"):
            raise ValueError(f"unknown action: {self.action!r}")
        if self.target_cents is None:
            if self.action == "correct":
                raise ValueError("a correct target needs a value in cents")
            return
        if isinstance(self.target_cents, bool) or not isinstance(
            self.target_cents, (int, float)
        ):
            raise ValueError("target cents must be a number")
        cents = float(self.target_cents)
        if not math.isfinite(cents):
            raise ValueError("target cents must be finite")
        if abs(cents) > TARGET_MAX_CENTS:
            raise ValueError(
                f"target {cents:+.1f} cents is beyond ±{TARGET_MAX_CENTS}; "
                "a change of note is not a correction"
            )
        object.__setattr__(self, "target_cents", cents)


@dataclass(frozen=True)
class NoteShift:
    """What the renderer will do to one note, and why.

    `shift_cents` is added to the sung pitch; `measured_cents + shift_cents`
    is the note's pitch after the correction. `group` is the 0-based drift
    group (measure with a grid, 2 s window otherwise). `local_cents` is the
    residual left after the shared drift: applied on a `correct` note,
    reported but not applied on a `keep` note, absent otherwise.

    `status` is the render plan's vocabulary: `applied` moves a correct note,
    `kept` applies only the drift, `frozen` never moves, `unmatched` has no
    target, and `refused` is not rendered (no reading, or a shift beyond
    ±100 cents).
    """

    index: int
    start: float
    end: float
    midi: int
    action: Action | None
    status: Status
    group: int
    target_cents: float | None
    measured_cents: float | None
    drift_cents: float
    local_cents: float | None
    shift_cents: float


@dataclass(frozen=True)
class CorrectionPlan:
    """The whole take's plan, in note order, plus what could not be applied."""

    shifts: tuple[NoteShift, ...]
    warnings: tuple[str, ...]
    drift_group: Literal["measure", "window"]
    # The study renders one plan per drift treatment; a plan records which
    # one it carries so the render cannot mix them up.
    drift: DriftMode = "smoothed"

    def __post_init__(self) -> None:
        if self.drift not in ("smoothed", "none"):
            raise ValueError(f"unknown drift treatment: {self.drift!r}")

    def shift_for(self, index: int) -> float | None:
        """The planned shift for one analysis note, or None if it has no entry."""
        if 0 <= index < len(self.shifts):
            return self.shifts[index].shift_cents
        return None


def plan_correction(
    notes: Sequence[Note],
    targets: Mapping[int, NoteTarget],
    *,
    grid: BeatGrid | None = None,
    window_s: float = DRIFT_WINDOW_S,
    drift: DriftMode = "smoothed",
    drift_by_group: Mapping[int, float] | None = None,
) -> CorrectionPlan:
    """Plan one constant cent shift per note.

    `targets` is keyed by the ANALYSIS note index. The annotation adapter maps
    truth notes onto these indices and checks their labels; this function only
    accepts targets that already match a note. One entry per note comes back,
    in the input order.

    `window_s` is used, and validated, only when `grid` is None. The drift
    smoothing width is fixed at `DRIFT_SMOOTH_MEASURES`; it is not a knob.
    `drift="none"` keeps the plan's two other rules and sets every shared
    drift to 0: `keep` notes then do not move, `freeze` notes never do.

    `drift_by_group` supplies an already-estimated drift instead of measuring
    one. The study's matrix needs it: C changes the target but must hold B's
    drift constant, and the drift estimate reads the target, so re-estimating
    under semitone targets would change two factors at once. The override is
    refused with `drift="none"`, which has no drift by definition.
    """
    if drift not in ("smoothed", "none"):
        raise ValueError(f"unknown drift treatment: {drift!r}")
    if drift_by_group is not None:
        if drift == "none":
            raise ValueError("drift='none' does not take a drift estimate")
        for group, value in drift_by_group.items():
            if isinstance(group, bool) or not isinstance(group, int) or group < 0:
                raise ValueError(
                    f"drift group must be a zero-or-positive integer, got {group!r}"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"drift {group} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"drift {group} must be finite")
    if grid is None and (not math.isfinite(window_s) or window_s <= 0.0):
        raise ValueError("window_s must be a positive number")
    for index, target in targets.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"target key must be a note index, got {index!r}")
        if not 0 <= index < len(notes):
            raise ValueError(f"target index {index} has no note (notes: {len(notes)})")
        if target.index != index:
            raise ValueError(
                f"target key {index} does not match its index field {target.index}"
            )

    groups = _note_groups(notes, grid, window_s)
    if drift == "none":
        drifts: dict[int, float] = {}
    elif drift_by_group is not None:
        drifts = {group: float(value) for group, value in drift_by_group.items()}
    else:
        drifts = _drift_by_group(groups, notes, targets)
    warnings: list[str] = []
    if notes and drift == "smoothed" and drift_by_group is None and not drifts:
        warnings.append("no measured target note: the drift is 0")

    shifts: list[NoteShift] = []
    for index, note in enumerate(notes):
        target = targets.get(index)
        measured = deviation_cents(note)
        group = groups[index]
        group_drift = drifts.get(group, 0.0)
        action = target.action if target is not None else None
        target_cents = target.target_cents if target is not None else None
        if target_cents is not None and abs(target_cents) > TARGET_WARN_CENTS:
            warnings.append(
                f"note {index}: target {target_cents:+.1f} cents is beyond "
                f"±{TARGET_WARN_CENTS:.0f}"
            )

        status: Status
        local: float | None
        shift: float
        if target is None:
            status, local, shift = "unmatched", None, 0.0
        elif action == "correct":
            if target_cents is None:
                raise ValueError(f"note {index}: a correct target has no cents")
            if measured is None:
                warnings.append(
                    f"note {index}: no pitch measurement, so it is not corrected"
                )
                status, local, shift = "refused", None, 0.0
            else:
                requested = target_cents - measured
                if abs(requested) > SHIFT_MAX_CENTS:
                    warnings.append(
                        f"note {index}: shift {requested:+.1f} cents is beyond "
                        f"±{SHIFT_MAX_CENTS:.0f}, so it is refused"
                    )
                    status, local, shift = "refused", None, 0.0
                else:
                    status = "applied"
                    local = measured - target_cents - group_drift
                    shift = requested
                    if abs(requested) > SHIFT_WARN_CENTS:
                        warnings.append(
                            f"note {index}: shift {requested:+.1f} cents is beyond "
                            f"±{SHIFT_WARN_CENTS:.0f}"
                        )
        elif action == "keep":
            requested = -group_drift
            if abs(requested) > SHIFT_MAX_CENTS:
                warnings.append(
                    f"note {index}: keep shift {requested:+.1f} cents is beyond "
                    f"±{SHIFT_MAX_CENTS:.0f}, so it is refused"
                )
                status, local, shift = "refused", None, 0.0
            else:
                status = "kept"
                local = (
                    measured - target_cents - group_drift
                    if measured is not None and target_cents is not None
                    else None
                )
                shift = requested
                if abs(requested) > SHIFT_WARN_CENTS:
                    warnings.append(
                        f"note {index}: keep shift {requested:+.1f} cents is beyond "
                        f"±{SHIFT_WARN_CENTS:.0f}"
                    )
        else:
            status, local, shift = "frozen", None, 0.0

        shifts.append(
            NoteShift(
                index=index,
                start=note.start,
                end=note.end,
                midi=note.midi,
                action=action,
                status=status,
                group=group,
                target_cents=target_cents,
                measured_cents=measured,
                drift_cents=group_drift,
                local_cents=local,
                shift_cents=shift,
            )
        )

    drift_group: Literal["measure", "window"] = (
        "measure" if grid is not None else "window"
    )
    return CorrectionPlan(
        shifts=tuple(shifts),
        warnings=tuple(warnings),
        drift_group=drift_group,
        drift=drift,
    )


def _note_groups(
    notes: Sequence[Note], grid: BeatGrid | None, window_s: float
) -> list[int]:
    """The 0-based drift group of each note: measure index or 2 s window."""
    if grid is not None:
        return [measure - 1 for measure, _beat in grid.positions(notes)]
    return [int(note.start // window_s) for note in notes]


def _drift_by_group(
    groups: Sequence[int],
    notes: Sequence[Note],
    targets: Mapping[int, NoteTarget],
) -> dict[int, float]:
    """Per-group median residual, filled and smoothed; {} when none is measurable.

    Only `correct` notes with a measurement vote. The residual is relative to
    each note's own target, so a target that follows the score and one that
    follows the voice both contribute their error, not their intent.
    """
    residuals: dict[int, list[float]] = {}
    for index, note in enumerate(notes):
        target = targets.get(index)
        if target is None or target.action != "correct" or target.target_cents is None:
            continue
        measured = deviation_cents(note)
        if measured is None:
            continue
        residuals.setdefault(groups[index], []).append(
            measured - target.target_cents
        )
    if not residuals:
        return {}

    raw = {
        group: float(statistics.median(values))
        for group, values in residuals.items()
    }
    filled = _fill_groups(raw, min(groups), max(groups))
    return _moving_median(filled)


def _fill_groups(raw: dict[int, float], lo: int, hi: int) -> dict[int, float]:
    """Linear fill between measured groups; carry the nearest at the ends."""
    known = sorted(raw)
    filled: dict[int, float] = {}
    for group in range(lo, hi + 1):
        if group in raw:
            filled[group] = raw[group]
            continue
        left = max((key for key in known if key < group), default=None)
        right = min((key for key in known if key > group), default=None)
        if left is None:
            assert right is not None
            filled[group] = raw[right]
        elif right is None:
            filled[group] = raw[left]
        else:
            t = (group - left) / (right - left)
            filled[group] = raw[left] + t * (raw[right] - raw[left])
    return filled


def _moving_median(values: dict[int, float]) -> dict[int, float]:
    """Median over the 3-group window; at an edge it uses the groups that exist."""
    half = DRIFT_SMOOTH_MEASURES // 2
    out: dict[int, float] = {}
    for group in range(min(values), max(values) + 1):
        window = [
            values[key]
            for key in range(group - half, group + half + 1)
            if key in values
        ]
        out[group] = float(statistics.median(window))
    return out


__all__ = [
    "Action",
    "CorrectionPlan",
    "DRIFT_SMOOTH_MEASURES",
    "DRIFT_WINDOW_S",
    "DriftMode",
    "NoteShift",
    "NoteTarget",
    "SHIFT_MAX_CENTS",
    "SHIFT_WARN_CENTS",
    "Status",
    "TARGET_MAX_CENTS",
    "TARGET_WARN_CENTS",
    "plan_correction",
]

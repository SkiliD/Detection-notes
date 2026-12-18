"""The material one listening excerpt must offer, read from a correction plan.

The protocol's selection rules need four measurements before an excerpt can
enter the study:

- the largest gap between a note and its explicit target (20 cents): without
  it the correction has nothing to move;
- the largest shared drift the excerpt applies (10 cents): without it the
  drift comparison has nothing to separate;
- the largest planned shift (below 5 cents B is identical to A, so the A/B
  trial is empty);
- the largest distance of a keep/freeze note from its semitone (30 cents):
  C snaps that note, so B/C needs it or the control proves nothing.

`excerpt_material` reads these values from one excerpt's `NoteShift`s — the
renderer's own plan, never a recomputation. The thresholds are not here:
they are the study's, in `listening`, because the plan is where a rule
becomes a decision.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .correction import NoteShift


@dataclass(frozen=True)
class ExcerptMaterial:
    """What the targets and the pilot analysis measure on one excerpt.

    All values are absolute cents. `target_distance_cents` is the largest
    gap between a note and its explicit target, correct or expressive alike:
    a keep/freeze target documents the intent the renderer preserves, and
    the B/C control is what snaps that note. `drift_cents` is the largest
    shared drift the excerpt applies. `planned_shift_cents` is the largest
    shift any note receives: below 5 cents B is identical to A, so the A/B
    trial is empty. `keep_offset_cents` is the largest distance of a
    keep/freeze note from its semitone.

    The protocol states the 20 and 10 cent rules for the take. The plan
    applies them to the excerpt: a slice that cannot show the effect cannot
    measure it.
    """

    target_distance_cents: float
    drift_cents: float
    planned_shift_cents: float
    keep_offset_cents: float

    def __post_init__(self) -> None:
        for field in (
            "target_distance_cents",
            "drift_cents",
            "planned_shift_cents",
            "keep_offset_cents",
        ):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{field} must be a finite non-negative number")
            object.__setattr__(self, field, float(value))


def excerpt_material(shifts: Sequence[NoteShift]) -> ExcerptMaterial:
    """Read the four selection measurements from one excerpt's plan.

    Only a note with both a measurement and a target votes on the 20-cent
    rule. Every note votes on the drift and the planned shift. A keep or
    freeze note's own sung offset is what the B/C rule needs: C snaps that
    note to the semitone.
    """
    distance = 0.0
    drift = 0.0
    planned = 0.0
    keep_offset = 0.0
    for shift in shifts:
        drift = max(drift, abs(shift.drift_cents))
        planned = max(planned, abs(shift.shift_cents))
        if shift.measured_cents is not None and shift.target_cents is not None:
            distance = max(distance, abs(shift.measured_cents - shift.target_cents))
        if shift.action in ("keep", "freeze") and shift.measured_cents is not None:
            keep_offset = max(keep_offset, abs(shift.measured_cents))
    return ExcerptMaterial(
        target_distance_cents=distance,
        drift_cents=drift,
        planned_shift_cents=planned,
        keep_offset_cents=keep_offset,
    )


__all__ = ["ExcerptMaterial", "excerpt_material"]

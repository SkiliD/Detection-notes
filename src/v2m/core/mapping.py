"""Truth-to-analysis matching: the only authority that pairs targets to notes.

A target is indexed on the ear-verified truth; the correction applies to the
analysis notes. The render contract allows no guess between the two: one truth
note binds to AT MOST ONE analysis note, the analysis note must cover the
truth note over at least half of the shorter of the two durations, and its
label must equal the truth's label. A different label is not a tuning error,
so it is reported as `label_mismatch` and never corrected.

The matching is a maximum one-to-one pairing inside those edges. A greedy
nearest-first pass is refused for the same reason the transcription metrics
refuse it: it can leave a valid pair unmatched. Edges are ordered by coverage
first, so the augmenting path prefers the better overlap without ever giving
up a pair.

The analysis fingerprint is part of the seam: a plan built on one analysis
must not be replayed on another. Passing an expected fingerprint that differs
(or an expected fingerprint with none on the analysis) raises instead of
returning stale indices.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .correction import NoteTarget
from .notes import Note
from .targets import TargetTake
from .truth import SungNote

# The render contract's coverage floor: half of the SHORTER duration.
COVERAGE_MIN = 0.5
MismatchReason = Literal["unmatched_truth", "label_mismatch"]


@dataclass(frozen=True)
class MappingEntry:
    """One truth note and the analysis note it binds to, or why it does not."""

    truth_index: int
    analysis_index: int | None
    reason: MismatchReason | None
    coverage: float | None


@dataclass(frozen=True)
class NoteMapping:
    """The whole pairing, plus the analysis notes no truth note claimed."""

    entries: tuple[MappingEntry, ...]
    unmatched_analysis: tuple[int, ...]
    fingerprint: str | None = None

    def analysis_index(self, truth_index: int) -> int | None:
        """The analysis index bound to a truth index, or None."""
        for entry in self.entries:
            if entry.truth_index == truth_index:
                return entry.analysis_index
        return None


def map_truth_to_analysis(
    truth: Sequence[SungNote],
    analysis: Sequence[Note],
    *,
    fingerprint: str | None = None,
    expected_fingerprint: str | None = None,
) -> NoteMapping:
    """Pair every truth note with at most one analysis note, label included.

    `analysis` is the frozen analysis in its published order; its indices are
    what the plan records. A truth note with no overlapping note is
    `unmatched_truth`; one that overlaps notes of another label only is
    `label_mismatch`. An analysis note nobody claims is listed in
    `unmatched_analysis`.
    """
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError("analysis fingerprint differs from the plan's")
    _validate_analysis(analysis)

    adjacency: list[list[int]] = []
    coverages: list[dict[int, float]] = []
    any_overlap: list[list[tuple[int, float]]] = []
    has_label_candidate: list[bool] = []
    for truth_note in truth:
        t_start = truth_note.start_s
        t_end = truth_note.start_s + truth_note.dur_s
        candidates: list[tuple[int, float]] = []
        overlaps: list[tuple[int, float]] = []
        for index, analysis_note in enumerate(analysis):
            coverage = _coverage(t_start, t_end, analysis_note.start, analysis_note.end)
            if coverage < COVERAGE_MIN:
                continue
            overlaps.append((index, coverage))
            if analysis_note.midi == truth_note.midi:
                candidates.append((index, coverage))
        candidates.sort(
            key=lambda item: (
                -item[1],
                abs(analysis[item[0]].start - t_start),
                item[0],
            )
        )
        overlaps.sort(key=lambda item: (-item[1], item[0]))
        adjacency.append([index for index, _ in candidates])
        coverages.append(dict(candidates))
        any_overlap.append(overlaps)
        has_label_candidate.append(bool(candidates))

    owner = _maximum_matching(adjacency, len(analysis))
    right_for_left = {left: right for right, left in enumerate(owner) if left >= 0}
    bound_rights = set(right_for_left.values())
    entries: list[MappingEntry] = []
    used: set[int] = set()
    for truth_index in range(len(truth)):
        analysis_index = right_for_left.get(truth_index)
        if analysis_index is not None:
            used.add(analysis_index)
            entries.append(
                MappingEntry(
                    truth_index=truth_index,
                    analysis_index=analysis_index,
                    reason=None,
                    coverage=coverages[truth_index][analysis_index],
                )
            )
            continue
        mismatch = None
        if not has_label_candidate[truth_index]:
            mismatch = next(
                (
                    (index, coverage)
                    for index, coverage in any_overlap[truth_index]
                    if index not in bound_rights
                ),
                None,
            )
        if mismatch is not None:
            entries.append(
                MappingEntry(
                    truth_index=truth_index,
                    analysis_index=mismatch[0],
                    reason="label_mismatch",
                    coverage=mismatch[1],
                )
            )
        else:
            entries.append(
                MappingEntry(
                    truth_index=truth_index,
                    analysis_index=None,
                    reason="unmatched_truth",
                    coverage=None,
                )
            )

    unmatched = tuple(
        index for index in range(len(analysis)) if index not in used
    )
    return NoteMapping(
        entries=tuple(entries),
        unmatched_analysis=unmatched,
        fingerprint=fingerprint,
    )


def to_plan_targets(mapping: NoteMapping, take: TargetTake) -> dict[int, NoteTarget]:
    """The planner's input: analysis index -> the truth note's target.

    Only a clean pair is converted. A label mismatch is reported by the
    mapping and never becomes a shift; an unpaired truth note has no analysis
    note to move. The planner then marks every unclaimed analysis note
    `unmatched`.
    """
    by_truth = {note.index: note for note in take.notes}
    targets: dict[int, NoteTarget] = {}
    for entry in mapping.entries:
        if entry.analysis_index is None or entry.reason is not None:
            continue
        note = by_truth.get(entry.truth_index)
        if note is None:
            raise ValueError(f"truth index {entry.truth_index} has no target")
        targets[entry.analysis_index] = NoteTarget(
            entry.analysis_index, note.target_cents, note.action
        )
    return targets


def _coverage(
    first_start: float,
    first_end: float,
    second_start: float,
    second_end: float,
) -> float:
    """Overlap over the shorter duration; 0.0 when they do not meet."""
    overlap = min(first_end, second_end) - max(first_start, second_start)
    shortest = min(first_end - first_start, second_end - second_start)
    if overlap <= 0.0 or shortest <= 0.0:
        return 0.0
    return overlap / shortest


def _maximum_matching(adjacency: Sequence[Sequence[int]], right_n: int) -> list[int]:
    """Maximum one-to-one matching; `owner[right]` is its left, or -1."""
    owner = [-1] * right_n

    def augment(left: int, seen: list[bool]) -> bool:
        for right in adjacency[left]:
            if seen[right]:
                continue
            seen[right] = True
            if owner[right] == -1 or augment(owner[right], seen):
                owner[right] = left
                return True
        return False

    for left in range(len(adjacency)):
        augment(left, [False] * right_n)
    return owner


def _validate_analysis(analysis: Sequence[Note]) -> None:
    """A span must be finite and positive; a broken reading is not a candidate."""
    for index, note in enumerate(analysis):
        if not math.isfinite(note.start) or not math.isfinite(note.end):
            raise ValueError(f"analysis[{index}] has a non-finite span")
        if note.end <= note.start:
            raise ValueError(f"analysis[{index}] ends before it starts")


__all__ = [
    "COVERAGE_MIN",
    "MappingEntry",
    "NoteMapping",
    "map_truth_to_analysis",
    "to_plan_targets",
]

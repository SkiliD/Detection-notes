"""The musical facts one note list implies: key, chords, grid, figures, rests.

Two callers read the same take: `pipeline.interpret_observation` on a fresh
analysis, and `edits.refresh_result_facts` after a retouch. They ask THIS
module, so a rule cannot hold on one path and not on the other — a retouched
take used to lose the `breath` mark the analysis had heard, because the
rebuild consulted no evidence and knew nothing of the marks it replaced.

The derivation is a pure function of (notes, tempo, evidence) — no audio, no
pYIN: the caller owns that stage. `notes` is mutated in place by the figure
labeling (`label_notes`), exactly as both callers expect.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .chords import (
    ChordResult,
    detect_chord_progression,
    detect_chord_segments,
    detect_chords,
)
from .figures import label_notes
from .grid import BeatGrid, Meter
from .keys import KeyResult, detect_key, snap_to_key
from .meter import detect_meter
from .notes import Note
from .observation import VoiceObservation
from .rests import Rest, detect_rests
from .tempo import TempoResult

if TYPE_CHECKING:
    from .pipeline import AnalysisResult

# Two gaps are "the same silence" when their edges agree to a microsecond —
# far below a frame, and exactly equal when an edit left the timing alone.
SAME_GAP_S = 1e-6


@dataclass
class ReadingFacts:
    """Everything the score and the exports read off the note list."""

    key: KeyResult | None = None
    chord: ChordResult | None = None
    chord_segments: list = field(default_factory=list)
    grid: BeatGrid | None = None
    meter: Meter | None = None
    positions: list | None = None  # (measure, beat) per note
    num_measures: int = 0
    progression: list = field(default_factory=list)
    rests: list[Rest] = field(default_factory=list)
    # the note-derived facts that DEGRADED instead of failing the reading
    # (today: "rests"); empty on a clean one
    degraded: tuple[str, ...] = ()

    def apply_to(self, result: AnalysisResult) -> None:
        """Write every derived fact onto one analysis result in place.

        The ten field assignments (including the two renames `positions` ->
        `note_positions` and `progression` -> `chord_progression`) live here
        only: `pipeline.interpret_observation` and
        `edits.refresh_result_facts` both call this method, so a derived field
        cannot reach one path and miss the other. The fields the callers own
        (notes, pitch, observation, duration, tempo, raw notes) are untouched.
        """
        result.key = self.key
        result.chord = self.chord
        result.chord_segments = self.chord_segments
        result.grid = self.grid
        result.meter = self.meter
        result.note_positions = self.positions
        result.num_measures = self.num_measures
        result.chord_progression = self.progression
        result.rests = self.rests
        result.degraded = self.degraded


def facts_from_notes(
    notes: list[Note],
    tempo: TempoResult | None,
    *,
    observation: VoiceObservation | None = None,
    previous_rests: Sequence[Rest] = (),
    snap_key: bool = False,
    on_stage: Callable[[str], None] | None = None,
) -> ReadingFacts:
    """Derive every fact the notes and the tempo imply.

    `snap_key` is the analysis' context-aware pitch snap: a freshly measured
    take is read against its own detected key, so the snap runs BEFORE the
    chords and the key it snapped to is the one returned. An edit passes
    False — the singer's correction IS the truth there, and re-snapping it
    would undo the edit.

    `observation` is the recorded evidence the rests are annotated from: a
    gap with a HEARD air intake is marked `breath`. `previous_rests` is the
    fallback when that evidence is gone (an edit drops it, the notes no
    longer describing the audio): a gap covering exactly the same span keeps
    the mark it had, so a retouch does not erase where the singer took air.
    A gap an edit moved is a different silence and starts unmarked — the
    analysis never heard an intake there. Evidence, when present, always
    wins over the carried mark.

    `on_stage` names each step that is starting, with the pipeline's progress
    keys ("progress key", …): the caller owns what to show, this module owns
    the order the steps run in.
    """

    def stage(key: str) -> None:
        if on_stage is not None:
            on_stage(key)

    stage("progress key")
    key = detect_key(notes)
    if snap_key and key is not None:
        snap_to_key(notes, key.best)

    stage("progress chords")
    chord = detect_chords(notes)
    chord_segments = detect_chord_segments(notes) if chord else []

    stage("progress figures")
    grid: BeatGrid | None = None
    meter: Meter | None = None
    positions: list | None = None
    num_measures = 0
    progression: list = []
    if tempo is not None and tempo.bpm > 0:
        # the figures only need the beat, so they are labeled as soon as the
        # tempo is known; the measure-aware grid comes right after, once the
        # accent evidence (already on the notes) has decided the meter
        grid = BeatGrid(tempo.bpm)
        label_notes(notes, grid)
        meter = detect_meter(notes, tempo.bpm)
        grid = grid.with_meter(meter)
        positions = grid.positions(notes)
        num_measures = grid.measures(notes)
        progression = detect_chord_progression(notes, grid, num_measures)

    stage("progress rests")
    # breaths between phrases, written as rests on the score. An addition,
    # never a prerequisite: any failure here degrades to no rests at all
    # instead of costing the analysis the user already waited for — and it is
    # NAMED, not swallowed: `degraded` travels to the result and the report,
    # because a restless score is not the same signal as a restful one.
    degraded: tuple[str, ...] = ()
    try:
        rests = detect_rests(notes, grid, observation=observation)
    except (TypeError, ValueError, AttributeError):
        rests = []
        degraded = ("rests",)
    if observation is None:
        _keep_known_breaths(rests, previous_rests)

    return ReadingFacts(
        key=key,
        chord=chord,
        chord_segments=chord_segments,
        grid=grid,
        meter=meter,
        positions=positions,
        num_measures=num_measures,
        progression=progression,
        rests=rests,
        degraded=degraded,
    )


def _keep_known_breaths(rests: list[Rest], previous: Sequence[Rest]) -> None:
    """Carry a `breath` mark onto the rebuilt rest covering the SAME gap.

    The mark is the recording's, the gap is the score's: an identical span
    inherits it, a moved silence does not claim an intake nobody heard there.
    """
    known = [(r.start, r.end) for r in previous if r.breath]
    if not known:
        return
    for r in rests:
        if r.breath:
            continue
        if any(
            abs(r.start - start) <= SAME_GAP_S and abs(r.end - end) <= SAME_GAP_S
            for start, end in known
        ):
            r.breath = True


__all__ = ["SAME_GAP_S", "ReadingFacts", "facts_from_notes"]

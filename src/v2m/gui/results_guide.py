"""The results page's guided parcours: targets, step and audition state, no Qt.

The page keeps no loose guide fields: a guide is ONE frozen value naming
where to listen, which step is current, and whether an audition has actually
started. The page turns its intentions into page actions (select, play,
reveal, export); it owns the widgets, the busy state and the rendering, never
a second copy of this policy.

`activate()` deliberately does NOT set `listening`: the page calls
`audition_started()` only after the player really started. A refused audio
start therefore leaves the guide exactly where it was, which is what the
"Stop" button and the next retry depend on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Iterable


class GuideStage(Enum):
    """The one next action the guide offers."""

    LISTEN = auto()
    REVIEW = auto()
    NEXT = auto()
    EXPORT = auto()


class GuideIntent(Enum):
    """What the page must execute after a `ResultsGuide.activate()`."""

    AUDITION = auto()
    STOP = auto()
    REVIEW = auto()
    NEXT = auto()
    EXPORT = auto()


@dataclass(frozen=True)
class ResultsGuide:
    """The parcours' complete state, derived from one reading.

    `targets` are the passages to review, in score order and without
    duplicates. `index` is the current passage; `target` is its note indices
    (empty when the take has no coherence doubt). `adjusting` is the fact the
    page renders by keeping the Adjust panel visible; it is not a second copy
    of "is the panel open".
    """

    targets: tuple[tuple[int, ...], ...] = ()
    stage: GuideStage = GuideStage.LISTEN
    index: int = 0
    has_audio: bool = False
    listening: bool = False
    adjusting: bool = False

    @classmethod
    def for_take(
        cls,
        notes: Iterable,
        suspects: Iterable[dict],
        *,
        has_audio: bool,
    ) -> ResultsGuide:
        """Build the guide from one reading's notes and coherence doubts.

        A suspect maps to every note it overlaps. Duplicate passages collapse
        (a suspect can name the same note twice); a take without audio or
        notes has nothing to audition and starts at Export. The page passes
        the suspects `coherence_report` already computed, so this module
        re-derives no evidence.
        """
        note_list = list(notes)
        targets: list[tuple[int, ...]] = []
        for suspect in sorted(suspects, key=lambda item: item["start_s"]):
            start = suspect["start_s"]
            target = tuple(
                index
                for index, note in enumerate(note_list)
                if note.start < start + suspect["duration_s"] and note.end > start
            )
            if target and target not in targets:
                targets.append(target)
        stage = GuideStage.EXPORT
        if has_audio and note_list:
            stage = GuideStage.LISTEN
        return cls(targets=tuple(targets), stage=stage, has_audio=has_audio)

    @property
    def target(self) -> tuple[int, ...]:
        """The current passage's note indices, or an empty passage."""
        if 0 <= self.index < len(self.targets):
            return self.targets[self.index]
        return ()

    def activate(self) -> GuideAction:
        """Advance one step, returning the guide and the page's next action."""
        if self.stage is GuideStage.LISTEN:
            if self.listening:
                return GuideAction(self, GuideIntent.STOP)
            return GuideAction(self, GuideIntent.AUDITION)
        if self.stage is GuideStage.REVIEW:
            next_stage = (
                GuideStage.NEXT
                if self.index + 1 < len(self.targets)
                else GuideStage.EXPORT
            )
            return GuideAction(
                replace(self, stage=next_stage, adjusting=True),
                GuideIntent.REVIEW,
            )
        if self.stage is GuideStage.NEXT:
            index = min(self.index + 1, len(self.targets) - 1)
            return GuideAction(
                replace(
                    self,
                    index=index,
                    stage=GuideStage.LISTEN if self.has_audio else GuideStage.REVIEW,
                    adjusting=False,
                ),
                GuideIntent.NEXT,
            )
        return GuideAction(self, GuideIntent.EXPORT)

    def audition_started(self) -> ResultsGuide:
        """Record a SUCCESSFUL audio start; only this method sets listening."""
        if self.stage is not GuideStage.LISTEN or not self.has_audio:
            return self
        return replace(self, listening=True)

    def playback_mode(self, mode: str | None) -> ResultsGuide:
        """A sounding mode other than voice ends the guide's audition step."""
        if self.listening and mode != "voice":
            return replace(self, stage=GuideStage.REVIEW, listening=False)
        return self

    def skip(self) -> ResultsGuide:
        """Offer Export without forcing listening or an edit.

        `adjusting` is deliberately preserved: a singer who opened Adjust
        during the review keeps it visible after skipping, exactly as the
        panel did before this module existed.
        """
        return replace(self, stage=GuideStage.EXPORT, listening=False)


@dataclass(frozen=True)
class GuideAction:
    """The guide after an activation and the page action it asks for."""

    state: ResultsGuide
    intent: GuideIntent

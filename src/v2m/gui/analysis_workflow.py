"""Lifecycle decisions for file analysis, full reanalysis and live replacement.

The window owns workers and applies the returned facts. Keeping phase changes,
restore context and completion tokens here makes queued results safe to apply
without making this module depend on Qt or the analysis pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray

    from ..core.edits import EditState
    from ..core.pipeline import AnalysisResult


class WorkflowPhase(Enum):
    """Exclusive operation currently owned by the coordinator."""

    IDLE = auto()
    FILE_ANALYSIS = auto()
    FULL_REANALYSIS = auto()
    REPLACEMENT_CAPTURE = auto()
    SPLICE_ANALYSIS = auto()
    REPLACEMENT_DECISION = auto()


# The phases in which the workflow still owns the take's current result. An
# export must wait: a worker is about to publish a reading, or a pending
# keep/cancel decision may replace it. A replay must wait too: its real-time
# pass competes with a running analysis's DSP, and a pending decision owns the
# page. One set keeps both gates aligned; split it only if their reasons
# diverge.
WORKFLOW_BUSY_PHASES = frozenset(
    {
        WorkflowPhase.FILE_ANALYSIS,
        WorkflowPhase.SPLICE_ANALYSIS,
        WorkflowPhase.FULL_REANALYSIS,
        WorkflowPhase.REPLACEMENT_DECISION,
    }
)


@dataclass(frozen=True)
class FileAnalysisRun:
    """One file analysis: its completion token and the path it reads."""

    token: int
    path: str


@dataclass(frozen=True)
class FullReanalysis:
    """The prior reading and retained audio while a full re-read runs."""

    token: int
    source: AnalysisResult
    signal: ndarray


@dataclass(frozen=True)
class Replacement:
    """Original take and selection needed to finish or restore a replacement."""

    token: int
    before: EditState
    first: int
    last: int
    record_audio: bool
    phrase_window: tuple[float, float] | None = None

    @property
    def source(self) -> AnalysisResult:
        return self.before.result

    @property
    def signal(self) -> ndarray | None:
        return self.before.signal


@dataclass(frozen=True)
class ReplacementResolution:
    """Facts for the adapter to accept, cancel or abandon a splice."""

    replacement: Replacement
    record_history: bool
    show_restored_state: bool


@dataclass(frozen=True)
class ReplacementView:
    """Page facts for one replacement step, applied together by the window."""

    active: bool = False
    analyzing: bool = False
    pending: bool = False
    live_mode: bool = False


_IDLE_REPLACEMENT_VIEW = ReplacementView()
_CAPTURE_REPLACEMENT_VIEW = ReplacementView(active=True, live_mode=True)
_ANALYZING_REPLACEMENT_VIEW = ReplacementView(analyzing=True)
_PENDING_REPLACEMENT_VIEW = ReplacementView(pending=True)


@dataclass(frozen=True)
class WorkflowTransition:
    """Facts returned for one accepted completion or failure."""

    phase: WorkflowPhase
    full_reanalysis: FullReanalysis | None = None
    replacement: Replacement | None = None
    resolution: ReplacementResolution | None = None
    file_analysis: FileAnalysisRun | None = None
    replacement_view: ReplacementView | None = None


@dataclass(frozen=True)
class FileStart:
    """One accepted file start, with any replacement takeover it implies.

    `abandoned` is the resolution the window must apply BEFORE it touches the
    results page: the workflow has already left the replacement phase, so a
    refusal can never leave the page half-abandoned. `stop_live` says the
    replacement being abandoned was still capturing.
    """

    run: FileAnalysisRun
    abandoned: WorkflowTransition | None = None
    stop_live: bool = False


class AnalysisWorkflow:
    """Own exclusive workflow phases and the context needed to resolve them.

    Tokens identify the operation that emitted an asynchronous completion.
    Abandoning or completing an operation invalidates its token, so an old
    queued signal cannot mutate a later take or its result view.
    """

    def __init__(self) -> None:
        self._phase = WorkflowPhase.IDLE
        self._next_token = 0
        self._active_token: int | None = None
        self._full: FullReanalysis | None = None
        self._replacement: Replacement | None = None
        self._file: FileAnalysisRun | None = None

    @property
    def phase(self) -> WorkflowPhase:
        return self._phase

    @property
    def replacement(self) -> Replacement | None:
        return self._replacement

    @property
    def file_analysis(self) -> FileAnalysisRun | None:
        return self._file

    @property
    def replacement_pending(self) -> bool:
        return self._phase in (WorkflowPhase.REPLACEMENT_CAPTURE, WorkflowPhase.SPLICE_ANALYSIS)

    @property
    def replacement_view(self) -> ReplacementView:
        """The page view of the current replacement phase, idle otherwise."""
        if self._phase is WorkflowPhase.REPLACEMENT_CAPTURE:
            return _CAPTURE_REPLACEMENT_VIEW
        if self._phase is WorkflowPhase.SPLICE_ANALYSIS:
            return _ANALYZING_REPLACEMENT_VIEW
        if self._phase is WorkflowPhase.REPLACEMENT_DECISION:
            return _PENDING_REPLACEMENT_VIEW
        return _IDLE_REPLACEMENT_VIEW

    def replacement_transition(self) -> WorkflowTransition | None:
        """Snapshot the current replacement phase as one transition to apply."""
        if self._replacement is None:
            return None
        return WorkflowTransition(
            self._phase,
            replacement=self._replacement,
            replacement_view=self.replacement_view,
        )

    def begin_full_reanalysis(
        self, source: AnalysisResult, signal: ndarray
    ) -> FullReanalysis | None:
        """Start an exclusive full re-read and retain an immutable audio copy."""
        if self._phase is not WorkflowPhase.IDLE or len(signal) == 0:
            return None
        token = self._new_token()
        context = FullReanalysis(token, source, signal.copy())
        self._phase = WorkflowPhase.FULL_REANALYSIS
        self._full = context
        return context

    def begin_replacement(
        self,
        before: EditState,
        first: int,
        last: int,
        record_audio: bool,
    ) -> Replacement | None:
        """Start a contiguous live replacement while preserving its full state."""
        if (
            self._phase is not WorkflowPhase.IDLE
            or before.result.source != "live"
            or before.signal is None
            or len(before.signal) == 0
            or first < 0
            or last < first
            or last >= len(before.result.notes)
        ):
            return None
        token = self._new_token()
        context = Replacement(token, before, first, last, record_audio)
        self._phase = WorkflowPhase.REPLACEMENT_CAPTURE
        self._replacement = context
        return context

    def begin_file_analysis(
        self, path: str, *, abandon_replacement: bool = False
    ) -> FileStart | None:
        """Start the one file analysis, or refuse without touching any state.

        A live splice's worker is still running, so that phase is refused even
        when the caller allows a replacement takeover. A pending replacement is
        abandoned INSIDE this call: the accepted result carries its resolution
        for the window to apply, which keeps every page mutation after the
        workflow's decision rather than before it.
        """
        if self._phase in (
            WorkflowPhase.FILE_ANALYSIS,
            WorkflowPhase.FULL_REANALYSIS,
            WorkflowPhase.SPLICE_ANALYSIS,
        ):
            return None
        abandoned: WorkflowTransition | None = None
        stop_live = False
        if self._phase in (
            WorkflowPhase.REPLACEMENT_CAPTURE,
            WorkflowPhase.REPLACEMENT_DECISION,
        ):
            if not abandon_replacement:
                return None
            stop_live = self._phase is WorkflowPhase.REPLACEMENT_CAPTURE
            abandoned = self.abandon_replacement()
            if abandoned is None:
                return None
        elif self._phase is not WorkflowPhase.IDLE:
            return None
        token = self._new_token()
        context = FileAnalysisRun(token, path)
        self._phase = WorkflowPhase.FILE_ANALYSIS
        self._file = context
        return FileStart(context, abandoned=abandoned, stop_live=stop_live)

    def complete_file_analysis(self, token: int) -> WorkflowTransition | None:
        """Consume one current file analysis that finished successfully."""
        if not self._matches(token, WorkflowPhase.FILE_ANALYSIS):
            return None
        context = self._file
        self._clear()
        if context is None:
            return None
        return WorkflowTransition(WorkflowPhase.IDLE, file_analysis=context)

    def fail_file_analysis(self, token: int) -> WorkflowTransition | None:
        """Consume a failed file analysis; its path is no longer current."""
        return self.complete_file_analysis(token)

    def begin_splice_analysis(self, token: int) -> Replacement | None:
        """Move the current capture to the synchronous splice/analysis phase."""
        if not self._matches(token, WorkflowPhase.REPLACEMENT_CAPTURE):
            return None
        self._phase = WorkflowPhase.SPLICE_ANALYSIS
        return self._replacement

    def set_splice_window(self, token: int, phrase_window: tuple[float, float]) -> bool:
        """Keep the analyzed splice's audition window with its restore state."""
        if not self._matches(token, WorkflowPhase.SPLICE_ANALYSIS):
            return False
        replacement = self._replacement
        if replacement is None:
            return False
        self._replacement = replace(replacement, phrase_window=phrase_window)
        return True

    def complete_full_reanalysis(self, token: int) -> WorkflowTransition | None:
        """Consume one current successful full-reanalysis completion."""
        if not self._matches(token, WorkflowPhase.FULL_REANALYSIS):
            return None
        context = self._full
        self._clear()
        if context is None:
            return None
        return WorkflowTransition(WorkflowPhase.IDLE, full_reanalysis=context)

    def fail_full_reanalysis(self, token: int) -> WorkflowTransition | None:
        """Consume a failed full re-read and return the prior reading/audio."""
        return self.complete_full_reanalysis(token)

    def complete_replacement_analysis(self, token: int) -> WorkflowTransition | None:
        """Enter the explicit keep/cancel decision after analysis succeeds."""
        if not self._matches(token, WorkflowPhase.SPLICE_ANALYSIS):
            return None
        replacement = self._replacement
        if replacement is None or replacement.phrase_window is None:
            return None
        self._phase = WorkflowPhase.REPLACEMENT_DECISION
        self._active_token = None
        return WorkflowTransition(
            WorkflowPhase.REPLACEMENT_DECISION,
            replacement=replacement,
            replacement_view=_PENDING_REPLACEMENT_VIEW,
        )

    def fail_replacement(self, token: int) -> WorkflowTransition | None:
        """Return the saved take after splice or analysis failure."""
        if token != self._active_token or self._phase not in (
            WorkflowPhase.REPLACEMENT_CAPTURE,
            WorkflowPhase.SPLICE_ANALYSIS,
        ):
            return None
        replacement = self._replacement
        self._clear()
        if replacement is None:
            return None
        resolution = ReplacementResolution(
            replacement=replacement,
            record_history=False,
            show_restored_state=True,
        )
        return WorkflowTransition(
            WorkflowPhase.IDLE,
            replacement=replacement,
            resolution=resolution,
            replacement_view=_IDLE_REPLACEMENT_VIEW,
        )

    def resolve_replacement(self, *, accept: bool) -> WorkflowTransition | None:
        """Resolve the pending decision; acceptance alone requests history."""
        if self._phase is not WorkflowPhase.REPLACEMENT_DECISION or self._replacement is None:
            return None
        replacement = self._replacement
        self._clear()
        resolution = ReplacementResolution(
            replacement=replacement,
            record_history=accept,
            show_restored_state=not accept,
        )
        return WorkflowTransition(
            WorkflowPhase.IDLE,
            resolution=resolution,
            replacement_view=_IDLE_REPLACEMENT_VIEW,
        )

    def abandon_replacement(self) -> WorkflowTransition | None:
        """Invalidate an in-flight or pending replacement without recording it."""
        if (
            self._phase
            not in (
                WorkflowPhase.REPLACEMENT_CAPTURE,
                WorkflowPhase.SPLICE_ANALYSIS,
                WorkflowPhase.REPLACEMENT_DECISION,
            )
            or self._replacement is None
        ):
            return None
        replacement = self._replacement
        self._clear()
        resolution = ReplacementResolution(
            replacement=replacement,
            record_history=False,
            show_restored_state=False,
        )
        return WorkflowTransition(
            WorkflowPhase.IDLE,
            resolution=resolution,
            replacement_view=_IDLE_REPLACEMENT_VIEW,
        )

    def is_current(self, token: int, phase: WorkflowPhase) -> bool:
        """Tell the adapter whether progress belongs to the active operation."""
        return self._matches(token, phase)

    def accept_current(self, token: int, phase: WorkflowPhase) -> WorkflowTransition | None:
        """Consume one valid asynchronous completion for its current phase."""
        if not self._matches(token, phase):
            return None
        if phase is WorkflowPhase.FULL_REANALYSIS:
            return self.complete_full_reanalysis(token)
        if phase is WorkflowPhase.FILE_ANALYSIS:
            return self.complete_file_analysis(token)
        if phase is WorkflowPhase.SPLICE_ANALYSIS:
            return self.complete_replacement_analysis(token)
        return None

    def _new_token(self) -> int:
        self._next_token += 1
        self._active_token = self._next_token
        return self._next_token

    def _matches(self, token: int, phase: WorkflowPhase) -> bool:
        return self._active_token == token and self._phase is phase

    def _clear(self) -> None:
        self._phase = WorkflowPhase.IDLE
        self._active_token = None
        self._full = None
        self._replacement = None
        self._file = None

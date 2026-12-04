"""What a live take's start, finish and replay may do: facts, no Qt.

The window used to re-derive three conditions in its own handlers — whether a
Start may open a take and with which audio promise, what a finished reading IS
(its audio, its detached baseline), and whether an analysis phase owns the DSP
so a replay must wait. Each one is a decision about the TAKE, not a drawing:
keeping it here makes it assertable in a process that never loads PyQt, and
leaves the window one job — apply the fact it is given (swap the state, start
or stop a timer, paint the page).

No policy beyond the take's own: `LiveSessionController` still decides the
timer and the replay queue; this module only names whether a start is legal,
what a finished reading yields, and which phases outrank a replay.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..core.pipeline import AnalysisResult
from .analysis_workflow import WorkflowPhase

# The phases whose analysis owns the DSP: a replay's real-time pass costs the
# same drain as a capture and starves the queued work it would compete with.
REPLAY_BLOCKING_PHASES = frozenset(
    {
        WorkflowPhase.SPLICE_ANALYSIS,
        WorkflowPhase.FULL_REANALYSIS,
        WorkflowPhase.REPLACEMENT_DECISION,
    }
)


@dataclass(frozen=True)
class StartGate:
    """Whether Start may open a take, and the audio promise it carries."""

    proceed: bool
    replacing: bool
    record_audio: bool


def start_gate(
    phase: WorkflowPhase,
    *,
    replacement_record_audio: bool | None,
    checkbox_record_audio: bool,
    full_reanalysis_running: bool,
    live_running: bool,
) -> StartGate:
    """May Start open a take, and should it write the WAV?

    A full reanalysis or a running capture already owns the DSP: starting a
    second reader would starve both. A replacement take keeps the ORIGINAL
    take's audio promise (the live page's box belongs to the next take, not to
    this repair); a fresh take reads that box.
    """
    replacing = phase is WorkflowPhase.REPLACEMENT_CAPTURE
    proceed = (
        phase in (WorkflowPhase.IDLE, WorkflowPhase.REPLACEMENT_CAPTURE)
        and not full_reanalysis_running
        and not live_running
    )
    record_audio = (
        replacement_record_audio
        if replacing and replacement_record_audio is not None
        else checkbox_record_audio
    )
    return StartGate(proceed=proceed, replacing=replacing, record_audio=record_audio)


@dataclass(frozen=True)
class LiveOutcome:
    """A finished live take: its reading, a detached baseline, and its audio."""

    result: AnalysisResult
    detached: AnalysisResult
    signal: np.ndarray | None
    duration_s: float | None


def finished_outcome(result: AnalysisResult, signal_bytes: bytes | None) -> LiveOutcome:
    """The finished take, read once: audio, detached baseline, real duration.

    The window keeps the reading for its pages and ONE copy to compare manual
    edits against: the notes are copied one by one so a later edit cannot move
    the baseline the accuracy harness records. The duration is the signal's,
    not the pipeline's estimate, whenever the reading carries its sample rate.
    """
    signal = np.frombuffer(signal_bytes, dtype=np.float32).copy() if signal_bytes else None
    detached = copy.copy(result)
    detached.notes = [copy.copy(note) for note in result.notes]
    duration_s = None
    sr = getattr(result, "sr", None)
    if signal is not None and sr:
        duration_s = len(signal) / sr
        detached.duration_s = duration_s
    return LiveOutcome(result=result, detached=detached, signal=signal, duration_s=duration_s)


def replay_blocked(phase: WorkflowPhase, *, signal_thread_running: bool) -> bool:
    """Whether a running analysis owns the DSP and a replay must wait."""
    return phase in REPLAY_BLOCKING_PHASES or signal_thread_running

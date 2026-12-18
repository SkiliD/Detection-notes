"""The live take's outcome decisions, asserted without a window or an event loop."""

from types import SimpleNamespace
from typing import cast

import numpy as np

from v2m.core.pipeline import AnalysisResult
from v2m.gui.analysis_workflow import WorkflowPhase
from v2m.gui.live_outcome import (
    finished_outcome,
    replay_blocked,
    start_gate,
)


def _gate(phase, *, replacement=None, box=False, full=False, live=False):
    return start_gate(
        phase,
        replacement_record_audio=replacement,
        checkbox_record_audio=box,
        full_reanalysis_running=full,
        live_running=live,
    )


def test_a_fresh_take_starts_and_reads_the_box():
    gate = _gate(WorkflowPhase.IDLE, box=True)
    assert gate.proceed is True
    assert gate.replacing is False
    assert gate.record_audio is True


def test_a_running_capture_blocks_a_second_take():
    assert _gate(WorkflowPhase.IDLE, live=True).proceed is False


def test_a_running_full_reanalysis_blocks_the_take():
    assert _gate(WorkflowPhase.IDLE, full=True).proceed is False


def test_an_analysis_phase_blocks_the_take():
    for phase in (
        WorkflowPhase.FILE_ANALYSIS,
        WorkflowPhase.FULL_REANALYSIS,
        WorkflowPhase.SPLICE_ANALYSIS,
        WorkflowPhase.REPLACEMENT_DECISION,
    ):
        assert _gate(phase).proceed is False


def test_a_replacement_take_keeps_the_original_audio_choice():
    gate = _gate(WorkflowPhase.REPLACEMENT_CAPTURE, replacement=False, box=True)
    assert gate.proceed is True
    assert gate.replacing is True
    assert gate.record_audio is False


def test_a_replacement_without_a_choice_falls_back_to_the_box():
    gate = _gate(WorkflowPhase.REPLACEMENT_CAPTURE, replacement=None, box=True)
    assert gate.record_audio is True


def test_only_the_busy_workflow_phases_hold_a_replay():
    busy = {
        WorkflowPhase.FILE_ANALYSIS,
        WorkflowPhase.SPLICE_ANALYSIS,
        WorkflowPhase.FULL_REANALYSIS,
        WorkflowPhase.REPLACEMENT_DECISION,
    }
    for phase in WorkflowPhase:
        assert replay_blocked(phase, signal_thread_running=False) is (phase in busy)


def test_the_signal_thread_holds_the_replay_even_when_idle():
    assert replay_blocked(WorkflowPhase.IDLE, signal_thread_running=True) is True
    assert replay_blocked(WorkflowPhase.IDLE, signal_thread_running=False) is False


def _result(*, notes=(), sr=44_100, duration_s=0.0):
    return cast(
        AnalysisResult,
        SimpleNamespace(notes=list(notes), sr=sr, duration_s=duration_s),
    )


def test_a_finished_outcome_decodes_the_float32_signal():
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    outcome = finished_outcome(_result(), samples.tobytes())
    assert outcome.signal is not None
    assert outcome.signal.dtype == np.float32
    assert np.allclose(outcome.signal, samples)
    assert outcome.duration_s == 3 / 44_100


def test_a_finished_outcome_detaches_its_notes():
    note = SimpleNamespace(midi=60)
    result = _result(notes=[note])
    outcome = finished_outcome(result, None)
    assert outcome.result is result
    assert outcome.detached is not result
    assert outcome.detached.notes[0] is not note
    outcome.detached.notes[0].midi = 72
    assert result.notes[0].midi == 60


def test_a_finished_outcome_without_audio_has_no_duration():
    outcome = finished_outcome(_result(), b"")
    assert outcome.signal is None
    assert outcome.duration_s is None

"""The file start's order: the workflow decides before the page changes."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import cast

import pytest

from v2m.gui.analysis_workflow import WorkflowPhase

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _audio_file(tmp_path):
    path = tmp_path / "take.wav"
    path.write_bytes(b"not decoded by these tests")
    return path


def _empty_file_analysis():
    import numpy as np

    from v2m.core.pipeline import AnalysisResult, FileAnalysis

    return FileAnalysis(
        analysis=AnalysisResult(
            source="take.wav",
            duration_s=1.0,
            notes=[],
            tempo=None,
            key=None,
        ),
        audio=np.zeros(64, dtype=np.float32),
        cache_used=False,
    )


class _Signal:
    def __init__(self) -> None:
        self.slots = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _RunningThread:
    """A real LiveThread's signal set, with the capture lifecycle faked.

    `wire` connects the REAL signals, but `isRunning`/`stop`/`wait` cannot open
    a microphone here. The generation chain then runs through the real
    MainWindow connection rather than a direct helper call.
    """

    def __init__(self, window) -> None:
        self._inner = window.LiveThread(device_name="Running takeover pin")
        self._running = True
        self.stopped = False
        self.waited: list[int] = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def isRunning(self) -> bool:
        return self._running

    def stop(self) -> None:
        self.stopped = True
        self._running = False

    def wait(self, milliseconds: int) -> bool:
        self.waited.append(milliseconds)
        return True


class _ReplayWorker:
    """The queue pump's worker surface, without starting a real replay."""

    def __init__(self, stem) -> None:
        self.stem = stem
        self.done = _Signal()
        self.failed = _Signal()
        self.finished = _Signal()
        self.started = False

    def start(self) -> None:
        self.started = True

    def isRunning(self) -> bool:
        return False

    def stop(self) -> None:
        pass

    def wait(self, _milliseconds: int) -> bool:
        return True


class _Worker:
    """The one worker surface start_analysis touches, without a pipeline."""

    def __init__(self, path, opts) -> None:
        self.path = path
        self.opts = opts
        self.progress = _Signal()
        self.finishedOk = _Signal()
        self.failed = _Signal()
        self.finished = _Signal()
        self.started = False

    def start(self) -> None:
        self.started = True

    def isRunning(self) -> bool:
        return False


def test_a_file_refused_by_the_workflow_leaves_the_page_untouched(qapp, tmp_path, monkeypatch):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        assert win.workflow.begin_file_analysis("first.wav") is not None
        win.page_results.set_file_label("keep this name")
        win.start_analysis(str(_audio_file(tmp_path)))

        assert win.workflow.phase is mw.WorkflowPhase.FILE_ANALYSIS
        assert win.analyze_thread is None
        assert win.page_results.label_file.text() == "keep this name"
        assert "analyse" in win.error_banner.text()
    finally:
        win.close()


def test_a_running_normal_capture_refuses_the_file_before_any_page_change(
    qapp, tmp_path, monkeypatch
):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        win.live_session.thread = cast(
            "object", SimpleNamespace(isRunning=lambda: True)
        )
        win.page_results.set_file_label("keep this name")
        win.start_analysis(str(_audio_file(tmp_path)))

        assert win.workflow.phase is mw.WorkflowPhase.IDLE
        assert win.analyze_thread is None
        assert win.page_results.label_file.text() == "keep this name"
        assert "Arrêtez" in win.error_banner.text()
    finally:
        win.live_session.thread = None
        win.close()


def test_a_live_reading_queued_before_a_file_takeover_is_dropped_on_delivery(
    qapp, tmp_path, monkeypatch
):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        win.live_session.begin(record_audio=False)
        old_generation = win.live_session._analysis_generation
        win.live_session.invalidate_analysis()
        sentinel = object()
        win.result = cast("object", sentinel)

        win.live_session.apply_analysis(object(), b"", generation=old_generation)

        assert win.result is sentinel
    finally:
        win.result = None
        win.close()


@pytest.mark.parametrize(
    "phase",
    [
        WorkflowPhase.FILE_ANALYSIS,
        WorkflowPhase.SPLICE_ANALYSIS,
        WorkflowPhase.FULL_REANALYSIS,
        WorkflowPhase.REPLACEMENT_DECISION,
    ],
)
def test_export_is_refused_while_any_analysis_phase_owns_the_workflow(
    qapp, tmp_path, monkeypatch, phase
):
    import numpy as np

    from v2m.core.edits import EditState
    from v2m.core.notes import Note
    from v2m.core.pipeline import AnalysisResult
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    result = AnalysisResult(
        source="live",
        duration_s=1.0,
        notes=[Note(0.0, 1.0, 60, 0.9)],
        tempo=None,
        key=None,
    )
    state = EditState(result, np.ones(12, dtype=np.float32), (), "replacement")
    try:
        if phase is WorkflowPhase.FILE_ANALYSIS:
            assert win.workflow.begin_file_analysis("take.wav") is not None
        elif phase is WorkflowPhase.FULL_REANALYSIS:
            assert win.workflow.begin_full_reanalysis(result, state.signal) is not None
        elif phase is WorkflowPhase.SPLICE_ANALYSIS:
            replacement = win.workflow.begin_replacement(state, 0, 0, False)
            assert replacement is not None
            assert win.workflow.begin_splice_analysis(replacement.token) is not None
        elif phase is WorkflowPhase.REPLACEMENT_DECISION:
            replacement = win.workflow.begin_replacement(state, 0, 0, False)
            assert replacement is not None
            assert win.workflow.begin_splice_analysis(replacement.token) is not None
            assert win.workflow.set_splice_window(replacement.token, (0.0, 1.0))
            assert win.workflow.complete_replacement_analysis(replacement.token) is not None
        else:
            pytest.fail(f"unexpected busy phase: {phase}")

        assert win.workflow.phase is phase
        sentinel = object()
        win.result = cast("object", sentinel)
        monkeypatch.setattr(
            mw, "write_take", lambda *_args, **_kwargs: pytest.fail("exported")
        )

        win.export_results()  # must return at the phase guard, not read the object

        assert win.result is sentinel
    finally:
        win.result = None
        win.close()


def test_an_accepted_file_start_mutates_the_page_and_wires_its_token(
    qapp, tmp_path, monkeypatch
):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "AnalysisThread", _Worker)
    win = mw.MainWindow()
    path = _audio_file(tmp_path)
    old_generation = win.live_session._analysis_generation
    try:
        win.start_analysis(str(path))

        worker = win.analyze_thread
        assert isinstance(worker, _Worker) and worker.started is True
        assert win.workflow.phase is mw.WorkflowPhase.FILE_ANALYSIS
        assert win.page_results.label_file.text() == path.name
        assert win.live_session._analysis_generation == old_generation + 1
        assert len(worker.progress.slots) == 1
        assert len(worker.finishedOk.slots) == 1
        assert len(worker.failed.slots) == 1
        assert len(worker.finished.slots) == 1

        worker.progress.slots[0](0.5, "reading")
        assert win.page_results.progress.value() == 50
        assert path.name in win.page_results.label_file.text()

        context = win.workflow.file_analysis
        assert context is not None
        token = context.token
        before = win.page_results.label_file.text()
        win._on_analysis_done(object(), token + 1)
        win._on_analysis_failed("late failure", token + 1)
        assert win.page_results.label_file.text() == before

        newer = _Worker("newer.wav", None)
        win.analyze_thread = newer
        win._on_analysis_thread_finished(worker)
        assert win.analyze_thread is newer

        win.live_session.apply_analysis(object(), b"", generation=old_generation)
        assert win.page_results.label_file.text() == before
    finally:
        win.analyze_thread = None
        win.close()


def test_a_replacement_capture_is_taken_over_and_stopped_before_the_file_runs(
    qapp, tmp_path, monkeypatch
):
    import numpy as np

    from v2m.core.edits import EditState
    from v2m.core.notes import Note
    from v2m.core.pipeline import AnalysisResult
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "AnalysisThread", _Worker)
    win = mw.MainWindow()
    path = _audio_file(tmp_path)
    replacement_state = EditState(
        AnalysisResult(
            source="live",
            duration_s=1.0,
            notes=[Note(0.0, 1.0, 60, 0.9)],
            tempo=None,
            key=None,
        ),
        np.ones(12, dtype=np.float32),
        ("live note",),
        "replacement",
    )
    thread = _RunningThread(mw)
    thread.take = cast(
        "object",
        SimpleNamespace(
            segmenter=SimpleNamespace(notes=[]),
            dropped_blocks=0,
            failed_blocks=0,
            last_block_error="",
        ),
    )
    try:
        assert win.workflow.begin_replacement(replacement_state, 0, 0, False) is not None
        win.live_session.thread = cast("object", thread)
        win.live_session.wire(cast("object", thread))
        old_generation = win.live_session._analysis_generation

        win.start_analysis(str(path))

        assert win.workflow.phase is mw.WorkflowPhase.FILE_ANALYSIS
        assert win.workflow.replacement is None
        assert thread.stopped is True, "the replacement capture was not stopped"
        assert win.live_session.thread is None
        assert isinstance(win.analyze_thread, _Worker)
        assert win.analyze_thread.started is True
        assert win.page_results.label_file.text() == path.name

        settled = win.result
        thread.analysisFinished.emit(object(), b"")
        assert win.result is settled, "an analysis from the replaced capture repainted the file"
        win.live_session.analysisArrived.emit(object(), b"", None, old_generation)
        assert win.result is settled
    finally:
        win.live_session.thread = None
        win.analyze_thread = None
        win.close()


class _RunningAnalysisWorker:
    """An AnalysisThread that stays alive until its `finished` signal."""

    def __init__(self, path, opts) -> None:
        self.path = path
        self.opts = opts
        self.progress = _Signal()
        self.finishedOk = _Signal()
        self.failed = _Signal()
        self.finished = _Signal()
        self.started = False
        self._running = False

    def start(self) -> None:
        self.started = True
        self._running = True

    def isRunning(self) -> bool:
        return self._running

    def finish(self) -> None:
        self._running = False
        self.finished.emit()


class _QueuedReplayWorker:
    """A replay worker whose lifetime the test controls."""

    instances: list[_QueuedReplayWorker] = []

    def __init__(self, stem) -> None:
        self.stem = stem
        self.done = _Signal()
        self.failed = _Signal()
        self.finished = _Signal()
        self.started = False
        self.stop_requested = False
        self._running = False
        type(self).instances.append(self)

    def start(self) -> None:
        self.started = True
        self._running = True

    def isRunning(self) -> bool:
        return self._running

    def stop(self) -> None:
        # A real ReplayWorker leaves the DSP after its current block, not in
        # the caller: the test must finish() it to model that window.
        self.stop_requested = True

    def wait(self, _milliseconds: int) -> bool:
        return True

    def finish(self) -> None:
        self._running = False
        self.finished.emit()


@pytest.mark.parametrize("failure", [False, True], ids=["success", "failure"])
def test_two_queued_replays_wait_for_the_analysis_thread(qapp, tmp_path, monkeypatch, failure):
    """Two replays wait for the file analysis thread, then chain without overlap."""
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "AnalysisThread", _RunningAnalysisWorker)
    monkeypatch.setattr(mw, "ReplayWorker", _QueuedReplayWorker)
    _QueuedReplayWorker.instances = []
    win = mw.MainWindow()
    outcome = _empty_file_analysis()
    try:
        win.take_ctl.enqueue_replay("take-one")
        win.take_ctl.enqueue_replay("take-two")

        win.start_analysis(str(_audio_file(tmp_path)))
        analysis = win.analyze_thread
        assert isinstance(analysis, _RunningAnalysisWorker) and analysis.isRunning()
        assert _QueuedReplayWorker.instances == []

        if failure:
            analysis.failed.emit("boom")
        else:
            win._analysis_started_at = 0.0
            analysis.finishedOk.emit(outcome)

        # The workflow is IDLE again, but the analysis QThread has not
        # returned yet: starting a replay here overlaps the two DSPs.
        assert _QueuedReplayWorker.instances == []
        assert win.take_ctl.replay_queue() == ["take-one", "take-two"]

        analysis.finish()
        assert win.analyze_thread is None
        assert len(_QueuedReplayWorker.instances) == 1
        first = _QueuedReplayWorker.instances[0]
        assert first.started and first.isRunning()
        assert win.take_ctl.replay_queue() == ["take-two"]

        first.finish()
        assert len(_QueuedReplayWorker.instances) == 2
        second = _QueuedReplayWorker.instances[1]
        assert second.started and second.isRunning()
        assert win.take_ctl.replay_queue() == []

        second.finish()
        assert not win.take_ctl.replay_running()
    finally:
        for worker in _QueuedReplayWorker.instances:
            worker.stop()
        win._replay_worker = None
        win.analyze_thread = None
        win.close()


@pytest.mark.parametrize("failure", [False, True], ids=["success", "failure"])
def test_a_file_analysis_waits_for_the_running_replay_then_the_queue_resumes(
    qapp, tmp_path, monkeypatch, failure
):
    """A running replay leaves the DSP before analysis; its stem keeps its turn."""
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "AnalysisThread", _RunningAnalysisWorker)
    monkeypatch.setattr(mw, "ReplayWorker", _QueuedReplayWorker)
    _QueuedReplayWorker.instances = []
    win = mw.MainWindow()
    outcome = _empty_file_analysis()
    try:
        win.take_ctl.enqueue_replay("take-one")
        win.take_ctl.enqueue_replay("take-two")
        win._pump_replay_queue()
        interrupted = _QueuedReplayWorker.instances[0]
        assert interrupted.isRunning()

        win.start_analysis(str(_audio_file(tmp_path)))

        # The replay stops asynchronously and its stem goes back to the
        # front; the analysis must not start before the thread has left.
        assert interrupted.stop_requested
        assert win.analyze_thread is None
        assert win.workflow.phase is mw.WorkflowPhase.IDLE
        assert win.statusBar().currentMessage() == tr("ui status analysis waits replay")
        assert win.take_ctl.replay_queue() == ["take-one", "take-two"]

        interrupted.finish()
        analysis = win.analyze_thread
        assert isinstance(analysis, _RunningAnalysisWorker) and analysis.isRunning()
        assert win.statusBar().currentMessage() == ""
        assert win.take_ctl.replay_queue() == ["take-one", "take-two"]

        if failure:
            analysis.failed.emit("boom")
        else:
            win._analysis_started_at = 0.0
            analysis.finishedOk.emit(outcome)

        # The analysis thread still owns the DSP even though the workflow is
        # IDLE: neither queued replay may start yet.
        assert len(_QueuedReplayWorker.instances) == 1
        assert win.take_ctl.replay_queue() == ["take-one", "take-two"]

        analysis.finish()
        assert win.analyze_thread is None
        assert len(_QueuedReplayWorker.instances) == 2
        resumed = _QueuedReplayWorker.instances[1]
        assert resumed.started and resumed.isRunning()
        assert resumed.stem.name == "take-one"
        assert win.take_ctl.replay_queue() == ["take-two"]

        resumed.finish()
        assert len(_QueuedReplayWorker.instances) == 3
        second = _QueuedReplayWorker.instances[2]
        assert second.started and second.isRunning()
        assert second.stem.name == "take-two"
        assert win.take_ctl.replay_queue() == []

        second.finish()
        assert not win.take_ctl.replay_running()
    finally:
        for worker in _QueuedReplayWorker.instances:
            worker.stop()
        win._replay_worker = None
        win.analyze_thread = None
        win.close()


def test_closing_the_window_cancels_a_pending_file_analysis(qapp, tmp_path, monkeypatch):
    """A deferred file request must not start pYIN after closeEvent."""
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "AnalysisThread", _RunningAnalysisWorker)
    monkeypatch.setattr(mw, "ReplayWorker", _QueuedReplayWorker)
    _QueuedReplayWorker.instances = []
    win = mw.MainWindow()
    try:
        win.take_ctl.enqueue_replay("take-one")
        win.take_ctl.enqueue_replay("take-two")
        win._pump_replay_queue()
        interrupted = _QueuedReplayWorker.instances[0]

        win.start_analysis(str(_audio_file(tmp_path)))
        assert win._pending_analysis_path is not None

        win.close()
        assert win._pending_analysis_path is None

        # The replay's finished signal is still delivered by Qt after close.
        interrupted.finish()
        assert win.analyze_thread is None
        assert len(_QueuedReplayWorker.instances) == 1
    finally:
        for worker in _QueuedReplayWorker.instances:
            worker.stop()
        analysis = win.analyze_thread
        if isinstance(analysis, _RunningAnalysisWorker):
            analysis.finish()
        win._replay_worker = None
        win.analyze_thread = None
        win.close()


def test_a_file_failure_resumes_the_queued_replay(qapp, tmp_path, monkeypatch):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "ReplayWorker", _ReplayWorker)
    win = mw.MainWindow()
    try:
        start = win.workflow.begin_file_analysis("take.wav")
        assert start is not None
        win.take_ctl.enqueue_replay("queued-take")

        win._on_analysis_failed("boom", start.run.token)

        worker = win._replay_worker
        assert isinstance(worker, _ReplayWorker) and worker.started
        assert win.take_ctl.replay_queue() == []
    finally:
        win._replay_worker = None
        win.close()


def test_a_file_completion_resumes_the_queued_replay(qapp, tmp_path, monkeypatch):
    import numpy as np

    from v2m.core.pipeline import AnalysisResult, FileAnalysis
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    monkeypatch.setattr(mw, "ReplayWorker", _ReplayWorker)
    win = mw.MainWindow()
    result = AnalysisResult(
        source="take.wav",
        duration_s=1.0,
        notes=[],
        tempo=None,
        key=None,
    )
    outcome = FileAnalysis(
        analysis=result,
        audio=np.zeros(64, dtype=np.float32),
        cache_used=False,
    )
    win._analysis_started_at = 0.0
    try:
        start = win.workflow.begin_file_analysis("take.wav")
        assert start is not None
        win.take_ctl.enqueue_replay("queued-take")

        win._on_analysis_done(outcome, start.run.token)

        worker = win._replay_worker
        assert isinstance(worker, _ReplayWorker) and worker.started
        assert win.take_ctl.replay_queue() == []
    finally:
        win._replay_worker = None
        win.close()

"""Shared lifecycle, signals and priority for the GUI background workers."""

from __future__ import annotations

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import pyqtSignal

from v2m.core.pipeline import LIVE_CONF, AnalyzeOptions
from v2m.gui import workers


class ProbeWorker(workers.BackgroundAnalysisThread):
    """Expose the shared run method without invoking the audio pipeline."""

    completed = pyqtSignal(str)

    def __init__(self, failure: Exception | None = None):
        super().__init__()
        self.failure = failure
        self.calls = 0

    def _run_analysis(self) -> None:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        self.completed.emit("done")


def test_shared_worker_lowers_priority_and_emits_success(qapp, monkeypatch):
    priority_threads = []
    monkeypatch.setattr(
        workers,
        "lower_background_priority",
        lambda: priority_threads.append(threading.get_ident()),
    )
    worker = ProbeWorker()
    analysis_threads = []
    original_run_analysis = worker._run_analysis

    def record_analysis_thread():
        analysis_threads.append(threading.get_ident())
        original_run_analysis()

    worker._run_analysis = record_analysis_thread
    success = []
    failures = []
    worker.completed.connect(success.append)
    worker.failed.connect(failures.append)

    worker.start()
    assert worker.wait(5_000), "the worker thread did not finish"
    qapp.processEvents()

    assert len(priority_threads) == 1
    assert priority_threads == analysis_threads
    assert priority_threads[0] != threading.get_ident()
    assert worker.calls == 1
    assert success == ["done"]
    assert failures == []


def test_shared_worker_converts_analysis_errors_to_failure_signal(monkeypatch):
    monkeypatch.setattr(workers, "lower_background_priority", lambda: None, raising=False)
    worker = ProbeWorker(ValueError("pipeline failed"))
    success = []
    failures = []
    worker.completed.connect(success.append)
    worker.failed.connect(failures.append)

    worker.run()

    assert worker.calls == 1
    assert success == []
    assert failures == ["pipeline failed"]


def test_worker_signals_inherit_common_failure_contract():
    assert workers.AnalysisThread.failed is workers.BackgroundAnalysisThread.failed
    assert workers.SignalAnalysisThread.failed is workers.BackgroundAnalysisThread.failed
    assert workers.FullReanalysisThread.failed is workers.BackgroundAnalysisThread.failed


def test_file_worker_forwards_pipeline_progress_and_outcome(monkeypatch):
    expected = object()
    captured = {}

    def analyze_file(source, *, opts, progress):
        captured.update(source=source, opts=opts)
        progress(0.25, "stage")
        return expected

    monkeypatch.setattr("v2m.core.pipeline.analyze_file", analyze_file)
    worker = workers.AnalysisThread("voice.wav", AnalyzeOptions())
    progress = []
    completed = []
    worker.progress.connect(lambda fraction, message: progress.append((fraction, message)))
    worker.finishedOk.connect(completed.append)

    worker._run_analysis()

    assert captured == {"source": "voice.wav", "opts": worker.opts}
    assert progress == [(0.25, "stage")]
    assert completed == [expected]


def test_signal_worker_preserves_float32_buffer_and_emits_result(monkeypatch):
    expected = object()
    captured = {}

    def analyze_signal(signal, sr, *, source, opts):
        captured.update(signal=signal, sr=sr, source=source, opts=opts)
        return expected

    monkeypatch.setattr("v2m.core.pipeline.analyze_signal", analyze_signal)
    original = np.arange(8, dtype=np.float64)
    worker = workers.SignalAnalysisThread(original, 22050, "live")
    completed = []
    worker.finishedOk.connect(lambda result, signal: completed.append((result, signal)))

    worker._run_analysis()

    assert worker.signal.dtype == np.float32
    assert captured["signal"] is worker.signal
    assert captured["sr"] == 22050
    assert captured["source"] == "live"
    assert captured["opts"].min_conf == LIVE_CONF
    assert completed == [(expected, worker.signal)]


def test_full_reanalysis_copies_signal_and_forwards_progress(monkeypatch):
    expected = object()
    captured = {}

    def analyze_signal(signal, sr, *, source, opts, progress):
        captured.update(signal=signal, sr=sr, source=source, opts=opts)
        progress(0.75, "reading")
        return expected

    monkeypatch.setattr("v2m.core.pipeline.analyze_signal", analyze_signal)
    original = np.arange(8, dtype=np.float32)
    options = AnalyzeOptions(min_note_s=0.08)
    worker = workers.FullReanalysisThread(original, 22050, "take.wav", options)
    progress = []
    completed = []
    worker.progress.connect(lambda fraction, message: progress.append((fraction, message)))
    worker.finishedOk.connect(completed.append)

    original[0] = -99.0
    worker._run_analysis()

    assert worker.signal[0] == 0.0
    assert captured == {
        "signal": worker.signal,
        "sr": 22050,
        "source": "take.wav",
        "opts": options,
    }
    assert progress == [(0.75, "reading")]
    assert completed == [expected]


# --- background priority (was test_priority.py) ----------------------------

def _in_thread(fn) -> list:
    """Run fn in a fresh thread, return [result] or [exception]."""
    out: list = []

    def run() -> None:
        try:
            out.append(fn())
        except Exception as e:  # surfaced to the test, never swallowed
            out.append(e)

    t = threading.Thread(target=run)
    t.start()
    t.join(5.0)
    return out


def test_a_lowering_platform_reports_true_once_then_noop(monkeypatch):
    # a platform that ACCEPTS the call: the first answer is True, the
    # second call in the same thread is a no-op (False) — the once-per-
    # thread contract, deterministically
    monkeypatch.setattr(workers.sys, "platform", "win32")

    class FakeWindll:
        class kernel32:
            @staticmethod
            def GetCurrentThread():
                return 1

            @staticmethod
            def SetThreadPriority(handle, prio):
                return True

    import ctypes

    monkeypatch.setattr(ctypes, "windll", FakeWindll(), raising=False)
    first, second = [], []

    def worker():
        first.append(workers.lower_background_priority())
        second.append(workers.lower_background_priority())

    t = threading.Thread(target=worker)
    t.start()
    t.join(5.0)
    assert first == [True], f"the first call must report the lowering: {first}"
    assert second == [False], "a second call in the same thread must be a no-op"


def test_a_new_thread_is_lowered_again():
    # the flag is thread-LOCAL: every worker pays its own call
    results = _in_thread(workers.lower_background_priority)
    results2 = _in_thread(workers.lower_background_priority)
    assert len(results) == 1 and not isinstance(results[0], Exception)
    assert len(results2) == 1 and not isinstance(results2[0], Exception)


def test_a_raising_platform_degrades_to_the_status_quo(monkeypatch):
    # best-effort by contract: a priority API that raises leaves the thread
    # at the default priority, the function returns False, NO exception
    monkeypatch.setattr(workers._local, "done", False, raising=False)
    monkeypatch.setattr(workers.sys, "platform", "win32")

    def boom(*_a, **_k):
        raise OSError("refused")

    import ctypes

    monkeypatch.setattr(ctypes, "windll", None, raising=False)  # attribute walk raises
    out = _in_thread(workers.lower_background_priority)
    assert out == [False], f"expected a silent False, got {out}"

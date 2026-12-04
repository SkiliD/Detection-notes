"""Background workers: priority, the analysis threads, the take's replay.

Everything the GUI runs OFF its own thread. They share two contracts: never
block the UI (queued signals, a stop flag instead of joining) and never starve
the capture (each run lowers its own thread's priority first, best-effort).
The replay adds the third rule learned elsewhere: never patch a global — its
fake stream is INJECTED through `core.replay.replay_take`, so a replay cannot
race the real microphone.

The detailed contracts live on the classes; they travel together because they
are read and reviewed together.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread

from ..core.pipeline import AnalyzeOptions
from ..core.replay import engine_fingerprint, replay_take
from .qt_stubs import signal

# --- background priority ------------------------------------------------

_local = threading.local()


def lower_background_priority() -> bool:
    """Lower the CALLING thread's OS priority; True when it took effect.

    Called once per background worker thread at its start (thread-local:
    each new worker is lowered again). Windows uses the current thread's
    priority (THREAD_MODE_BACKGROUND_BEGIN falls back to the "lowest"
    step when refused); POSIX best-effort adjusts the nice value — Linux
    applies it per-thread, macOS per-process, which is still the right
    direction for a desktop box where the only foreground work IS the
    capture.
    """
    if getattr(_local, "done", False):
        return False  # one call per thread: re-lowering is refused
    try:
        if sys.platform == "win32":
            import ctypes

            GetCurrentThread = ctypes.windll.kernel32.GetCurrentThread
            GetCurrentThread.restype = ctypes.c_void_p
            handle = GetCurrentThread()  # pseudo-handle: valid IN THIS thread
            THREAD_MODE_BACKGROUND_BEGIN = 0x00010000
            ok = ctypes.windll.kernel32.SetThreadPriority(
                ctypes.c_void_p(handle), THREAD_MODE_BACKGROUND_BEGIN
            )
            if not ok:
                # Vista+: background mode can be refused (foreground window
                # rules) — degrade to the "lowest" step, still below the GUI
                ok = ctypes.windll.kernel32.SetThreadPriority(
                    ctypes.c_void_p(handle), -2  # THREAD_PRIORITY_LOWEST
                )
            _local.done = bool(ok)
            return _local.done
        import os

        if hasattr(os, "nice"):
            os.nice(10)  # POSIX: yield to every default-priority thread
            _local.done = True
            return True
    except Exception:
        pass  # best-effort: the status quo is an acceptable fallback
    return False


# --- analysis threads ----------------------------------------------------

class BackgroundAnalysisThread(QThread):
    """Run one background analysis with shared priority and error handling."""

    failed = signal(str)

    def run(self) -> None:
        """Lower this worker's priority, then convert analysis errors to a signal."""
        lower_background_priority()
        try:
            self._run_analysis()
        except Exception as error:
            self.failed.emit(str(error))

    def _run_analysis(self) -> None:
        """Perform the specialization's pipeline call and emit its result."""
        raise NotImplementedError


class AnalysisThread(BackgroundAnalysisThread):
    """Run one file analysis and publish its complete outcome."""

    progress = signal(float, str)
    finishedOk = signal(object)

    def __init__(self, source: str, opts: AnalyzeOptions):
        super().__init__()
        self.source = source
        self.opts = opts

    def _run_analysis(self) -> None:
        from ..core.pipeline import analyze_file

        outcome = analyze_file(
            self.source,
            opts=self.opts,
            progress=lambda fraction, message: self.progress.emit(fraction, message),
        )
        self.finishedOk.emit(outcome)


class SignalAnalysisThread(BackgroundAnalysisThread):
    """Analyze an edited in-memory take without blocking the GUI thread."""

    finishedOk = signal(object, object)

    def __init__(self, signal: np.ndarray, sr: int, source: str):
        super().__init__()
        self.signal = np.asarray(signal, dtype=np.float32)
        self.sr = sr
        self.source = source

    def _run_analysis(self) -> None:
        from ..core.pipeline import LIVE_CONF, analyze_signal
        from ..core.pipeline import AnalyzeOptions as PipelineOptions

        result = analyze_signal(
            self.signal,
            self.sr,
            source=self.source,
            opts=PipelineOptions(min_conf=LIVE_CONF),
        )
        self.finishedOk.emit(result, self.signal)


class FullReanalysisThread(BackgroundAnalysisThread):
    """Rebuild vocal evidence from the retained audio, then interpret it."""

    progress = signal(float, str)
    finishedOk = signal(object)

    def __init__(self, signal: np.ndarray, sr: int, source: str, opts: AnalyzeOptions):
        super().__init__()
        self.signal = np.asarray(signal, dtype=np.float32).copy()
        self.sr = sr
        self.source = source
        self.opts = opts

    def _run_analysis(self) -> None:
        from ..core.pipeline import analyze_signal

        result = analyze_signal(
            self.signal,
            self.sr,
            source=self.source,
            opts=self.opts,
            progress=lambda fraction, message: self.progress.emit(fraction, message),
        )
        self.finishedOk.emit(result)


# --- the finished take, replayed through the real chain ------------------

class ReplayWorker(QThread):
    """One take's cross-check: replay its WAV, archive the gap, emit once.

    `done` carries the audit row (the same dict `replay_take` returns);
    `failed` carries the message — the take is already exported either way,
    so both signals are informational. `stop()` sets the worker's stop
    flag: a running replay finishes its current block, skips the rest of
    the wait loop and the archive, and returns promptly.
    """

    done = signal(dict)
    failed = signal(str)

    def __init__(self, stem: Path, stream_factory=None, parent=None) -> None:
        super().__init__(parent)
        self.stem = Path(stem)
        self.stream_factory = stream_factory
        self._stop_flag = False

    def stop(self) -> None:
        """Break the replay's wait loop; the thread then exits on its own."""
        self._stop_flag = True

    def run(self) -> None:
        # the replay only has to finish EVENTUALLY: below the capture's
        # priority, so a queued cross-check cannot starve a live drain
        # (the lowering rule lives in this module)
        lower_background_priority()
        wav = Path(str(self.stem) + ".wav")
        if not wav.exists():
            return  # the box was off for this take: nothing to replay
        try:
            row = replay_take(
                wav,
                stream_factory=self.stream_factory,
                stop=lambda: self._stop_flag,
            )
        except Exception as e:  # the take is exported; a replay failure is noise
            self.failed.emit(str(e))
            return
        if self._stop_flag:
            return
        # the audit REPLACES the export-time sidecar (same stem, one writer:
        # this thread), in the BLOCK shape (`live`/`final`, the vocabulary
        # `core.compare.classify` writes and every reader — the coherence
        # aggregator, `core.compare.explain` — expects), not the script table's row
        # (`live_notes`/`final_notes`)
        from ..core.compare import write_sidecar

        # (the sidecar PATH itself is the artifact contract's: takes.SIDECAR_SUFFIX
        # through write_sidecar — this thread never spells a suffix)

        block = {
            "live": row["live_notes"],
            "final": row["final_notes"],
            "contours": row["contours"],
            "off1": row["off1"],
            "moved": row["moved"],
            "absorbed": row["absorbed"],
            "rate": row["rate"],
            # the replay's own honesty counter: a hollow live reading stays
            # legible in the archive, not only in the moment's status line
            "dropped": row["dropped"],
            "drain_min": row["drain_min"],
            # the engine that measured THIS audit: `scripts/replay_takes.py
            # --changed` re-derives only the takes an OLDER engine read
            "engine": engine_fingerprint(),
        }
        write_sidecar(self.stem, block)
        self.done.emit(row)

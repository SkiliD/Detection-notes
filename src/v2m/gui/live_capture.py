"""How a live capture RUNS: the thread, the render state, the wiring.

`MainWindow` composes `gui/live_producer.py`, never this module. The two
halves answer different questions: this one owns WHAT a capture does —
open the endpoint, publish the take's events on Qt signals, swap the
render state of a new take, hand its closed notes over at the stop, keep
the microphone's own failure sentence — while the producer owns WHEN the
application wants one, because those commands read and write the
window's pages, workflow and playback.

So nothing here reaches for the window. That is not a promise but a
measurement: `tests/test_live_host_surface.py` reads this module's AST
and requires its window surface to be EMPTY, while the producer's is the
frozen list. A capture fact that needs the window is a command, and a
command belongs in the producer.

The thread's events arrive on the worker thread. A lambda only EMITS a
signal from there; every slot below is a bound method of a QObject, so
Qt delivers it on the GUI thread and the pages are never touched from
the capture thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, QThread

from ..core import audio_io, capture_failure, driver_fx
from ..core.audio_io import LiveCapture
from ..core.i18n import tr
from ..core.live_session import LiveEvent, LiveTake
from ..core.liveseg import LiveNoteSegmenter
from .analysis_workflow import AnalysisWorkflow, WorkflowPhase
from .live_take_facts import LiveRenderState
from .qt_stubs import signal

if TYPE_CHECKING:
    from .live_page import LivePage
    from .live_session_controller import LiveSessionController


class LiveThread(QThread):
    """Qt adapter around the shared :class:`LiveTake` lifecycle.

    Recognition lives in `core.live_session`; this thread only shuttles its
    typed events onto Qt signals so the GUI thread can render them. The
    final analysis also runs here (it costs seconds), and its result lands
    on `analysisFinished` with the signal bytes the results page needs.
    """

    blockStats = signal(float, float)
    pitchFrame = signal(float, float)
    noteFrame = signal(object)
    finderFrame = signal(object, object, object)
    gridChanged = signal(object)  # BeatGrid: the take's live grid policy
    liveNoteClosed = signal(object)  # one closed LiveNote (intonation feed)
    captureOpened = signal(bool)  # the take opened (True = raw/exclusive)
    analysisFinished = signal(object, bytes)
    failed = signal(str, bytes)  # the error + the take's signal (the trace reads it)

    def __init__(
        self,
        device: int | None = None,
        device_name: str | None = None,
        exclusive: bool = False,
        stream_factory: "audio_io.StreamFactory | None" = None,
    ):
        super().__init__()
        self._stop = False
        self.device = device
        self.device_name = device_name or "System default"
        self.exclusive = exclusive
        # None = the real microphone; a test injects an opener that refuses,
        # exactly as `LiveTake` allows (never a patch of `audio_io.sd`)
        self.stream_factory = stream_factory
        self.take: LiveTake | None = None
        # A capture that never OPENED is the microphone's own failure and earns
        # the page's names; a later failure is the take's. `failure_key` is set
        # only in the first case, and only there does the window rewrite the
        # sentence.
        self.capture_started = False
        self.failure_key = ""

    def _on_take_event(self, event: LiveEvent) -> None:
        """Forward one LiveTake event to its Qt signal (worker thread)."""
        if event.kind == "block":
            self.blockStats.emit(event.time_s, event.rms)
        elif event.kind == "pitch" and event.pitch is not None:
            self.pitchFrame.emit(*event.pitch)
        elif event.kind == "note":
            self.noteFrame.emit(event.pitch)
            self.finderFrame.emit(event.pitch, event.confirmed_pitch, event.heard_pitch)
        elif event.kind == "note_closed":
            # the grid is published by its single owner (LiveTake); the GUI
            # consumes it, it never re-derives the approximate BPM itself
            self.gridChanged.emit(event.grid)
            if event.note is not None:
                self.liveNoteClosed.emit(event.note)
        elif event.kind == "failed" and event.error:
            # the take's signal rides along: the failure diagnostic (the
            # trace) needs the audio to name the folder and the duration
            sig = event.signal.tobytes() if event.signal is not None else b""
            self.failed.emit(event.error, sig)

    def run(self) -> None:
        self.take = LiveTake(
            on_event=self._on_take_event,
            device=self.device,
            exclusive=self.exclusive,
            stream_factory=self.stream_factory,
        )  # default thresholds (pipeline)
        try:
            self.take.start()
            self.capture_started = True
            # what the capture really OPENED (a refused raw open falls back
            # silently): the page must name the mode it actually got
            self.captureOpened.emit(self.take.raw_capture)
            while not self._stop:
                self.msleep(50)
            self.take.stop()
            result, signal = self.take.finalize()
            self.analysisFinished.emit(result, signal.tobytes())
        except Exception as error:
            # a finalization failure was already published as a "failed"
            # event by LiveTake — don't report the same error twice
            if self.take is None or not self.take.error_emitted:
                # a stream that never opened is the microphone's failure, and
                # only it earns the page's three names (see `capture_failure`)
                if not self.capture_started:
                    self.failure_key = capture_failure.capture_failure_key(error)
                    # the page keeps the same pair: the sentence names the cause,
                    # the console keeps what the driver actually said
                    print(f"[live] capture failed: {error}")
                # no event carried the signal (the failure happened outside
                # the take): the diagnostic degrades to "no audio", never a
                # guess about the take's content
                self.failed.emit(str(error), b"")

    @property
    def segmenter(self) -> LiveNoteSegmenter | None:
        return self.take.segmenter if self.take is not None else None

    @property
    def capture(self) -> LiveCapture | None:
        return self.take.capture if self.take is not None else None

    @property
    def raw_capture(self) -> bool:
        return self.take.raw_capture if self.take is not None else False

    def stop(self) -> None:
        self._stop = True

    def elapsed(self) -> float:
        return self.take.elapsed if self.take is not None else 0.0


@dataclass(frozen=True)
class StopFacts:
    """What one stop left behind; the caller applies it.

    `failed_blocks` and `last_block_error` are the blocks the live DSP
    REFUSED: the WAV keeps them, the live reading does not, and the
    caller announces them (the drain's own console line never reached
    the eye).
    """

    had_take: bool
    dropped_blocks: int
    failed_blocks: int = 0
    last_block_error: str = ""


class CaptureMechanism(QObject):
    """One capture's mechanism: the thread, the render state, the wiring.

    The half of the cycle that needs no window: `begin` swaps the state
    for a new take, `attach`/`wire` bind ONE thread to the page and to
    this object, `stop` hands the take's closed notes over and reports
    what it lost, `capture_opened` reports the endpoint that really
    opened, `fail` publishes a failure. What those facts MEAN is the
    caller's business (`gui/live_producer.LiveTakeSession`), which is why
    every one of them is a return value or a signal here.
    """

    analysisArrived = signal(object, bytes, object, int)
    gridChanged = signal(object)  # the metronome follows the take's grid
    replacementFailed = signal(str)  # the window cancels the replacement
    _failedArrived = signal(str, bytes, object, int)

    def __init__(
        self,
        page: "LivePage",
        workflow: AnalysisWorkflow,
        take_ctl: LiveSessionController,
    ) -> None:
        super().__init__()
        self._page = page
        self._workflow = workflow
        self._take = take_ctl
        self._state = LiveRenderState()
        self._thread: LiveThread | None = None
        # One capture generation invalidates every analysis/failure still
        # queued for a take the application has moved past. A new capture and
        # a file takeover each bump it; the signal lambda captures its own.
        self._analysis_generation = 0
        self._failedArrived.connect(self._on_failed_event)

    @property
    def state(self) -> LiveRenderState:
        return self._state

    @state.setter
    def state(self, value: LiveRenderState) -> None:
        self._state = value

    @property
    def thread(self) -> LiveThread | None:
        return self._thread

    @thread.setter
    def thread(self, value: LiveThread | None) -> None:
        self._thread = value

    def begin(self, record_audio: bool) -> LiveRenderState:
        """The new take owns every buffer: one swap, nothing left to forget."""
        self._analysis_generation += 1
        self._state = LiveRenderState()
        self._state.record_audio = record_audio
        return self._state

    def invalidate_analysis(self) -> None:
        """Drop every analysis/failure queued for the capture just left.

        The file takeover calls this AFTER the workflow accepted the run but
        BEFORE the page changes. A live reading that finished while the user
        was opening the file then cannot repaint the file page.
        """
        self._analysis_generation += 1

    def attach(self, thread: LiveThread, replacement_token: int | None) -> None:
        """Bind the take's thread, wire it, then let it capture."""
        self._thread = thread
        self.wire(thread, replacement_token)
        thread.start()
        self._page.start_timer()

    def wire(self, thread: LiveThread, replacement_token: int | None = None) -> None:
        """Connect ONE capture thread to the page and to this mechanism.

        A NAMED seam, not lines buried in `attach`: a test hands it a
        thread carrying the real signals, emits them and reads the page's
        own effect, so a connection deleted here reddens the suite instead
        of silently blanking a live take. `attach` is the production
        caller; nothing else may bind these signals.
        """
        page = self._page
        thread.blockStats.connect(page.on_block)
        # the pitch's ONE route: the cloud AND whatever a host reads on it
        thread.pitchFrame.connect(self._on_pitch)
        thread.noteFrame.connect(page.on_note)
        thread.gridChanged.connect(self._on_grid)
        thread.liveNoteClosed.connect(page.on_live_note_closed)
        thread.captureOpened.connect(self.capture_opened)
        # The token belongs to THIS take: a queued analysis must be judged
        # against the take that produced it, never the one started since. The
        # generation is the same rule for a take the application has left
        # entirely (a file takeover, or a fresh capture).
        generation = self._analysis_generation
        thread.analysisFinished.connect(
            lambda result, signal, token=replacement_token, gen=generation: self._analysis_arrived(
                result, signal, token, gen
            )
        )
        thread.failed.connect(
            lambda error, signal, token=replacement_token, gen=generation: self._failed_arrived(
                error, signal, token, gen
            )
        )

    def _analysis_arrived(self, result, signal_bytes: bytes, token, generation: int) -> None:
        """Publish a completed reading only while its capture is still current.

        The generation rides on the signal too: this method may run before the
        GUI slot does, and a file takeover can land in between. `apply_analysis`
        checks the delivered generation again.
        """
        if generation != self._analysis_generation:
            return
        self.analysisArrived.emit(result, signal_bytes, token, generation)

    def _failed_arrived(
        self, error: str, signal_bytes: bytes, token, generation: int
    ) -> None:
        """Publish a failure only while its capture is still current."""
        if generation != self._analysis_generation:
            return
        self._failedArrived.emit(error, signal_bytes, token, generation)

    def stop(self) -> StopFacts:
        """End the take: hand its notes over, drain, report what it lost.

        The final analysis arrives QUEUED, after the caller returns and
        the thread reference is gone: the closed segmenter hands its notes
        over HERE, in every path (a mic that ends its stream on its own is
        not `isRunning()` and its notes still belong to the take).
        """
        thread = self._thread
        if thread is None:
            return StopFacts(had_take=False, dropped_blocks=0)
        segmenter = getattr(thread, "segmenter", None)
        if segmenter is not None and segmenter.notes:
            self._state.closed_notes = list(segmenter.notes)
        if thread.isRunning():
            self._page.announce(
                tr("ui stopping saved") if self._state.record_audio else tr("ui stopping memory")
            )
            thread.stop()
            # the capture thread drains its queued blocks: give it room
            # before the reference goes away. A Ctrl+C at the launching
            # console lands HERE (the wait is where the GUI thread sits).
            thread.wait(6000)
        take = thread.take
        dropped = take.dropped_blocks if take is not None else 0
        failed = take.failed_blocks if take is not None else 0
        last_error = take.last_block_error if take is not None else ""
        self._thread = None
        return StopFacts(
            had_take=True,
            dropped_blocks=dropped,
            failed_blocks=failed,
            last_block_error=last_error,
        )

    def capture_opened(self, raw: bool) -> None:
        """Report the endpoint the capture ACTUALLY opened, and its processing."""
        thread = self._thread
        name = thread.device_name if thread is not None else ""
        self._page.set_driver_effects(not raw and driver_fx.driver_effects_active(name))

    def fail(
        self,
        error: str,
        signal_bytes: bytes = b"",
        replacement_token: int | None = None,
        generation: int | None = None,
    ) -> None:
        """Announce a failed take, store its audio, leave the trace (ADR 0031).

        The event's signal is stored FIRST: the diagnostic names the folder
        and the duration from it. A replacement failure cancels through the
        window (it owns the workflow); a superseded event or capture generation
        is dropped.
        """
        if generation is not None and generation != self._analysis_generation:
            return
        if replacement_token is not None:
            if not self._workflow.is_current(replacement_token, WorkflowPhase.REPLACEMENT_CAPTURE):
                return
            self.replacementFailed.emit(error)
            return
        if self._workflow.replacement_pending:
            self.replacementFailed.emit(error)
            return
        thread = self._thread
        self._page.on_failed(
            capture_failure.capture_failure_message(
                error, thread.failure_key if thread is not None else ""
            )
        )
        self._take.set_signal(signal_bytes)
        self._take.fail_take()  # contract: never raises

    def _on_pitch(self, t: float, hz: float) -> None:
        """One recognised pitch lands on the page; a host may read it too."""
        self._page.on_pitch(t, hz)

    def _on_grid(self, grid) -> None:
        """Consume the take's live grid (published by its owner, LiveTake)."""
        self._state.grid = grid
        self.gridChanged.emit(grid)

    def _on_failed_event(
        self, error: str, signal_bytes: bytes, token, generation: int
    ) -> None:
        self.fail(error, signal_bytes, token, generation)

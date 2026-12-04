"""One auxiliary microphone capture, owned as a lifecycle.

The finder and the calibration card both open a capture that is not the
take's, and both need the same facts: a thread built from the shared
endpoint factory, a bounded stop, the endpoint it resolved, and the
microphone's own failure key (the one sentence the pages may rewrite).
This module owns that cycle: the thread, its start, its bounded stop and
its last failure. It knows nothing about notes, rounds, pages or sentences.
Callers connect their own frame signals through the factory (before
`start`), and render the two facts this object publishes:

- `failed(message, failure_key)` — the capture refused; the caller owns the
  human sentence, exactly as `capture_failure` does for the take.
- `capture_opened(raw)` — the endpoint really opened, and whether its raw
  path bypassed the driver's effects chain.

The take's own capture is NOT this object: `LiveTakeSession` owns it, and
its thread carries the take's signal and analysis. This session serves the
auxiliary captures only, so a page can never mistake one for the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from PyQt6.QtCore import QObject

from .qt_stubs import signal

if TYPE_CHECKING:
    from .live_capture import LiveThread


class MicSession(QObject):
    """The start/stop/failure cycle of one auxiliary capture."""

    failed = signal(str, str)  # the driver's message, the failure key
    capture_opened = signal(bool)  # True = the raw/exclusive open applied

    def __init__(
        self,
        thread_factory: Callable[[], "LiveThread"],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._thread_factory = thread_factory
        self._thread: "LiveThread | None" = None
        self._failure_key = ""
        self._device_name = ""

    @property
    def thread(self) -> "LiveThread | None":
        """The thread this session owns, for the caller's own signal wiring."""
        return self._thread

    @property
    def running(self) -> bool:
        """True while the capture thread is running."""
        thread = self._thread
        return thread is not None and thread.isRunning()

    @property
    def failure_key(self) -> str:
        """The last capture's failure key ("" when it opened and failed later)."""
        return self._failure_key

    @property
    def device_name(self) -> str:
        """The endpoint this capture resolved when it was built."""
        return self._device_name

    def start(self) -> bool:
        """Build and start one capture; False when one is already running.

        The factory is where a caller connects its own frame signals: they
        must be bound before the thread starts, or the first block is lost.
        """
        if self.running:
            return False
        self.stop()  # a stopped-but-not-released capture must not linger
        thread = self._thread_factory()
        self._thread = thread
        self._failure_key = ""
        self._device_name = getattr(thread, "device_name", "")
        thread.failed.connect(self._on_failed)
        thread.captureOpened.connect(self._on_capture_opened)
        thread.start()
        return True

    def stop(self) -> None:
        """Stop and join the capture (bounded); the take's thread is untouched."""
        thread = self._thread
        self._thread = None
        if thread is None:
            return
        self._failure_key = getattr(thread, "failure_key", "")
        # stop() before the isRunning() check: a thread that was started but
        # has not reached run() yet must still be told to stop, or it would
        # begin after this session already dropped it
        thread.stop()
        if thread.isRunning():
            thread.wait(6000)

    def _on_failed(self, message: str, _signal: bytes) -> None:
        """Publish the failure with the key read BEFORE the thread is dropped."""
        thread = self._thread
        key = getattr(thread, "failure_key", "") if thread is not None else ""
        self._failure_key = key
        self.stop()
        self.failed.emit(message, key)

    def _on_capture_opened(self, raw: bool) -> None:
        """Re-publish the capture's real open mode on this session's signal."""
        self.capture_opened.emit(bool(raw))


__all__ = ["MicSession"]

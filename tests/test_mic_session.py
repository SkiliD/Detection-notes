"""The auxiliary capture session: one start, one bounded stop, one failure.

The finder and the calibration card share this cycle. These tests use a
real QThread fake (signals included) so the session's queued `failed` and
`capture_opened` paths are exercised, not merely its attributes.
"""

from __future__ import annotations

import time

import pytest
from PyQt6.QtCore import QThread, pyqtSignal

from v2m.gui.mic_session import MicSession


class FakeThread(QThread):
    """A capture that starts, reports its open mode and then idles."""

    failed = pyqtSignal(str, bytes)
    captureOpened = pyqtSignal(bool)

    def __init__(self, name: str = "Fake mic", failure_key: str = "") -> None:
        super().__init__()
        self.device_name = name
        self.failure_key = failure_key
        self._stop = False

    def run(self) -> None:  # noqa: D102 - QThread's entry point
        self.captureOpened.emit(True)
        while not self._stop:
            self.msleep(5)

    def stop(self) -> None:
        self._stop = True


def _wait(qapp, predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_start_owns_one_thread_and_stop_releases_it(qapp):
    threads: list[FakeThread] = []

    def factory() -> FakeThread:
        thread = FakeThread("USB mic")
        threads.append(thread)
        return thread

    session = MicSession(factory)
    try:
        assert session.start() is True
        thread = session.thread
        assert thread is threads[0]
        assert session.device_name == "USB mic"
        assert _wait(qapp, lambda: thread.isRunning())
        assert session.running
        assert session.start() is False  # one capture at a time
        assert len(threads) == 1

        session.stop()
        assert not session.running
        assert session.thread is None
        assert not thread.isRunning()
    finally:
        session.stop()


def test_capture_opened_is_re_published(qapp):
    opened: list[bool] = []
    session = MicSession(lambda: FakeThread())
    session.capture_opened.connect(opened.append)
    try:
        session.start()
        assert _wait(qapp, lambda: opened == [True])
    finally:
        session.stop()


def test_a_failure_carries_the_key_read_before_the_thread_is_dropped(qapp):
    failures: list[tuple[str, str]] = []
    thread = FakeThread(failure_key="busy")

    session = MicSession(lambda: thread)
    session.failed.connect(lambda message, key: failures.append((message, key)))
    try:
        session.start()
        assert _wait(qapp, lambda: thread.isRunning())
        thread.failed.emit("device unavailable", b"")
        assert failures == [("device unavailable", "busy")]
        assert session.failure_key == "busy"
        assert session.thread is None
        assert not thread.isRunning()
    finally:
        session.stop()


def test_stop_without_a_capture_is_a_no_op(qapp):
    session = MicSession(lambda: pytest.fail("no factory call without start"))
    session.stop()
    assert session.thread is None
    assert not session.running

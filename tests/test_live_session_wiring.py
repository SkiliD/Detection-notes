"""A take's thread reaches the page through connections a test can pin.

`LiveTakeSession.wire` is the ONE place the capture's signals are bound.
A test hands it a thread carrying the REAL signals — constructed, never
started, so no audio device opens — emits them, and reads the page's own
effect: deleting a `connect` there reddens the suite instead of leaving a
live take silently blank (a block comes, the clock and the meter never
move; a note comes, the accuracy line never fills).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from v2m.core.i18n import tr

# Qt windows built and torn down: marked slow like the other GUI modules
# (deselect with `-m "not slow"`), it stays IN the suite by default.
pytestmark = pytest.mark.slow


def test_blocks_and_notes_reach_the_live_page(qapp, tmp_path, monkeypatch):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        # the REAL thread class: its signals are the ones the app runs on,
        # and constructing it opens nothing (only run() touches the mic)
        thread = mw.LiveThread(device_name="Wiring pin")
        win.live_session.thread = thread  # what attach() stores, without starting
        win.live_session.wire(thread)

        page = win.page_live
        # witnesses: nothing has been rendered yet, so each effect below is
        # the connection's own doing
        assert win.live.t == 0.0
        before = page.label_accuracy.text()

        thread.blockStats.emit(1.25, 0.02)  # the capture's clock block
        assert win.live.t == 1.25, "blockStats no longer reaches page.on_block"

        thread.noteFrame.emit((69.0, 440.0))  # the recognition's note
        after = page.label_accuracy.text()
        assert after != before, "noteFrame no longer reaches page.on_note"
        assert after.startswith(tr("ui accuracy title"))
    finally:
        win.close()


def test_the_window_no_longer_owns_the_thread_property(qapp, tmp_path, monkeypatch):
    """The take's thread has ONE route: the session's.

    A window property forwarding to `live_session.thread` is a second route
    to one fact — the drift the declared host surface exists to refuse — and
    nothing else in the suite rejects one: the wiring test above reads the
    session, so a reintroduced forwarder would stay invisible until someone
    read it again. Neither the instance nor the class may carry
    `live_thread`, with a thread attached or without.
    """
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        assert not hasattr(win, "live_thread")
        thread = mw.LiveThread(device_name="No forwarder")
        win.live_session.thread = thread  # the value a forwarder would return
        assert win.live_session.thread is thread
        assert not hasattr(win, "live_thread")
        assert "live_thread" not in vars(type(win))
    finally:
        win.close()

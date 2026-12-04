"""A live take's render state has ONE owner: LiveRenderState.

The state is swapped WHOLESALE in `on_start_live`: a stale value is
structurally impossible, no buffer able to survive exists anymore.
Tests simulating a mid-take state build THIS object (a single entry
point), no need to drive the whole window; the window publishes it as
`win.live`.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

# Qt windows built and torn down: the module costs a few seconds —
# marked slow (deselect with `-m "not slow"`), it stays IN the suite by
# default.
pytestmark = pytest.mark.slow


def test_a_new_take_swaps_the_whole_render_state(qapp, monkeypatch):
    """A new take restarts from a FRESH state: signal, closed notes, pitch
    cloud, grid — nothing of the previous take survives, by construction
    (a new object), not by discipline (a reset per field)."""
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        old = win.live
        # the PREVIOUS take left everything dirty
        old.signal = np.ones(1000, dtype=np.float32)
        old.closed_notes = [object()]
        old.pitch_t = [1.0]
        old.pitch_m = [69.0]
        old.t = 42.0
        old.record_audio = True

        win.on_start_live()

        assert win.live is not old, "the new take must own ITS state"
        assert win.live.signal is None
        assert win.live.closed_notes == []
        assert win.live.pitch_t == [] and win.live.pitch_m == []
        assert win.live.t == 0.0
    finally:
        win.on_stop_live()
        win.close()


def test_the_audio_box_choice_is_read_at_take_start(qapp, monkeypatch):
    """The audio box belongs to the TAKE (read at start): toggling mid-take
    does not change what this take will write — pinned on the owned state,
    not a free attribute."""
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        win.page_live.chk_record_audio.setChecked(True)
        win.on_start_live()
        assert win.live.record_audio is True
        # a mid-take toggle must not change what THIS take writes
        win.page_live.chk_record_audio.setChecked(False)
        assert win.live.record_audio is True
    finally:
        win.on_stop_live()
        win.close()


def test_the_window_publishes_the_state_and_keeps_no_alias(qapp):
    """The suite crosses ONE name: `win.live`. The nine `_live_*` properties
    are GONE, so a field cannot be read through two spellings that drift."""
    from v2m.core.grid import BeatGrid
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        assert isinstance(win.live, mw.LiveRenderState)
        win.live.signal = np.zeros(4, dtype=np.float32)
        assert win.live.signal.shape == (4,)
        win.live.grid = BeatGrid(90.0)
        assert win.live.grid.bpm == 90.0
        for alias in (
            "_live_signal",
            "_live_record_audio",
            "_closed_live_notes",
            "_last_take_live_notes",
            "_live_pitch_t",
            "_live_pitch_m",
            "_live_curve",
            "_live_t",
            "_live_grid",
            "_accuracy_plot_target",
        ):
            assert alias not in vars(mw.MainWindow), f"{alias} is back"
    finally:
        win.close()

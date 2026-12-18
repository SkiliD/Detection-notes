"""The live take's render facts, tested without a window or a QApplication.

The state is ONE object swapped wholesale per take: a new take cannot
inherit a buffer, by construction. `LiveRenderState` is Qt-free — the pitch
cloud's plot item belongs to `LivePage` — so these tests build it directly
and never drive a window.
"""

from __future__ import annotations

import numpy as np

from v2m.core.grid import BeatGrid
from v2m.gui.live_take_facts import LiveRenderState


def test_a_fresh_state_has_no_take_in_it():
    state = LiveRenderState()
    assert state.signal is None
    assert state.closed_notes == [] and state.last_take_notes == []
    assert state.pitch_t == [] and state.pitch_m == []
    assert state.t == 0.0
    assert state.record_audio is False
    assert state.grid.bpm == 120.0
    assert state.accuracy_target == "live"
    assert state.silence_watch.since is None and state.low_watch.since is None
    assert state.low_watch.heard_once is False


def test_a_new_state_carries_no_plot_item():
    """The plot item is the page's: a state that carried it could not be
    built in a test process that never imported Qt."""
    assert not hasattr(LiveRenderState(), "curve")


def test_push_pitch_converts_hz_to_midi():
    state = LiveRenderState()
    assert state.push_pitch(0.5, 440.0, 10.0) is True
    assert state.pitch_t == [0.5]
    assert state.pitch_m == [69.0]


def test_push_pitch_drops_frames_outside_the_window():
    state = LiveRenderState()
    for t in (0.0, 5.0, 11.0):
        state.push_pitch(t, 440.0, 10.0)
    assert state.pitch_t == [5.0, 11.0]
    assert len(state.pitch_m) == 2


def test_push_pitch_ignores_an_unusable_frame():
    state = LiveRenderState()
    for hz in (float("nan"), 0.0, -1.0, float("inf")):
        assert state.push_pitch(1.0, hz, 10.0) is False
    assert state.pitch_t == [] and state.pitch_m == []


def test_the_state_is_swapped_whole():
    first = LiveRenderState()
    first.signal = np.ones(4, dtype=np.float32)
    first.pitch_t.append(1.0)
    first.pitch_m.append(69.0)
    first.closed_notes.append(object())
    second = LiveRenderState()
    assert second.signal is None
    assert second.pitch_t == [] and second.pitch_m == []
    assert second.closed_notes == []
    assert second.pitch_t is not first.pitch_t


def test_a_finished_reading_enters_through_one_verb():
    """The four reading facts are installed together, and the audio is copied.

    A reader must never see the new signal beside the previous take's
    baseline: one call moves all four fields.
    """
    from v2m.gui.live_outcome import LiveOutcome

    state = LiveRenderState()
    stale = np.ones(8, dtype=np.float32)
    state.signal = stale
    state.automatic_signal = stale
    state.automatic_result = object()

    signal = np.zeros(4, dtype=np.float32)
    outcome = LiveOutcome(
        result=object(), detached=object(), signal=signal, duration_s=1.0
    )

    state.publish_reading(outcome)

    assert state.signal is signal
    assert state.automatic_signal is not signal
    assert np.array_equal(state.automatic_signal, signal)
    assert state.automatic_result is outcome.detached
    assert state.accuracy_target == "results"


def test_a_reading_without_audio_still_installs_its_facts():
    """A silent take publishes the same four facts, with no audio to copy."""
    from v2m.gui.live_outcome import LiveOutcome

    state = LiveRenderState()
    outcome = LiveOutcome(
        result=object(), detached=object(), signal=None, duration_s=None
    )

    state.publish_reading(outcome)

    assert state.signal is None
    assert state.automatic_signal is None
    assert state.automatic_result is outcome.detached
    assert state.accuracy_target == "results"


def test_the_state_builds_without_a_window():
    """A mid-take state is ONE line: no `MainWindow`, no `qapp`."""
    state = LiveRenderState()
    state.grid = BeatGrid(90.0)
    state.signal = np.ones(8, dtype=np.float32)
    state.record_audio = True
    assert state.grid.bpm == 90.0
    assert state.signal is not None
    assert state.signal.shape == (8,)
    assert state.record_audio is True

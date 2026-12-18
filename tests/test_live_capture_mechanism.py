"""The capture cycle's window-free half, driven without a window.

`CaptureMechanism` is what a capture DOES: swap the render state, bind one
thread to the page and to itself, hand the closed notes over at the stop,
publish a failure. `MainWindow` is only what those facts MEAN, and
`tests/test_live_host_surface.py` proves by reading the AST that the
mechanism never reaches for one. This module makes that proof a RUN: begin,
wire, stop and fail are exercised with a fake page, a fake workflow and a
fake take controller, so the half that needs no window is shown to work
alone — and the four commands cost tenths of a second instead of building
and tearing down the whole application.

The real `LiveThread` carries the signals in the wiring test (constructed,
never started: only `run()` opens a microphone), because a hand-rolled
signal set would prove nothing about the connections the application makes.
The thread double is used by `stop` and `fail` only, whose contracts are
the `QThread` API and the take's failure key rather than a signal — and it
keeps `stop` from waiting out a capture that will never end.

The last three tests WATCH the page instead of trusting it: the double
records every name the mechanism asks it for and refuses a `LiveHost`
member by name. The AST reader proves the source never spells
`self._window`; these prove the run never asks the object it holds for one,
and that the commands reach for nothing on the page beyond the eight calls
`tests/test_live_host_surface.py` counts as the mechanism's surface.
"""

from __future__ import annotations

import os
import types
from typing import TYPE_CHECKING, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from v2m.core.grid import BeatGrid
from v2m.core.i18n import tr
from v2m.gui.live_capture import CaptureMechanism, LiveThread, StopFacts
from v2m.gui.live_host import LiveHost

if TYPE_CHECKING:
    from v2m.core.live_session import LiveTake
    from v2m.gui.live_page import LivePage
    from v2m.gui.live_session_controller import LiveSessionController

# The page contract a capture may use, by name: `begin`, `attach`, `wire`,
# `stop` and `fail` touch nothing else on the page.
_PAGE_CALLS = frozenset(
    {
        "start_timer",
        "on_block",
        "on_pitch",
        "on_note",
        "on_live_note_closed",
        "announce",
        "set_driver_effects",
        "on_failed",
    }
)


class _Page:
    """The EIGHT page calls the mechanism makes, recorded.

    Keeping the double to exactly those methods is the point: a ninth call
    fails here instead of slipping through an attribute the fake happens to
    carry. `start_timer` belongs to the surface although these tests never
    reach it — `attach` is the caller that does, and it would start a real
    capture thread.
    """

    def __init__(self) -> None:
        self.blocks: list[tuple[float, float]] = []
        self.pitches: list[tuple[float, float]] = []
        self.notes: list[object] = []
        self.closed: list[object] = []
        self.announced: list[str] = []
        self.driver_effects: list[bool] = []
        self.failures: list[str] = []
        self.timers = 0

    def start_timer(self) -> None:
        self.timers += 1

    def on_block(self, t: float, rms: float) -> None:
        self.blocks.append((t, rms))

    def on_pitch(self, t: float, hz: float) -> None:
        self.pitches.append((t, hz))

    def on_note(self, note: object) -> None:
        self.notes.append(note)

    def on_live_note_closed(self, note: object) -> None:
        self.closed.append(note)

    def announce(self, text: str) -> None:
        self.announced.append(text)

    def set_driver_effects(self, active: bool) -> None:
        self.driver_effects.append(active)

    def on_failed(self, message: str) -> None:
        self.failures.append(message)


class _Workflow:
    """The two facts `fail` reads from the workflow: currency and a pending
    replacement."""

    def __init__(self) -> None:
        self.current = False
        self.replacement_pending = False

    def is_current(self, _token: int, _phase) -> bool:
        return self.current


class _Take:
    """The take controller calls `fail` makes, recorded IN ORDER.

    The order is the contract: the event's audio is stored before the trace
    is written, because the diagnostic reads the folder and duration from it.
    """

    def __init__(self) -> None:
        self.signal: bytes | None = None
        self.calls: list[str] = []

    def set_signal(self, signal_bytes: bytes) -> None:
        self.signal = signal_bytes
        self.calls.append("set_signal")

    def fail_take(self) -> None:
        self.calls.append("fail_take")


class _TakeState:
    def __init__(
        self, dropped_blocks: int, failed_blocks: int = 0, last_block_error: str = ""
    ) -> None:
        self.dropped_blocks = dropped_blocks
        self.failed_blocks = failed_blocks
        self.last_block_error = last_block_error


class _Segmenter:
    def __init__(self, notes: list[object]) -> None:
        self.notes = notes


class _Thread:
    """A capture thread whose stop finishes at once.

    Only the API `CaptureMechanism.stop` uses exists here; the real thread's
    `stop` would wait six seconds on a capture that never runs.
    """

    def __init__(
        self,
        notes: list[object],
        dropped_blocks: int = 0,
        running: bool = True,
        failure_key: str = "",
        failed_blocks: int = 0,
        last_block_error: str = "",
    ) -> None:
        self.segmenter = _Segmenter(notes)
        self.take = _TakeState(dropped_blocks, failed_blocks, last_block_error)
        self.failure_key = failure_key
        self._running = running
        self.stopped = False
        self.waited: list[int] = []

    def isRunning(self) -> bool:
        return self._running

    def stop(self) -> None:
        self.stopped = True
        self._running = False

    def wait(self, milliseconds: int) -> bool:
        self.waited.append(milliseconds)
        return True


class _InertThread(LiveThread):
    """The REAL signal set that never runs: `attach` without a microphone."""

    def start(self) -> None:
        self.launched = True


class _WatchedPage:
    """The page contract, WATCHED: every name asked is recorded.

    `__getattr__` runs for every name this proxy does not define, so a page
    call lands in `asked`; a declared `LiveHost` member is refused BY NAME,
    which is what makes a reach fail here instead of being absorbed by a
    generous double. The target stays readable as `_page` for assertions.
    """

    def __init__(self) -> None:
        self._page = _Page()
        self.asked: set[str] = set()

    def __getattr__(self, name: str) -> object:
        self.asked.add(name)
        assert name not in LiveHost.__annotations__, (
            f"the mechanism asked its page for the window member {name!r}"
        )
        return getattr(self._page, name)


def _mechanism(page: object, workflow=None, take=None) -> CaptureMechanism:
    """Build the mechanism on doubles, cast once at its typed seam.

    The doubles are STRUCTURAL stand-ins — they implement the calls the
    mechanism makes, not the classes it names — so the constructor's types
    are asserted at this one place and nowhere in the tests below.
    """
    return CaptureMechanism(
        cast("LivePage", page),
        workflow if workflow is not None else _Workflow(),
        cast("LiveSessionController", take if take is not None else _Take()),
    )


def test_begin_and_wire_carry_a_capture_with_no_window(qapp):
    """The fresh state, then every signal the application connects, alone."""
    page = _Page()
    mech = _mechanism(page)
    previous = mech.state

    state = mech.begin(record_audio=True)

    assert state is not previous, "begin must swap the whole render state"
    assert state.record_audio is True
    assert mech.state is state
    assert previous.record_audio is False, "the old state must keep nothing of the new take"

    thread = LiveThread(device_name="Mechanism pin")
    # what attach() stores, without starting a capture
    mech.thread = cast("LiveThread", thread)
    analyses: list[tuple] = []
    grids: list[object] = []
    mech.analysisArrived.connect(lambda *args: analyses.append(args))
    mech.gridChanged.connect(grids.append)
    mech.wire(thread, replacement_token=7)

    thread.blockStats.emit(1.25, 0.02)
    thread.pitchFrame.emit(0.5, 440.0)
    thread.noteFrame.emit((69.0, 440.0))
    grid = BeatGrid(90.0)
    thread.gridChanged.emit(grid)
    thread.liveNoteClosed.emit("closed")
    thread.captureOpened.emit(True)
    thread.analysisFinished.emit("result", b"\x01")

    assert page.blocks == [(1.25, 0.02)]
    assert page.pitches == [(0.5, 440.0)]
    assert page.notes == [(69.0, 440.0)]
    assert page.closed == ["closed"]
    assert state.grid is grid and grids == [grid]
    assert page.driver_effects == [False], "a raw open leaves the driver's effects off"
    assert analyses == [("result", b"\x01", 7, 1)], (
        "the analysis must carry its own take's token and generation"
    )


def test_a_stale_queued_analysis_and_failure_are_dropped_after_invalidation(qapp):
    """A file takeover leaves no live reading queued to repaint its page."""
    page = _Page()
    take = _Take()
    mech = _mechanism(page, take=take)
    thread = LiveThread(device_name="Generation pin")
    mech.begin(record_audio=False)
    mech.wire(thread)
    analyses: list[tuple] = []
    mech.analysisArrived.connect(lambda *args: analyses.append(args))

    mech.invalidate_analysis()
    thread.analysisFinished.emit("late reading", b"\x00\x00\x80\x3f")
    thread.failed.emit("late failure", b"")

    assert analyses == []
    assert page.failures == []
    assert take.calls == []


def test_a_direct_failure_with_a_stale_generation_is_not_painted(qapp):
    """The delivery guard lives in `fail`, not only in the signal lambda."""
    page = _Page()
    take = _Take()
    mech = _mechanism(page, take=take)
    mech.begin(record_audio=False)
    old_generation = mech._analysis_generation
    mech.invalidate_analysis()

    mech.fail("late failure", b"\x00\x00\x80\x3f", generation=old_generation)

    assert page.failures == []
    assert take.calls == []


def test_stop_hands_the_closed_notes_over_and_reports_the_loss(qapp):
    """A mic that ended on its own still owns its notes: `isRunning` is not
    the condition for the hand-over."""
    page = _Page()
    mech = _mechanism(page)
    state = mech.begin(record_audio=False)
    thread = _Thread(notes=["a", "b"], dropped_blocks=3)
    mech.thread = cast("LiveThread", thread)

    facts = mech.stop()

    assert facts == StopFacts(had_take=True, dropped_blocks=3)
    assert state.closed_notes == ["a", "b"]
    assert page.announced == [tr("ui stopping memory")]
    assert thread.stopped is True and thread.waited == [6000]
    assert mech.thread is None

    assert mech.stop() == StopFacts(had_take=False, dropped_blocks=0)
    assert page.announced == [tr("ui stopping memory")], "a second stop has nothing to end"


def test_stop_announces_saved_audio_when_the_take_writes_its_wav(qapp):
    """The stop sentence follows the take's real audio promise."""
    page = _Page()
    mech = _mechanism(page)
    mech.begin(record_audio=True)
    thread = _Thread(notes=[])
    mech.thread = cast("LiveThread", thread)

    mech.stop()

    assert page.announced == [tr("ui stopping saved")]


def test_a_refused_block_reaches_the_stop_facts(qapp):
    """Un bloc refusé par le DSP voyage avec l'arrêt de la prise.

    Le drain le publie sur la console ; `StopFacts` le porte pour que
    l'appelant puisse l'annoncer (sinon le refuse ne quitte jamais le
    thread de capture).
    """
    page = _Page()
    mech = _mechanism(page)
    mech.begin(record_audio=False)
    thread = _Thread(
        notes=[], failed_blocks=2, last_block_error="pending window desynced"
    )
    mech.thread = cast("LiveThread", thread)

    facts = mech.stop()

    assert facts.failed_blocks == 2
    assert facts.last_block_error == "pending window desynced"


def test_the_page_double_refuses_every_window_member_by_name(qapp):
    """The runtime proof is only worth something if the double cannot be one."""
    page = _WatchedPage()

    for name in LiveHost.__annotations__:
        with pytest.raises(AssertionError, match="window member"):
            getattr(page, name)


def test_the_whole_cycle_asks_its_page_only_its_named_calls(qapp):
    """begin, attach, wire and stop reach for nothing but the page contract."""
    page = _WatchedPage()
    mech = _mechanism(page)
    thread = _InertThread(device_name="Zero-window pin")
    # the thread's take: what `stop` reads for its notes and its loss count
    thread.take = cast(
        "LiveTake",
        types.SimpleNamespace(
            segmenter=_Segmenter(["n"]),
            dropped_blocks=2,
            failed_blocks=0,
            last_block_error="",
        ),
    )

    state = mech.begin(record_audio=False)
    mech.attach(thread, replacement_token=None)
    thread.blockStats.emit(1.25, 0.02)
    thread.noteFrame.emit((69.0, 440.0))
    thread.captureOpened.emit(True)
    facts = mech.stop()

    assert thread.launched is True, "attach must let the capture start"
    assert page.asked <= _PAGE_CALLS, (
        "the mechanism reached for page members outside its contract: "
        f"{sorted(page.asked - _PAGE_CALLS)}"
    )
    assert {"start_timer", "on_block", "on_note", "set_driver_effects"} <= page.asked
    assert page._page.blocks == [(1.25, 0.02)]
    assert facts == StopFacts(had_take=True, dropped_blocks=2)
    assert state.closed_notes == ["n"]


def test_a_failure_asks_its_page_for_nothing_but_the_sentence(qapp):
    """The failure path publishes a sentence, never a window fact."""
    page = _WatchedPage()
    take = _Take()
    mech = _mechanism(page, take=take)
    mech.thread = _InertThread(device_name="Zero-window pin")

    mech.fail("device unavailable", b"\x00\x00\x80\x3f")

    assert page.asked == {"on_failed"}, (
        f"a failure reached for {sorted(page.asked - {'on_failed'})} on the page"
    )
    assert page._page.failures == ["device unavailable"]
    assert take.calls == ["set_signal", "fail_take"]


def test_fail_cancels_a_replacement_or_names_the_dead_take(qapp):
    """One method, four outcomes: the workflow owns the first three."""
    page = _Page()
    workflow = _Workflow()
    take = _Take()
    mech = _mechanism(page, workflow, take)
    cancelled: list[str] = []
    mech.replacementFailed.connect(cancelled.append)

    # an event from a take the workflow has moved past belongs to nobody
    mech.fail("stale", replacement_token=9)
    assert cancelled == [] and page.failures == [] and take.calls == []

    # a current replacement cancels through the owner of the workflow
    workflow.current = True
    mech.fail("replacement died", replacement_token=9)
    assert cancelled == ["replacement died"]
    assert page.failures == []

    # ... and a pending one owns the failure even without a token
    workflow.current = False
    workflow.replacement_pending = True
    mech.fail("pending died")
    assert cancelled == ["replacement died", "pending died"]

    workflow.replacement_pending = False
    mech.fail("device unavailable", b"\x00\x00\x80\x3f")

    assert page.failures == ["device unavailable"]
    assert take.signal == b"\x00\x00\x80\x3f"
    assert take.calls == ["set_signal", "fail_take"], (
        "the event's audio must be stored before the trace reads it"
    )

    # a capture that never opened keeps the page's own name for its cause
    mech.thread = cast("LiveThread", _Thread([], failure_key="ui mic missing"))
    mech.fail("Error opening InputStream: Device unavailable [-9985]")
    assert page.failures == ["device unavailable", tr("ui mic missing")]

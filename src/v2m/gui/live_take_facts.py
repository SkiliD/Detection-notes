"""The live take's render facts: one object per take, and no Qt.

A take's signal, closed notes, audio choice, pitch cloud and published grid
travel together and are replaced WHOLE when the next take starts, so a stale
buffer cannot survive behind a forgotten reset. The two level watches (the
during-take silence advisory and the pre-take low-mic warning) live here too:
they are per-take state, and their thresholds are testable without a page,
a window or a locale. Nothing here decides what a take MEANS: the grid policy
lives in `core.live_session.LiveTake`, the take's identity and export in
`gui.live_session_controller`.

The pitch cloud's plot item is NOT here: it belongs to the page that draws
it. That keeps this module importable, and testable, in a process that never
loads PyQt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.grid import BeatGrid
from ..core.music import hz_to_midi

if TYPE_CHECKING:
    from ..core.pipeline import AnalysisResult
    from .live_outcome import LiveOutcome


@dataclass(frozen=True)
class WatchNotice:
    """A level watch's escalation: which line, and for how many seconds.

    The page owns the wording (`tr`) and the widget; the watch owns the fact,
    so each threshold is assertable without a window or a locale.
    """

    kind: str
    seconds: int


class _Watch:
    """The clock both watches share: armed by the first silent block, named
    past the subclass's threshold."""

    THRESHOLD_S = 0.0
    KIND = ""

    def __init__(self) -> None:
        self.since: float | None = None

    def _silent_notice(self, t: float) -> WatchNotice | None:
        if self.since is None:
            self.since = t
            return None
        silent_for = t - self.since
        if silent_for < self.THRESHOLD_S:
            return None
        return WatchNotice(self.KIND, int(silent_for))


class SilenceWatch(_Watch):
    """The during-take silence advisory: 2 s of nothing above the gate.

    The threshold sits well under the longest measured rest (about 0.36 s on
    chant.wav, up to the 2 s case in the truth corpus): past 2 s the mic is
    mute, slipped or facing away, and the singer is told BEFORE wasting the
    take. A voiced block resets the clock silently; the take itself is never
    touched — an advisory, not a fault.
    """

    THRESHOLD_S = 2.0
    KIND = "silence"

    def observe(self, t: float, rms: float, gate: float) -> WatchNotice | None:
        """One block: open or close the clock, name it past the threshold."""
        if rms > gate:
            self.since = None
            return None
        return self._silent_notice(t)


class LowLevelWatch(_Watch):
    """The pre-take low-mic watch: 3 s of nothing BEFORE the first clear block.

    A weak mic is named before singing: a level 3-7x under the usual one
    degraded the PITCH labels, not the note count, so the singer must know
    before wasting a take. More patient than the during-take watch (3 s vs
    2 s) because settling before singing is normal while silence DURING a
    take is not. The first block above the gate LATCHES `heard_once`: the
    take has started, and `on_block` hands the rest to `SilenceWatch`.
    """

    THRESHOLD_S = 3.0
    KIND = "low"

    def __init__(self) -> None:
        super().__init__()
        self.heard_once = False

    def observe(self, t: float, rms: float, gate: float) -> WatchNotice | None:
        """One block: latch a heard take, or name the silence past 3 s."""
        if rms > gate:
            self.heard_once = True
            self.since = None
            return None
        return self._silent_notice(t)


@dataclass(frozen=True)
class LiveFrame:
    """What one 50 ms tick carries: the clock, the notes, the pitch range.

    The page PAINTS this; the facts themselves are here so a wrong cursor or a
    truncated pitch range is a data bug, assertable without a widget. `midis`
    is the piano's declared range: the last 64 notes the roll can show, plus
    the preview the singer is sounding right now.
    """

    t: float
    notes: tuple
    preview: object | None
    midis: tuple[int, ...]
    count: int


def live_frame(segmenter, state, elapsed: float) -> LiveFrame:
    """Read one tick from the take's segmenter and render state.

    The capture clock (`state.t`, written by each block) is authoritative once
    a block arrived; before the first one the thread's own elapsed time is the
    only clock. The preview is read at the SAME `t` the page paints, so the
    cursor and the note under it can never disagree.
    """
    t = state.t or elapsed
    notes = tuple(segmenter.notes)
    preview = segmenter.active_note(t)
    midis = tuple(note.midi for note in notes[-64:])
    if preview is not None:
        midis = (*midis, preview.midi)
    return LiveFrame(t=t, notes=notes, preview=preview, midis=midis, count=len(notes))


class LiveRenderState:
    """EVERYTHING the GUI renders from one live take, owned as a whole.

    `on_start_live` replaces the whole object, so no buffer or fact from the
    prior take can survive — including the take's first completed reading,
    kept unchanged for export. The tests fake a mid-take state by building
    THIS object instead of driving the whole window; `win.live` IS this
    object, so a field rename is one edit, not nine aliases. A finished
    reading enters through `publish_reading`, one step for its four facts.
    """

    def __init__(self) -> None:
        self.signal: np.ndarray | None = None  # the take's audio (float32)
        self.record_audio = False  # the box, read at take START
        self.closed_notes: list = []  # handed over by on_stop_live
        # the FIRST completed reading of this take and its audio, kept
        # unchanged for export: a later edit or splice must not rewrite what
        # the singer first sang
        self.automatic_result: AnalysisResult | None = None
        self.automatic_signal: np.ndarray | None = None
        self.last_take_notes: list = []  # for the report's live_vs_final
        self.pitch_t: list[float] = []  # the live pitch cloud (x)
        self.pitch_m: list[float] = []  # ...and its pitches (y)
        self.t = 0.0  # capture time of the last block
        self.grid = BeatGrid(120.0)  # until the take publishes its own
        self.accuracy_target = "live"  # where a plot click seeks
        # one watch per phase, both per take: the pre-take low-mic watch
        # LATCHES `heard_once` on the first clear block, then `on_block`
        # hands over to the silence watch. One swap per take re-arms both.
        self.low_watch = LowLevelWatch()  # before the take: ui live low mic
        self.silence_watch = SilenceWatch()  # during the take: ui live silence

    def publish_reading(self, outcome: LiveOutcome) -> None:
        """Install a finished reading's four facts as ONE step.

        The facts belong together: a reader that saw the new signal beside
        the previous take's baseline would export the wrong audio. The audio
        is copied, so a later buffer reuse cannot move what the singer first
        sang; `outcome.detached` already is a copy of the reading.
        """
        self.signal = outcome.signal
        self.automatic_signal = (
            outcome.signal.copy() if outcome.signal is not None else None
        )
        self.automatic_result = outcome.detached
        self.accuracy_target = "results"

    def push_pitch(self, t: float, hz: float, span_s: float) -> bool:
        """Append one pitch frame in MIDI, then trim the scrolling window.

        The cloud is drawn in MIDI (the roll's axis), and only the frames the
        roll can show stay: a frame older than `span_s` would scroll back in
        from the left edge as if it were new. An unusable frame (NaN, zero,
        negative, infinite) is not a reading and must not move either buffer.
        """
        value = float(hz)
        if not np.isfinite(value) or value <= 0.0:
            return False
        self.pitch_t.append(float(t))
        self.pitch_m.append(float(hz_to_midi(value)))
        while self.pitch_t and float(t) - self.pitch_t[0] > span_s:
            self.pitch_t.pop(0)
            self.pitch_m.pop(0)
        return True

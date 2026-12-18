"""The live take's commands: WHAT the window asks a capture to do, and WHEN.

`LiveTakeSession` is what `MainWindow` drives — `start`, `stop_take`,
`leave`, `apply_analysis`, `seek`, `apply_grid` — and each one decides WHEN the
application wants a capture, then applies the mechanism's facts on the
window's pages. The mechanism itself (the thread, the render state, the
signal wiring, the stop's hand-over, the failure's own sentence) lives in
`gui/live_capture.py` and never sees the window.

Nothing here decides what a take MEANS: the grid policy lives in
`core.live_session.LiveTake`, the take's identity and export in
`gui.live_session_controller`. This module publishes an analysis that was
already decided; it re-derives no verdict.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.compare import match as compare_match
from ..core.i18n import (
    agreed_count,
    dropped_block_count,
    note_count,
    refused_block_count,
    tr,
)
from .analysis_workflow import WorkflowPhase
from .live_capture import CaptureMechanism
from .live_host import LiveHost
from .live_outcome import finished_outcome, start_gate
from .live_page import clock
from .live_session_controller import LiveSessionController

if TYPE_CHECKING:
    from .live_page import LivePage


class LiveTakeSession(CaptureMechanism):
    """The window's live commands, on top of the capture mechanism.

    The mechanism owns what a capture does (`gui/live_capture.py`); this
    class owns when the application wants one: `start` reads the workflow
    phase and the calibration card, `stop_take` undoes the view,
    `apply_analysis` publishes a decided reading. Its own page, workflow and
    take controller come from the constructor — the window reaches nothing
    twice — and `LiveHost` (`gui/live_host.py`) declares the surface the
    class may still reach: pyright reads that declaration while writing,
    `tests/test_live_host_surface.py` reads the same one to refuse an
    undeclared read.
    """

    def __init__(
        self,
        page: "LivePage",
        workflow,
        take_ctl: LiveSessionController,
        window: LiveHost,
    ) -> None:
        super().__init__(page, workflow, take_ctl)
        # annotated, not merely assigned: an untyped `_window` is `Any`, and
        # the protocol would then check nothing at all
        self._window: LiveHost = window

    # -- the window's commands: applied here, never decided by a page -------

    def start(self) -> None:
        """Open a take: the gate, the fresh state, the thread, the page.

        The gate and the audio promise are `live_outcome.start_gate`'s; this
        method applies them (state swap, timers, pages, the endpoint).
        """
        w = self._window
        if self._workflow.phase is WorkflowPhase.REPLACEMENT_DECISION:
            w._abandon_pending_replacement()
        replacement = self._workflow.replacement
        gate = start_gate(
            self._workflow.phase,
            replacement_record_audio=replacement.record_audio if replacement else None,
            checkbox_record_audio=self._page.record_audio_checked(),
            full_reanalysis_running=w._full_reanalysis_thread is not None,
            live_running=self.thread is not None and self.thread.isRunning(),
        )
        if not gate.proceed:
            return
        w.error_banner.clear()
        # a fresh capture ends any review of the previous take's frozen roll
        w._apply_audition_transition(w.auditions.cancel())
        self._page.exit_review()
        # the take opens its OWN microphone: the calibration card's is
        # released first (two streams on one device is a failure). The card
        # owns that lifecycle; this command asks it to close.
        w.close_calibration()
        w.stack.setCurrentWidget(self._page)
        replacing = gate.replacing
        self._page.set_replacement_mode(replacing)
        self._page.reset_accuracy()
        previous = self.state
        self.begin(gate.record_audio)
        if replacing:
            # a replacement repairs the SAME take: its first completed
            # reading, and its audio, survive the fresh capture state
            self.state.automatic_result = previous.automatic_result
            self.state.automatic_signal = previous.automatic_signal
        # the NEW capture is the DSP priority: a replay running is BROKEN
        # here, not joined — its stem is not re-queued (the cross-check is a
        # nicety, live captures are not)
        worker = w._replay_worker
        if worker is not None and worker.isRunning():
            worker.stop()
        if not replacing:
            w.edits.clear()
            w._sync_edit_history()
            w.page_results.clear_reading_diff()
            self._take.begin_take()
        else:
            self._take.begin_replacement()
        self._page.refresh_accuracy()
        self._page.refresh_expected(0.0)
        self._page.announce(
                            tr("ui live progress").format(
                    t=clock(0.0),
                    count=note_count(0),
                    meter=self.state.grid.meter.label,
                )
        )
        self._page.set_input_state("ui mic waiting")
        w.page_home.set_input_device_status(
            w._active_input_label or tr("ui input device default name"),
            w.input_device_fell_back,
        )
        self._page.begin_take_render(notation=True)
        thread = w.new_input_thread()
        self._page.set_input_device_status(thread.device_name, w.input_device_fell_back)
        self._page.set_driver_effects(False)  # the previous take's fact
        replacement_token = (
            replacement.token if replacing and replacement is not None else None
        )
        self.attach(thread, replacement_token)
        # clicking a plot point seeks the live roll to that note
        self._page.bind_accuracy_seek(self.seek)

    def stop_take(self) -> None:
        """End the take on the page, then hand its facts over (StopFacts)."""
        w = self._window
        self._page.exit_review()
        self._page.stop_timer()
        self._page.clear_preview()
        # the take is over: its closed notes sit frozen on the roll
        self._page.end_take_render()
        if w.metronome is not None:
            w.metronome.stop()
            self._page.show_beat(tr("ui beat count").format(beat="—"))
        facts = self.stop()
        if not facts.had_take:
            w.stack.setCurrentWidget(w.page_home)
            return
        notices: list[str] = []
        if facts.dropped_blocks:
            # the honesty counter, read where the eye is
            notices.append(
                tr("ui dropped blocks").format(
                    count=dropped_block_count(facts.dropped_blocks or 0)
                )
            )
        if facts.failed_blocks:
            # a block the live DSP REFUSED: the WAV keeps it (the final
            # analysis reads the take whole) while the LIVE reading has a
            # hole there — the take's own count and message name it
            notices.append(
                tr("ui block errors").format(
                    count=refused_block_count(facts.failed_blocks or 0),
                    err=facts.last_block_error,
                )
            )
        if notices:
            self._page.announce(" ".join(notices))
        # a take whose replay was DEFERRED starts HERE, where no capture
        # competes for the drain thread
        if not self._workflow.replacement_pending:
            try:
                w._pump_replay_queue()
            except Exception:
                pass  # nicety: a failed pump is reported by the replay queue itself

    def leave(self) -> None:
        """Leave the live page for home: stop the capture, publish no reading.

        Going home is not finishing the take. A running capture must release
        the microphone, and its late final analysis must not reopen the
        results page behind the home page's back — the generation bump makes
        that delivery a no-op.
        """
        w = self._window
        self._page.exit_review()
        self._page.stop_timer()
        self._page.clear_preview()
        self._page.end_take_render()
        if self.thread is not None:
            self.invalidate_analysis()
            self.stop()
        if w.metronome is not None:
            w.metronome.stop()
            self._page.show_beat(tr("ui beat count").format(beat="—"))
        w._apply_audition_transition(w.auditions.cancel())

    def apply_analysis(
        self,
        res,
        signal_bytes: bytes = b"",
        replacement_token: int | None = None,
        generation: int | None = None,
    ) -> None:
        """Show the completed live analysis and retain it until explicit export.

        `generation` is checked when the GUI slot RUNS, not only when the worker
        emitted: a file takeover can land between those two moments. Direct
        callers that already own the current session may omit it.
        """
        w = self._window
        if generation is not None and generation != self._analysis_generation:
            return
        if replacement_token is not None and not self._workflow.is_current(
            replacement_token, WorkflowPhase.REPLACEMENT_CAPTURE
        ):
            return
        # the live timer is the RENDER of the CURRENT capture: the take the
        # singer has ALREADY started keeps recording, so the controller's
        # verdict is applied, never re-derived
        verdict = self._take.handle_analysis(
            capture_running=(self.thread is not None and self.thread.isRunning()),
            signal_bytes=signal_bytes,
        )
        if verdict.keep_timer:
            self._page.start_timer()
        else:
            self._page.stop_timer()
            self._page.clear_preview()
        if replacement_token is not None and self._workflow.is_current(
            replacement_token, WorkflowPhase.REPLACEMENT_CAPTURE
        ):
            w._finish_phrase_replacement(res, signal_bytes)
            return
        if replacement_token is not None:
            return
        w.edits.clear()
        w._sync_edit_history()
        outcome = finished_outcome(res, self._take.signal())
        try:
            # BEFORE the publication: the final reading must sit beside the
            # captured one on the live roll, and the roll is repainted from
            # the reading this outcome carries
            self.mark_live_final_diff(outcome.result)
        except Exception:  # the outlines are a nicety, never a lost take
            pass
        # the window shows it and keeps it for export
        w.publish_live_reading(outcome)

    def mark_live_final_diff(self, result=None) -> None:
        """Show the final reading BESIDE the captured one, on the live roll.

        `result` is the reading the caller just finished deciding; the
        no-argument form reads the window's published one, for a caller that
        arrives after the publication.
        """
        w = self._window
        try:
            seg = self.thread.segmenter if self.thread else None
            res = result if result is not None else w.result
            live_notes = (
                list(seg.notes) if seg is not None else self.state.closed_notes
            )
            if not live_notes or res is None or not res.notes:
                return
            moves = compare_match(live_notes, res.notes, res.grid)
            self.state.last_take_notes = live_notes  # for the report block
            moved = {
                i
                for i, note in enumerate(res.notes)
                if any(mv.final is note for mv in moves)
            }
            self._page.set_comparison_notes(res.notes, moved=moved)
        except Exception:  # a display nicety must never break the results
            pass

    def seek(self, t: float) -> None:
        """A plot point is a way back into the take: seek the right roll."""
        w = self._window
        if self.state.accuracy_target == "results":
            w.stack.setCurrentWidget(w.page_results)
            w.page_results.set_playhead(t)
            return
        thread = self.thread
        if thread is not None and thread.isRunning() and t < self.state.t:
            w.stack.setCurrentWidget(self._page)
            self._page.set_cursor(t)

    def apply_grid(self, grid) -> None:
        """Tempo AND beat pattern follow the take's published live grid."""
        w = self._window
        if w.metronome is None or grid is None or not grid.bpm:
            return
        w._follow_detected_bpm(grid.bpm)
        w.metronome.beats_per_measure = grid.meter.n_slots

    def announce_replay_done(self, row: dict) -> None:
        """Echo the cross-check verdict where the singer reads it."""
        w = self._window
        try:
            bar = w.statusBar()
            assert bar is not None, "the window's status bar exists on first access"
            bar.showMessage(
                tr("ui replay done").format(
                    live=agreed_count(
                        int(row.get("live_notes") or 0),
                        "unit replayed live note one",
                        "unit replayed live note many",
                    ),
                    final=agreed_count(
                        int(row.get("final_notes") or 0),
                        "unit final note one",
                        "unit final note many",
                    ),
                    rate=float(row.get("rate") or 0.0) * 100,
                ),
                8_000,
            )
        except Exception:  # a nicety on top of an archived result
            pass

    def _on_pitch(self, t: float, hz: float) -> None:
        super()._on_pitch(t, hz)
        w = self._window
        # the calibration card only reads a live pitch while it is shown, and
        # only a SUSTAINED one: a passing glide never counts
        if w.page_home.calibration_open():
            w.remember_calibration_pitch(hz)

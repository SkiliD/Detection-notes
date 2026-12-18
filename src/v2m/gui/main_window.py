"""Main window of the Voix -> MIDI application."""

from __future__ import annotations

import copy
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import audio_io, driver_fx, mic_cal
from ..core.compare import invalidate as invalidate_breakdown
from ..core.continuity import coherence_report
from ..core.edits import (
    CorrectPitchIntent,
    DeleteNotesIntent,
    EditHistory,
    EditMove,
    EditOutcome,
    EditState,
    MoveNoteIntent,
    NoteEditIntent,
    apply_note_edit,
    snapshot_state,
)
from ..core.i18n import (
    agreed_count,
    format_number,
    get_language,
    key_fact_text,
    note_count,
    note_display_pair,
    set_language,
    tr,
)
from ..core.metronome import Metronome, qt_scheduler
from ..core.pipeline import AnalysisResult, AnalyzeOptions, FileAnalysis
from ..core.playback import PlaybackBuffers, PlaybackPreparer, PlaybackSession
from ..core.reading_archives import ArchivedReading, read_archived_readings
from ..core.take_export import (
    PDF_FAILED,
    PDF_MISSING_TOOL,
    ExportOptions,
    ExportWarning,
    write_take,
)
from ..core.takes import export_stem_prefix, live_export_dir
from . import widgets
from .analysis_workflow import (
    WORKFLOW_BUSY_PHASES,
    AnalysisWorkflow,
    WorkflowPhase,
    WorkflowTransition,
)
from .audition_controller import AuditionController, AuditionRequest
from .export_destination import ExportChoice, SaveRequest, choose_export_destination
from .finder_page import FinderPage
from .home_page import HomePage
from .live_capture import LiveThread
from .live_outcome import LiveOutcome, replay_blocked
from .live_page import LivePage
from .live_producer import LiveTakeSession
from .live_session_controller import LiveSessionController
from .live_take_facts import LiveRenderState
from .mic_session import MicSession
from .panels import ErrorBanner

# The stdlib `signal` module is imported above (SIGINT), so the stub wrapper
# that declares a Qt signal arrives under its own name.
from .qt_stubs import signal as qt_signal
from .qt_stubs import status_bar
from .reading_audio import ReadingAudio
from .results_page import ResultsPage

# the opening size, the floor and the position come from ONE policy module:
# the window reads the screen it runs on and applies the plan it returns
# (the size and floor are no longer window constants)
from .window_geometry import WindowPlan, window_plan
from .workers import AnalysisThread, FullReanalysisThread, ReplayWorker, SignalAnalysisThread

AUDIO_EXTS = audio_io.AUDIO_EXTS  # single source of truth (core.audio_io)
INPUT_DEVICE_FILE = Path.home() / ".v2m_input_device"
THEME_FILE = Path.home() / ".v2m_theme"


def _archive_label(reading: ArchivedReading) -> str:
    """The compare panel's name for one archive (the wording stays GUI-side)."""
    if reading.kind == "automatic":
        return tr("ui compare automatic")
    return tr("ui compare corrected").format(version=reading.version)


def audio_filter() -> str:
    """File-dialog filter in the current language.

    Built on demand: `tr()` must run after the persisted language is
    restored, so this cannot be a module constant.
    """
    return tr("ui audio filter")


class MainWindow(QMainWindow):
    """The application window: composes the pages and renders, owns nothing else.

    The owner map lives in docs: each subsystem has ONE owner (the live take is
    `live_session_controller`, an export is sequenced by `core.take_export`,
    this window only renders their published state — e.g. `win.live`).
    """

    playbackFailed = qt_signal(str)
    result: AnalysisResult | None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_window_frame()
        self._init_analysis_state()
        self._init_playback_state()
        self._init_calibration_state()
        self._init_preferences_and_shortcuts()
        self._build_central_shell()
        self._build_home_page()
        self._build_results_page()
        self._build_live_page()
        self._wire_live_session()
        self._build_finder_page()
        self._mount_pages()
        self.retranslate()
        # The saved theme must reach every page the window BUILT, not only the
        # one `retranslate` refreshes: each page assembles its own STYLE
        # strings, and a saved light theme opened with the home page lit while
        # the live page kept the dark sheet drawn during construction
        # (measured: the hint line's text at #C9C2B3 against tokens #544B40).
        # The painted views need no pass here: they read the tokens when they
        # are constructed, after `widgets.set_theme(self._theme)` above.
        self._refresh_page_theme()
        self._refresh_input_device_status()

    def _setup_window_frame(self) -> None:
        """The window chrome: status bar, language, title, screen plan, drops."""
        # The status line carries the take's key qualifiers; at 900 px the full
        # line outgrows one row, so the bar wraps and grows with it.
        self.setStatusBar(widgets.WrappingStatusBar(self))
        get_language()  # restore the persisted choice before building the UI
        self.setWindowTitle(tr("ui window title"))
        # The window opens FOR the screen it runs on (gui/window_geometry.py
        # owns the policy): its default 1280x780 hangs past the edges of a
        # scaled laptop screen, and its old fixed 900x560 floor left the
        # window taller than the desktop with no way to shrink it back on.
        self._screen_hooked = False
        plan = self._screen_plan()
        self.setMinimumSize(plan.min_width, plan.min_height)
        self.resize(plan.width, plan.height)
        self.move(plan.x, plan.y)
        self.setAcceptDrops(True)

    def _init_analysis_state(self) -> None:
        """Analysis facts owned by the window: result, threads, workflow, edits."""
        self.result = None  # last AnalysisResult
        self.analyze_thread: AnalysisThread | None = None
        # the note finder's state lives IN the page (finder_page.FinderPage:
        # session + thread) — the window keeps no finder mirror
        self.audio = ReadingAudio()  # the displayed reading's audio, resolved once
        # the accuracy history lives IN the live page (its only writer);
        # the archive below consumes it through the page
        self._analysis_started_at: float = 0.0  # cache-status timing (perf_counter)
        self._replay_worker = None  # ReplayWorker: the take's own cross-check
        # an opened file waiting for the running replay to leave the DSP
        self._pending_analysis_path: str | None = None
        self.workflow = AnalysisWorkflow()
        self._signal_analysis_thread: SignalAnalysisThread | None = None
        self._full_reanalysis_thread: FullReanalysisThread | None = None
        # the note edits' undo/redo: whole-take states (core.edits owns the
        # history; this window snapshots its facts and applies restorations)
        self.edits = EditHistory()

    def _init_playback_state(self) -> None:
        """The live take controller, playback session, auditions and play timer."""
        # the take in progress, ONE owner: stem (minted once), signal (the
        # event's bytes), replay queue (survives a new take), sidecar and
        # timer decisions — this window is its Qt adapter (applies its
        # Verdicts)
        self.take_ctl = LiveSessionController()
        self.metronome = None  # created when the user opts in
        self.playback = PlaybackSession(audio_io.SR, on_error=self._on_playback_error)
        # the prepared pair and its voice memo live in core.playback; this
        # window owns no second copy of either source
        self._playback_preparer = PlaybackPreparer()
        # the short auditions' lifecycle has ONE owner: identity, the
        # Space toggle, replacements and the drag's two-clip sequence live
        # in the controller — this window only prepares clips and applies
        # the returned transitions to the pages' note-only readouts
        self.auditions = AuditionController(self.playback)
        self.playbackFailed.connect(self._show_playback_error)
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)  # ~30 fps playhead updates
        self._play_timer.timeout.connect(self._on_play_tick)

    def _init_calibration_state(self) -> None:
        """The calibration card's timers, hold rule and capture session."""
        # the calibration card's collector: one held pitch per round
        self._calibration_timer = QTimer(self)
        self._calibration_timer.setInterval(400)
        self._calibration_timer.timeout.connect(self._calibration_feed_tick)
        # the hold rule is Qt-free; this window only drives it with the tick
        self._calibration_hold = mic_cal.CalibrationHold()
        # the card's OWN capture lifecycle, one owner: the session builds the
        # thread, starts it, stops it boundedly and names its failure. The
        # window only wires the card's own signals through the factory.
        self._calibration_mic = MicSession(self._build_calibration_thread, self)
        self._calibration_mic.failed.connect(self._calibration_failed)

    def _init_preferences_and_shortcuts(self) -> None:
        """Input device choice, saved theme and the window's undo/delete keys."""
        self._selected_input_key: str | None = self._read_input_device_key()
        self._theme = self._read_theme()
        widgets.set_theme(self._theme)
        self._active_input_label = ""
        self.input_device_fell_back = False
        # Ctrl+Z / Ctrl+Y (StandardKey.Redo covers Ctrl+Shift+Z too): the
        # handlers no-op when there is nothing to restore
        undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        undo_shortcut.activated.connect(self.on_undo_edit)
        redo_shortcut = QShortcut(QKeySequence.StandardKey.Redo, self)
        redo_shortcut.activated.connect(self.on_redo_edit)
        # Del removes the SELECTED range as one undoable edit; the handler
        # itself guards (another page, no selection → silent no-op), and a
        # focused line edit still eats the key for its own text
        delete_shortcut = QShortcut(QKeySequence.StandardKey.Delete, self)
        delete_shortcut.activated.connect(self.on_delete_selection)

    def _build_central_shell(self) -> None:
        """The stacked pages and the one error banner above them."""
        # Single error banner shown above every page (no modal error popups).
        self.stack = QStackedWidget()
        self.error_banner = ErrorBanner()
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.error_banner)
        root.addWidget(self.stack, stretch=1)
        self.setCentralWidget(central)

    def _build_home_page(self) -> None:
        """Build the home page with the window's take-off callbacks."""
        self.page_home = HomePage(
            open_file=self.on_open_file,
            start_live=self.on_start_live,
            open_finder=self.on_open_finder,
            open_take=self.start_analysis,
            toggle_language=self.on_toggle_language,
            snapshot_factory=self._coherence_snapshot,
            show_status=lambda message, timeout: status_bar(self).showMessage(message, timeout),
            on_calibrate_toggled=self._on_calibrate_toggled,
            input_devices=self._input_device_choices,
            driver_note=driver_fx.enhancement_note,
            selected_input_key=self._selected_input_key,
            input_device_changed=self._on_input_device_changed,
            theme=self._theme,
            theme_changed=self._on_theme_changed,
            refresh_settings_on_init=False,
        )

    def _build_results_page(self) -> None:
        """Build the results page and inject the window's edit/export actions."""
        # The results page is a Page module (ADR 0010's full shape): it owns
        # its widgets (waveform, staff, roll, keyboard, options, play
        # buttons) and its rendering behavior; the window injects the user
        # actions that drive window state and keeps the FACTS (result,
        # audio cache, playback session, exports). Widget readers go
        # through `page_results.<widget>`.
        self.page_results = ResultsPage(
            on_seek=self.on_seek,
            correct_note=self.on_correct_note,
            note_moved=self.on_note_moved,
            replace_phrase=self.on_start_phrase_replacement,
            finish_replacement=self.on_finish_phrase_replacement,
            toggle_play=self.on_toggle_play,
            toggle_voice=self.on_toggle_voice,
            toggle_both=self.on_toggle_both,
            piano_volume_changed=self.on_piano_volume_changed,
            transpose_changed=self.on_transpose_changed,
            export_again=self.on_export_again,
            reinterpret=self.on_reinterpret,
            full_reanalyze=self.on_full_reanalyze,
            open_file=self.on_open_file,
            back_home=self.on_back_home,
            undo_edit=self.on_undo_edit,
            redo_edit=self.on_redo_edit,
            jump_edit_state=self.on_jump_edit_state,
            accept_replacement=self._on_accept_replacement,
            cancel_replacement=self._on_cancel_replacement,
            audition_replacement=self.on_audition_replacement,
            audition_original=self.on_audition_original,
            show_live_roll=self.on_show_live_roll,
            open_archived_comparison=self.on_open_archived_comparison,
            audition_note=self.on_audition_note,
            audition_pitch=self.on_audition_key,
            stop_audition=self.stop_playback,
            toggle_live_comparison=self.on_toggle_live_comparison,
        )

    def _build_live_page(self) -> None:
        """Build the live page with the window's capture and audition verbs."""
        # The live page is a Page module (ADR 0010's full shape): it owns
        # its widgets AND its behavior — the window composes it, injecting
        # the callables it cannot own. All widget readers (tests, smoke
        # script, the window itself) go through `page_live.<widget>`;
        # `_live_timer` is the page's timer.
        self.page_live = LivePage(
            self,
            state_getter=lambda: self.live,
            thread_getter=lambda: self.live_session.thread,
            on_stop=self.on_stop_live,
            toggle_metronome=self.on_metronome_toggled,
            metronome_bpm_changed=self.on_metronome_bpm_changed,
            expected_note=self._expected_midi,
            silence_message=lambda msg: status_bar(self).showMessage(msg, 2_500),
            error_message=lambda msg: self.show_error(msg, timeout=10_000),
            gate_rms=lambda: audio_io.GATE_RMS,
            on_review_back=self.on_exit_live_roll,
            audition_note=self.on_audition_live_note,
            stop_audition=self.stop_playback,
            go_home=self.on_live_home,
        )

    def _wire_live_session(self) -> None:
        """Connect the live capture session to its page, workflow and controller."""
        # the live capture's mechanism has ONE owner: the session holds the
        # thread and the render state, this window keeps the commands
        self.live_session = LiveTakeSession(
            self.page_live,
            self.workflow,
            self.take_ctl,
            self,
        )
        self.live_session.analysisArrived.connect(self.live_session.apply_analysis)
        self.live_session.replacementFailed.connect(self._cancel_phrase_replacement)
        self.live_session.gridChanged.connect(self.live_session.apply_grid)

    def _build_finder_page(self) -> None:
        """Build the note finder page with its thread factory and window callbacks."""
        # The finder page is a Page module (ADR 0010's shape): it owns its
        # widgets AND its behavior — window dependencies injected (where
        # home is, where errors go), thread injected as a factory. The
        # window composes; it keeps no finder mirror.
        self.page_finder = FinderPage(
            thread_factory=self._new_finder_input_thread,
            go_home=lambda: self.stack.setCurrentWidget(self.page_home),
            show_error=self._on_error,
            clear_error=self.error_banner.clear,
            audition_note=self.on_audition_key,
        )

    def _mount_pages(self) -> None:
        """Place the four pages into the window's stack in tab order."""
        self.stack.addWidget(self.page_home)
        self.stack.addWidget(self.page_results)
        self.stack.addWidget(self.page_live)
        self.stack.addWidget(self.page_finder)
        self.stack.currentChanged.connect(self._on_page_changed)

    def _on_page_changed(self, index: int) -> None:
        """Let the results page probe its PDF tool when it becomes active."""
        if self.stack.widget(index) is self.page_results:
            self.page_results.activate()

    # Pages are Page modules (gui/*_page.py); MainWindow owns the window
    # state (result, cache, playback, captures) and the user callbacks.

    # ------------------------------------------------------------------
    # The screen the window runs on. `gui/window_geometry.py` owns the
    # POLICY (how big a window opens on a given screen, and how far it may
    # shrink); this window only reads the screen into a plan and applies it —
    # the whole plan once, in `__init__` (floor, size, position), and the
    # FLOOR alone when the window moves to another monitor.
    # ------------------------------------------------------------------
    def _screen_plan(self, screen=None) -> WindowPlan:
        screen = screen or self.screen() or QApplication.primaryScreen()
        assert screen is not None, "a window rendering a plan always has a screen"
        rect = screen.availableGeometry()
        return window_plan(rect.width(), rect.height(), rect.x(), rect.y())

    def _adapt_floor_to_screen(self, screen) -> None:
        """Re-clamp the FLOOR to the screen the window now sits on.

        Dragging the window onto a smaller monitor must leave it shrinkable
        there; back on a large one the floor returns to its full height. The
        window's own size and position stay as the user left them — the move
        was their decision, not ours.
        """
        plan = self._screen_plan(screen)
        self.setMinimumSize(plan.min_width, plan.min_height)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt's own name
        super().showEvent(event)
        # one hook per window: the screen the user drags the window onto is
        # only reachable through the window handle, which exists from here
        handle = self.windowHandle()
        if handle is not None and not self._screen_hooked:
            self._screen_hooked = True
            handle.screenChanged.connect(self._adapt_floor_to_screen)

    # ------------------------------------------------------------------
    # Language (fr / en, persisted)
    # ------------------------------------------------------------------
    def on_toggle_language(self) -> None:
        """Toggle fr <-> en and retranslate the whole UI immediately."""
        set_language("en" if get_language() == "fr" else "fr")
        self.retranslate()

    def _read_theme(self) -> str:
        """Load the saved theme; malformed or missing values keep dark mode."""
        try:
            value = THEME_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return "dark"
        return value if value in widgets.THEMES else "dark"

    def _write_theme(self, theme: str) -> None:
        """Persist the selected theme best-effort."""
        try:
            THEME_FILE.write_text(theme, encoding="utf-8")
        except OSError:
            pass

    def _on_theme_changed(self, theme: str) -> None:
        """Apply the selected theme immediately and keep all page facts in sync."""
        if theme not in widgets.THEMES:
            raise ValueError(f"unknown theme: {theme}")
        app = QApplication.instance()
        previous_theme = self._theme
        self._theme = theme
        try:
            widgets.set_theme(theme)
            if isinstance(app, QApplication):
                app.setStyleSheet(widgets.theme_stylesheet())
            self.page_home.set_theme(theme)
        except Exception:
            self._theme = previous_theme
            widgets.set_theme(previous_theme)
            self.page_home.set_theme(previous_theme)
            if isinstance(app, QApplication):
                app.setStyleSheet(widgets.theme_stylesheet())
            raise
        self._write_theme(theme)
        self._refresh_theme_views()

    def _refresh_theme_views(self) -> None:
        """Re-ink every page's painted widgets from the current tokens.

        Each page owns the widgets it built and names one repaint pass for its
        subtree; the window composes the four pages and never enumerates
        widget types or reaches into a page's children. The page-local styles
        are rebuilt on the same pass, and the home page's deck follows the
        language the same way it did after a theme switch.
        """
        for page in (self.page_home, self.page_finder, self.page_live, self.page_results):
            page.retheme()
        self._refresh_page_theme()
        self.page_home.retranslate()

    def _refresh_page_theme(self) -> None:
        """Rebuild every page's own styles from the active palette.

        The pages assemble their stylesheets themselves (the painted views
        take the tokens in their constructors and again through `retheme`).
        Everything a page builds from a STRING is rebuilt here, so the startup
        path and a theme switch share one call instead of the startup path
        refreshing only home.
        """
        self.page_home.refresh_theme()
        self.page_finder.refresh_theme()
        self.page_live.refresh_theme()
        self.page_results.refresh_theme()

    def retranslate(self) -> None:
        """Refresh every window string in the current language."""
        self.setWindowTitle(tr("ui window title"))
        self.page_home.retranslate()
        self.page_home.set_theme(self._theme)
        self.page_finder.retranslate()
        self.page_results.retranslate()
        self.page_live.retranslate()
        self.page_live.refresh_accuracy()
        self.page_live.refresh_expected(self.live.t)
        if (
            self.live_session.thread is None or not self.live_session.thread.isRunning()
        ) and not self.page_live.review_active():
            self.page_live.announce(tr("ui mic preparing"))
            self.page_live.set_input_state("ui mic waiting")

    # ------------------------------------------------------------------
    # Errors (inline red banner)
    # ------------------------------------------------------------------
    def show_error(self, message: str, timeout: int = 0) -> None:
        self.error_banner.show_error(message)
        if timeout:
            QTimer.singleShot(timeout, self.error_banner.clear)

    def _on_error(self, msg: str) -> None:
        self.show_error(msg, timeout=8_000)

    def _on_playback_error(self, message: str) -> None:
        """Publish an audio-thread failure to the GUI thread."""
        self.playbackFailed.emit(message)

    def _show_playback_error(self, message: str) -> None:
        self.show_error(tr("err ui playback").format(e=message), timeout=8_000)

    # ------------------------------------------------------------------
    # Playback (ear-check of the analysis, synced playhead). The session
    # and its clock live HERE (a window fact); the page renders it.
    # ------------------------------------------------------------------
    def _piano_gain(self) -> float:
        """Slider 0-100 -> render gain (70 = neutral, 0 = mute)."""
        return self.page_results.piano_gain()

    def _rebuild_piano(self, *, resume: bool = True) -> None:
        """Re-prepare both sources at the current gain; resume if it sounded.

        The core preparer builds the pair together and reuses the voice across
        gain-only changes, so a volume change can never pair the new piano with
        another take's voice. An active short audition is left untouched: its
        clip stays staged and sounding, and the new settings apply on the next
        start (the approved spec — volume never interrupts a decision clip).

        `resume=False` lets a caller that also changes the transposition
        restart the shared timeline ONCE, after both sources are ready,
        instead of starting the old mix and replacing it.
        """
        was_playing = self.playback.playing if resume else False
        pos = self.playback.position() if was_playing else 0.0
        mode = self.playback.mode
        if self.result is None:
            return
        if self.auditions.active:
            self._sync_play_buttons()
            return
        if self._restage_sources() is None:
            return
        if was_playing and mode:
            self.playback.play(mode, pos)
            self._play_timer.start()
        self._sync_play_buttons()

    def on_piano_volume_changed(self, _value: int) -> None:
        self._rebuild_piano()

    def on_transpose_changed(self, _value: int) -> None:
        """Prepare both audible sources at the new pitch, then resume once."""
        shared_was_playing = self.playback.playing
        shared_pos = self.playback.position() if shared_was_playing else 0.0
        shared_mode = self.playback.mode
        self._rebuild_piano(resume=False)
        if self.auditions.active:
            return  # the audition keeps sounding; settings apply next start
        if shared_was_playing and shared_mode:
            self.playback.play(shared_mode, shared_pos)
            self._play_timer.start()
            self._sync_play_buttons()

    # Playback. ONE player for the three sources (piano, voice, both):
    # `playback` owns the clock and the output stream, the tick renders
    # from it, so the playhead follows whichever mode is sounding. Every
    # new playback starts by stopping the previous one.

    def _voice_signal(self) -> np.ndarray | None:
        """Return the original audio for either a live or file analysis."""
        return self.audio.displayed(self.result, self.live)

    def _sync_play_buttons(self) -> None:
        self.page_results.sync_play_buttons(self.playback.mode if self.playback.playing else None)

    def _prepared_sources(self) -> PlaybackBuffers | None:
        """Prepare this take's two buffers through the one core recipe."""
        if self.result is None:
            return None
        return self._playback_preparer.prepare(
            self.result.notes,
            self._voice_signal(),
            sr=self.result.sr,
            transpose=self.page_results.transpose_st(),
            gain=self._piano_gain(),
        )

    def _restage_sources(self) -> PlaybackBuffers | None:
        """Replace both session sources, or leave them when no take exists."""
        prepared = self._prepared_sources()
        if prepared is None:
            return None
        self.playback.set_sources(piano=prepared.piano, voice=prepared.voice)
        return prepared

    def _start(self, kind: str, t: float = 0.0) -> None:
        """Start one source at `t`, stopping every other playback first."""
        if self.result is None:
            return
        self.stop_playback()
        if self._restage_sources() is None:
            return
        if not self.playback.play(kind, t):
            return
        self._play_timer.start()
        self._sync_play_buttons()

    def on_toggle_play(self) -> None:
        # an active short audition never reads as "piano is playing": the
        # button always cancels it and starts THIS button's whole-take mode
        if self.auditions.active:
            self._start("piano")
            return
        if self.playback.playing and self.playback.mode == "piano":
            self.stop_playback()
            return
        self._start("piano")

    def on_toggle_voice(self) -> None:
        """Play the original recording through the shared timeline."""
        if self.auditions.active:
            self._start("voice")
            return
        if self.playback.playing and self.playback.mode == "voice":
            self.stop_playback()
            return
        self._start("voice")

    def on_toggle_both(self) -> None:
        """Piano over the voice (comparative listening), or stop both."""
        if self.auditions.active:
            self._start("both")
            return
        if self.playback.playing:
            self.stop_playback()
            return
        self._start("both")

    def on_seek(self, t: float) -> None:
        """Double-click on the piano roll: play from there (or just move).

        Every exit resolves what was sounding: an audition's readout must
        not outlive the tick that observes it.
        """
        if self.result is None:
            return
        self._play_timer.stop()
        self.page_results.set_playhead(t, follow=False)
        self.page_results.set_wave_position(t)
        # the TAKE's length: `playback.duration` is whatever was loaded
        # last — an audition leaves its short slice there, which would make
        # every later click read as "the end"
        if t >= self.result.duration_s - 0.05:
            self.stop_playback()
            return
        # Preserve the source selected by the user, including piano + voice.
        self._start(self.playback.mode or "piano", t)

    def _on_play_tick(self) -> None:
        tick = self.auditions.observe()
        if tick.position is not None:
            self.page_results.show_playback_position(tick.position, tick.duration)
            self._sync_play_buttons()
            return
        # the adapter went idle: ONE completion path for every audition
        # kind, the controller answers the observation with the transition
        assert tick.transition is not None
        self._play_timer.stop()
        self._apply_audition_transition(tick.transition)
        # AFTER the transition: its second clip is already sounding, so the
        # buttons must read the mode the transition left playing
        self._sync_play_buttons()
        if tick.keep_observing:
            self._play_timer.start()
        self.page_results.set_keys_playhead(-1.0)

    def stop_playback(self) -> None:
        self._play_timer.stop()
        if self.auditions.active:
            # the cancel owns the session's stop while an audition sounds:
            # ONE stop per stop request, the identity cleared, and the
            # returned fact names the readout to clear
            self._apply_audition_transition(self.auditions.cancel())
        else:
            self.playback.stop()
        self.page_results.reset_play_buttons()

    def on_back_home(self) -> None:
        """Leave the analyze page: the playback must NOT keep sounding.

        One owner for the navigation back, and it stops the audio first —
        a page switch alone would leave the PlaybackSession running.
        """
        self.stop_playback()
        self.stack.setCurrentWidget(self.page_home)

    def on_live_home(self) -> None:
        """Leave the live page for home: a running capture is stopped."""
        self.live_session.leave()
        self.on_back_home()

    def on_show_live_roll(self) -> None:
        """Review the frozen live roll: the notes as the take captured them.

        The stopped take's closed notes stay on the live page's roll after
        the final analysis (`on_stop_live` hands them over); this is the way
        back to that reading from the results page, without starting a new
        take. Only a live take has one; a replacement capture is mid-flight,
        so it takes precedence over the detour.
        """
        if self.result is None or self.result.source != "live":
            return
        if self.workflow.phase in (
            WorkflowPhase.SPLICE_ANALYSIS,
            WorkflowPhase.REPLACEMENT_CAPTURE,
        ):
            return
        if self.workflow.phase is WorkflowPhase.REPLACEMENT_DECISION:
            self._abandon_pending_replacement()
        self.stop_playback()
        self.page_live.enter_review()
        self.stack.setCurrentWidget(self.page_live)

    def on_toggle_live_comparison(self, visible: bool) -> None:
        """Show or hide the final reading on the captured live roll."""
        self.page_live.set_comparison_visible(visible)

    def on_exit_live_roll(self) -> None:
        """Leave the frozen roll and return to the final analysis."""
        self.page_live.exit_review()
        if self.result is not None:
            self.stack.setCurrentWidget(self.page_results)

    def _current_analysis_signal(self) -> np.ndarray | None:
        """Return the exact audio buffer behind the currently shown result."""
        return self.audio.displayed(self.result, self.live)

    def _start_full_reanalysis(
        self,
        *,
        signal: np.ndarray,
        source: AnalysisResult,
    ) -> None:
        """Start pYIN again from retained audio without replacing the old view."""
        context = self.workflow.begin_full_reanalysis(source, signal)
        if context is None:
            return
        self.error_banner.clear()
        self.stop_playback()
        self.page_results.set_full_reanalysis(True)
        options = AnalyzeOptions(min_note_s=self.page_results.min_note_ms() / 1000.0)
        worker = FullReanalysisThread(context.signal, source.sr, source.source, options)
        self._full_reanalysis_thread = worker
        worker.progress.connect(
            lambda fraction, message, token=context.token: self._on_full_reanalysis_progress(
                token, fraction, message
            )
        )
        worker.finishedOk.connect(
            lambda result, token=context.token: self._on_full_reanalysis_done(result, token)
        )
        worker.failed.connect(
            lambda error, token=context.token: self._on_full_reanalysis_failed(error, token)
        )
        worker.finished.connect(
            lambda current=worker: self._on_full_reanalysis_thread_finished(current)
        )
        worker.start()

    def on_full_reanalyze(self) -> None:
        """Rebuild pYIN evidence from audio instead of re-reading the observation."""
        source = self.result
        signal = self._current_analysis_signal()
        if source is None or signal is None or len(signal) == 0:
            self.show_error(tr("err full reanalysis audio"), timeout=6_000)
            return
        self._start_full_reanalysis(signal=signal, source=source)

    def _on_full_reanalysis_progress(
        self, token: int, fraction: float, message: str
    ) -> None:
        if self.workflow.is_current(token, WorkflowPhase.FULL_REANALYSIS):
            self.page_results.set_full_reanalysis_progress(fraction, message)

    def _on_full_reanalysis_thread_finished(self, worker: FullReanalysisThread) -> None:
        """Release only the worker whose run method just returned."""
        if self._full_reanalysis_thread is worker and not worker.isRunning():
            self._full_reanalysis_thread = None

    def _on_full_reanalysis_done(self, result: AnalysisResult, token: int) -> None:
        """Publish a completed fresh reading, preserving audio and take facts."""
        transition = self.workflow.accept_current(token, WorkflowPhase.FULL_REANALYSIS)
        if transition is None or transition.full_reanalysis is None:
            return
        context = transition.full_reanalysis
        source = context.source
        signal = context.signal
        result.source = source.source

        self.audio.clear()
        if source.source == "live":
            self.live.signal = signal
        else:
            self.audio.cache_file(source.source, signal)
        self.stop_playback()
        self.edits.clear()
        self._sync_edit_history()
        previous = source
        self.result = result
        self._restage_sources()
        self.show_result(result, signal)
        self._publish_reading_diff(previous, result)
        if source.source == "live":
            from ..core.compare import breakdown, read_block

            prior = read_block(getattr(source, "live_vs_final", None))
            if self.live.last_take_notes:
                result.live_vs_final = breakdown(
                    self.live.last_take_notes,
                    result.notes,
                    result.grid,
                    dropped=prior.dropped if prior is not None else None,
                    drain_min=prior.drain_min if prior is not None else None,
                )
        self.page_results.finish_full_reanalysis()
        status_bar(self).showMessage(
            tr("ui status full reanalyzed").format(count=note_count(len(result.notes))),
            8_000,
        )

    def _on_full_reanalysis_failed(self, error: str, token: int) -> None:
        """Keep the prior reading and edits if a fresh evidence pass fails."""
        transition = self.workflow.fail_full_reanalysis(token)
        if transition is None or transition.full_reanalysis is None:
            return
        context = transition.full_reanalysis
        self.result = context.source
        self._restage_sources()
        self.show_result(context.source, context.signal)
        self.page_results.finish_full_reanalysis()
        self.show_error(tr("err full reanalysis failed").format(e=error), timeout=8_000)

    # ------------------------------------------------------------------
    # the before/after reading diff (core.reading_diff renders nothing:
    # the window decides WHEN two readings are comparable)
    # ------------------------------------------------------------------
    def _publish_reading_diff(self, before, after) -> None:
        """Compute and show one before/after comparison for the SAME audio.

        `before` is the reading that was SHOWN, `after` the one that just
        succeeded. If comparison fails, the previous diagnostic stays cleared:
        it must never be shown beside a reading it does not describe, nor cost
        the reading itself.
        """
        # The current reading has already been replaced by the caller. Drop
        # the previous diagnostic first: if this optional comparison fails,
        # it must not remain beside a reading it does not describe.
        self._clear_reading_diff()
        try:
            from ..core.reading_diff import compare_readings

            comparison = compare_readings(before, after)
        except Exception:
            return  # a diagnostic may never cost the reading it describes
        self.page_results.set_reading_diff(comparison)

    def _clear_reading_diff(self) -> None:
        """The shown presentation no longer describes this take's state
        (a new take/file, a manual edit, a replacement decision): drop it."""
        self.page_results.clear_reading_diff()

    def on_reinterpret(self) -> None:
        """Re-read the take's CACHED evidence with the current thresholds.

        The observation (cleaned curve + attacks) is already on the result:
        `interpret_observation` re-reads it in milliseconds — no decode, no
        pYIN. The min-note spin decides how long a sung note must hold
        before it counts; the transpose spin still applies at export. The
        re-read only refills the VIEWS: the user explicitly asked for a
        different reading, nothing is exported until they export again.
        """
        res = self.result
        if self.workflow.phase is not WorkflowPhase.IDLE:
            return
        if res is None or getattr(res, "observation", None) is None:
            self.show_error(tr("err reinterpret none"), timeout=6_000)
            return
        # a re-reading replaces the whole interpretation: the edit history's
        # snapshots describe the previous reading, so they start over
        self.edits.clear()
        self._sync_edit_history()
        self.stop_playback()
        opts = AnalyzeOptions(min_note_s=self.page_results.min_note_ms() / 1000.0)
        observation = res.observation
        assert observation is not None  # guarded above; narrows for the reader
        try:
            from ..core.pipeline import interpret_observation

            reinterpreted = interpret_observation(
                observation,
                tempo=res.tempo,
                source=res.source,
                opts=opts,
                report=lambda f, m: None,
            )
        except Exception as e:
            self.show_error(tr("err reinterpret failed").format(e=e), timeout=8_000)
            return
        # keep the take's identity and export payload, swap the reading
        reinterpreted.source = res.source
        reinterpreted.grid = res.grid
        previous = res
        self.result = reinterpreted
        self._restage_sources()
        self.show_result(reinterpreted)
        self._publish_reading_diff(previous, reinterpreted)

        status_bar(self).showMessage(
            tr("ui status reinterpreted").format(
                count=note_count(len(reinterpreted.notes))
            ),
            8_000,
        )

    # ------------------------------------------------------------------
    # File analysis
    # ------------------------------------------------------------------
    def on_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("ui choose file"), "", audio_filter())
        if not path:
            return
        self.start_analysis(path)

    def start_analysis(self, path: str) -> None:
        """Validate, let the workflow take over, then mutate the page and run.

        A NORMAL live capture owns the DSP until it is stopped: opening a file
        while one runs is refused BEFORE the workflow decision, so no page or
        replacement state can change for a request that cannot run. A pending
        replacement is the one takeover the workflow accepts; its returned
        resolution is applied only after that acceptance, and its still-running
        capture is stopped before the file worker starts.

        A replay also owns the DSP until its worker's `finished` arrives. The
        validated file request stops that replay and waits for its thread: the
        interrupted stem goes back to the FRONT of the queue, so the analysis
        starts with one DSP thread, then the take order resumes.
        """
        if self._pending_analysis_path is not None:
            self.show_error(tr("err ui analysis busy"), timeout=6_000)
            return
        live_running = (
            self.live_session.thread is not None
            and self.live_session.thread.isRunning()
        )
        if live_running and self.workflow.phase is not WorkflowPhase.REPLACEMENT_CAPTURE:
            self.show_error(tr("err ui file while live"), timeout=6_000)
            return
        if self.workflow.phase in (
            WorkflowPhase.FILE_ANALYSIS,
            WorkflowPhase.FULL_REANALYSIS,
            WorkflowPhase.SPLICE_ANALYSIS,
        ):
            self.show_error(tr("err ui analysis busy"), timeout=6_000)
            return
        p = Path(path)
        if not p.exists():
            self.show_error(tr("err ui missing").format(path=path))
            self.stack.setCurrentWidget(self.page_home)
            return
        if p.suffix.lower() not in AUDIO_EXTS:
            self.show_error(
                tr("err ui unsupported format").format(
                    ext=p.suffix or "?",
                    fmts=", ".join(e.lstrip(".") for e in AUDIO_EXTS),
                )
            )
            return
        try:
            if p.stat().st_size == 0:
                self.show_error(tr("err ui empty").format(name=p.name))
                return
        except OSError as e:
            self.show_error(tr("err ui unreadable").format(e=e))
            return

        replay = self._replay_worker
        if replay is not None and replay.isRunning():
            self.take_ctl.enqueue_replay(Path(replay.stem).name, front=True)
            self._pending_analysis_path = path
            replay.stop()
            status_bar(self).showMessage(tr("ui status analysis waits replay"), 6_000)
            return

        start = self.workflow.begin_file_analysis(path, abandon_replacement=True)
        if start is None:
            return
        # Accepted: clear the old banner, invalidate a live reading still queued
        # for this page, then apply the takeover facts. The page is untouched
        # before this point.
        self.error_banner.clear()
        self.live_session.invalidate_analysis()
        self._apply_abandoned_replacement(start.abandoned)
        if start.stop_live:
            self.on_stop_live()
        self.page_results.begin_analysis()
        self.stack.setCurrentWidget(self.page_results)
        self.page_results.set_source_name(p.name)
        worker = AnalysisThread(path, AnalyzeOptions())
        self.analyze_thread = worker
        token = start.run.token
        worker.progress.connect(
            lambda fraction, message, token=token: self._on_progress(
                fraction, message, token
            )
        )
        worker.finishedOk.connect(
            lambda outcome, token=token: self._on_analysis_done(outcome, token)
        )
        worker.failed.connect(
            lambda error, token=token: self._on_analysis_failed(error, token)
        )
        worker.finished.connect(
            lambda current=worker: self._on_analysis_thread_finished(current)
        )
        worker.start()
        self._analysis_started_at = time.perf_counter()

    def _on_progress(self, fraction: float, message: str, token: int) -> None:
        if not self.workflow.is_current(token, WorkflowPhase.FILE_ANALYSIS):
            return
        self.page_results.set_progress(int(fraction * 100))
        context = self.workflow.file_analysis
        name = Path(context.path).name if context is not None else tr("ui no file")
        self.page_results.set_file_label(f"{name} — {message}")

    def _on_analysis_thread_finished(self, worker: AnalysisThread) -> None:
        """Release the worker, then let the replay queue resume.

        A completion/failure signal can reach the GUI before QThread's own
        `finished` signal. The workflow is already IDLE by then, so this is
        the point where a queued replay may start without overlapping the
        analysis thread.
        """
        if self.analyze_thread is worker and not worker.isRunning():
            self.analyze_thread = None
            self._pump_replay_queue()

    def _on_analysis_failed(self, error: str, token: int) -> None:
        """Report a file failure only while its token still owns the phase."""
        transition = self.workflow.fail_file_analysis(token)
        if transition is None:
            return
        self.page_results.set_progress(0)
        self.show_error(error, timeout=8_000)
        self._pump_replay_queue()

    def _coherence_snapshot(self):
        """The core snapshot is the one aggregation pass for every view."""
        from ..core import coherence as coh

        return coh.build_snapshot(coh.LIVE_TAKES_DIR)

    def on_show_coherence(self) -> None:
        """Thin public delegation to the home page's coherence view."""
        self.page_home.show_coherence()

    def _coherence_summary(self, res) -> str:
        """The one-line coherence verdict for the status bar (or '')."""
        try:
            observation = getattr(res, "observation", None)
            if observation is None:
                return ""
            block = coherence_report(observation, res.notes)
            checked, n = block["checked"], len(block["suspects"])
            if n:
                return tr("ui coherence suspects").format(
                    suspects=agreed_count(n, "unit suspect one", "unit suspect many"),
                    checked=agreed_count(
                        checked, "unit audited note one", "unit audited note many"
                    ),
                )
            return tr("ui coherence clean").format(
                checked=agreed_count(
                    checked, "unit audited note one", "unit audited note many"
                )
            )
        except Exception:
            return ""

    def _on_analysis_done(self, outcome: FileAnalysis, token: int) -> None:
        transition = self.workflow.complete_file_analysis(token)
        if transition is None or transition.file_analysis is None:
            return
        res = outcome.analysis
        # a new file is a new take: its old splice decision is already
        # abandoned when the validated analysis starts.
        self.page_results.clear_reading_diff()
        self.edits.clear()
        self._sync_edit_history()
        self.result = res
        # retain the exact decoded samples used for this analysis: waveform
        # rendering must not reopen the source file.
        self.audio.clear()
        self.audio.cache_file(res.source, outcome.audio)
        self.live.signal = None  # a file view must never show a live take
        self.stop_playback()
        self._restage_sources()
        self.show_result(res, outcome.audio)
        # The analysis remains editable; the export button writes artifacts.
        summary = self._coherence_summary(res)
        if summary:
            status_bar(self).showMessage(tr("ui status coherence").format(summary=summary), 10_000)
        # Keep the cache explanation last: before the file outcome carried
        # this fact, its queued signal ran after this handler and the
        # coherence summary. A synchronous write here would be overwritten.
        if outcome.cache_used:
            elapsed_ms = 1000.0 * (time.perf_counter() - self._analysis_started_at)
            status_bar(self).showMessage(tr("ui status cache").format(ms=elapsed_ms), 8_000)
        self._pump_replay_queue()

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------
    def export_results(
        self,
        save_path: Path | None = None,
        format_suffix: str | None = None,
    ) -> None:
        if self.result is None:
            return
        if self.workflow.phase in WORKFLOW_BUSY_PHASES:
            return  # a splice decision or fresh evidence pass is in progress
        res = self.result
        stem = export_stem_prefix(
            res.source, self.take_ctl.export_stem() if res.source == "live" else res.source
        )
        manually_corrected = bool(getattr(res, "manual_pitch_corrections", False))
        archive_sidecar = (
            self._stage_live_export(res, stem, manually_corrected)
            if res.source == "live"
            else False
        )
        archive_signal = self.audio.export(
            res, self.live, corrected=manually_corrected
        )
        options = ExportOptions(
            quantize_s=(res.quantize_step(16) if self.page_results.quantize_checked() else None),
            transpose=self.page_results.transpose_st(),
            record_audio=self.live.record_audio,
            pdf=(self.page_results.pdf_checked() or format_suffix == ".pdf"),
            live_notes=self.live.last_take_notes,
            manual_corrections=manually_corrected,
            automatic_result=self.live.automatic_result if res.source == "live" else None,
            archive_corrected_reading=manually_corrected and res.source == "live",
            archive_sidecar=archive_sidecar,
            save_path=save_path,
            format_suffix=format_suffix,
        )
        # ONE call owns the whole sequence (WAV -> artifacts -> PDF, the
        # sidecar archive, the retention trim); the window only RENDERS the
        # receipt — it never re-derives what was written.
        receipt = write_take(res, stem, signal=archive_signal, options=options)
        if receipt.failed:
            if receipt.pdf_status in (PDF_MISSING_TOOL, PDF_FAILED):
                self._show_export_warning(ExportWarning("pdf", receipt.warning_detail("pdf")))
            else:
                detail = receipt.warning_detail("export")
                self.show_error(tr("err ui export failed").format(e=detail), timeout=8_000)
            return
        for warning in receipt.warnings:
            self._show_export_warning(warning)
        if receipt.pruned:
            status_bar(self).showMessage(
                tr("ui retention pruned").format(
                    n=len(receipt.pruned), stems=", ".join(receipt.pruned)
                ),
                8_000,
            )
        files = ", ".join(receipt.file_names())
        # the action acknowledges itself where the eye already is
        self.page_results.ack_export()
        status_bar(self).showMessage(tr("ui status exported").format(files=files), 10_000)
        self._refresh_exported_coherence()
        self._refresh_archive_comparison()
        # the take's WAV now exists on disk: its queued cross-check may
        # start — the controller's guards still hold (a running capture or
        # replay keeps it waiting); a file analysis's export pumps an empty
        # queue, the call is free
        self._pump_replay_queue()
        if receipt.saved_path is not None:
            status_bar(self).showMessage(
                tr("ui status saved file").format(path=receipt.saved_path), 10_000
            )

    def _ask_save_destination(self, request: SaveRequest) -> tuple[str, str] | None:
        """The ONE Qt adapter of the destination policy: the modal itself."""
        selected, selected_filter = QFileDialog.getSaveFileName(
            self,
            request.caption,
            str(request.suggested),
            request.qt_filter,
            initialFilter=request.default_filter,
        )
        if not selected:
            return None
        return selected, selected_filter

    def _choose_export_destination(self, res: AnalysisResult) -> ExportChoice | None:
        """One call to the policy; the window only supplies the take's facts."""
        return choose_export_destination(
            self._ask_save_destination,
            source=res.source,
            live_stem=(
                export_stem_prefix(res.source, self.take_ctl.export_stem())
                if res.source == "live"
                else None
            ),
        )

    def _show_export_warning(self, warning: ExportWarning) -> None:
        """Render one non-fatal export warning (the receipt carries values)."""
        if warning.kind == "wav":
            self.show_error(tr("err ui wav failed").format(e=warning.detail), timeout=8_000)
        elif warning.kind == "pdf":
            self.show_error(tr("err ui pdf").format(e=warning.detail), timeout=6_000)

    def _refresh_archive_comparison(self) -> None:
        """Publish whether the current live take has two readable archives."""
        readings = read_archived_readings(self.take_ctl.take_dir(), self.take_ctl.take_stem())
        self.page_results.set_archive_comparison_available(len(readings) >= 2)

    def on_open_archived_comparison(self) -> None:
        """Compare two immutable reading archives without touching the active result."""
        readings = read_archived_readings(self.take_ctl.take_dir(), self.take_ctl.take_stem())
        if len(readings) < 2:
            self.page_results.set_archive_comparison_available(False)
            return
        from ..core.reading_diff import compare_readings

        labels = tuple(_archive_label(reading) for reading in readings)
        self.page_results.show_archived_comparison(
            labels,
            lambda before, after: compare_readings(
                readings[before].result, readings[after].result
            ),
        )

    def _stage_live_export(self, res: AnalysisResult, stem: Path, manually_corrected: bool) -> bool:
        """Hand a live export to the controller; answer the sidecar decision.

        The controller owns the take's stem and the sidecar decision (ADR
        0010): a live export queues its cross-check replay here and gets back
        the stem to archive the live/final sidecar under. The pump at the END
        of `export_results` is the only replay starter — the WAV does not
        exist yet at this point, and a replay started now would find none.
        Returns True when the sidecar is due.
        """
        audit_block = getattr(res, "live_vs_final", None) or {}
        archive_stem = self.take_ctl.handle_export(
            {} if manually_corrected else audit_block,
            replay=not manually_corrected,
        )
        if manually_corrected:
            # the recorded audio no longer describes the edited notes: a
            # queued or running cross-check is taken back
            self.take_ctl.discard_replay(archive_stem or stem.name)
            worker = self._replay_worker
            if worker is not None and worker.isRunning():
                worker_stem = Path(worker.stem).name
                if self.take_ctl.discard_replay(worker_stem):
                    worker.stop()
        return bool(archive_stem)

    def _refresh_exported_coherence(self) -> None:
        """Refresh the session verdict from one evidence snapshot after export."""
        if self.result is None or self.result.source != "live":
            return
        try:
            snapshot = self._coherence_snapshot()
            if snapshot.sessions and snapshot.sessions[-1]["checked"] is not None:
                row = snapshot.sessions[-1]
                status_bar(self).showMessage(
                    tr("ui coherence session verdict").format(
                        suspects=agreed_count(
                            row["suspects"], "unit suspect one", "unit suspect many"
                        ),
                        checked=agreed_count(
                            row["checked"],
                            "unit audited note one",
                            "unit audited note many",
                        ),
                        takes=agreed_count(
                            row["takes"], "unit take one", "unit take many"
                        ),
                    ),
                    10_000,
                )
            self._announce_regression(snapshot)
        except Exception:
            pass  # best-effort advisory: the pump must never die on a snapshot

    def on_export_again(self) -> None:
        if self.result is None or self.workflow.phase is not WorkflowPhase.IDLE:
            return
        choice = self._choose_export_destination(self.result)
        if choice is None:
            return
        self.export_results(choice.path, choice.suffix)

    # ------------------------------------------------------------------
    # Live
    # ------------------------------------------------------------------
    @property
    def live(self) -> LiveRenderState:
        """The take's render facts, published as one object (ADR 0045)."""
        return self.live_session.state

    @live.setter
    def live(self, state: LiveRenderState) -> None:
        self.live_session.state = state

    def publish_live_reading(self, outcome: LiveOutcome) -> None:
        """Show a finished live reading and keep it for export.

        Stores the reading, its audio, a detached copy of it (the baseline
        manual edits are compared against) and the decoded cache, then
        prepares both sources for playback, opens the results page and names
        the take in the status line. A view that
        raises is reported in the banner: the reading stays the export
        source either way.
        """
        res = outcome.result
        self.result = res
        self.live.publish_reading(outcome)
        self.audio.clear()
        # export FIRST: presentation must not prevent the take's artifacts
        self.stop_playback()
        self._restage_sources()
        try:
            self.show_result(res, self.live.signal)
        except Exception as e:  # a broken view must not swallow the take
            self.show_error(str(e), timeout=8_000)
        # a reading without a tempo or a key names that absence rather than
        # raising inside the queued slot that applies it
        bpm = format_number(res.tempo.bpm, 0) if res.tempo is not None else "—"
        key = key_fact_text(res.key)
        status_bar(self).showMessage(
            tr("ui status live ready").format(
                bpm=bpm, key=key, count=note_count(len(res.notes))
            ),
            12_000,
        )

    def on_start_live(self) -> None:
        """Open a take: the session applies the gate and the capture."""
        self.live_session.start()

    # The live page's behavior lives in gui/live_page.py (LivePage): the
    # 50 ms tick, the note render, the pitch cloud, the silence watch and
    # the accuracy history. The page owns its timer and its handlers, so the
    # window keeps no `_on_live_*` delegation for them.
    def remember_calibration_pitch(self, hz: float) -> None:
        """One heard pitch, stamped for the hold rule (ADR 0040).

        Public because the live capture's pitch feed is one of the TWO feeds
        (the card's own capture is the other): the session may hand a live
        take's pitch to the same hold without reaching into the window.
        """
        self._calibration_hold.observe(hz, time.monotonic())

    def close_calibration(self) -> None:
        """Close the card and release its capture; safe when nothing is open.

        The live capture calls this before it opens its own microphone: two
        streams on one device is a failure, and the card's timer must stop
        with the capture it feeds.
        """
        if (
            self.page_home.calibration_open()
            or self._calibration_mic.running
            or self._calibration_timer.isActive()
        ):
            self.page_home.close_calibration_card()
            self._on_calibrate_toggled(False)

    def _on_calibrate_toggled(self, on: bool) -> None:
        """The card's open/close starts/stops the round collector AND its mic."""
        if on:
            self.page_home.start_calibration_card()
            self._calibration_hold.rearm()
            self._start_calibration_capture()
            self._calibration_timer.start()
        else:
            self._calibration_timer.stop()
            self._stop_calibration_capture()

    def _start_calibration_capture(self) -> None:
        """Open a microphone for the rounds when no take is capturing.

        The rounds read the pitch of a RUNNING capture: with none, the
        card sat on its prompt with zero input, and the user read it as a
        microphone the app cannot find (only the record action started the
        take's thread). A live take already running is REUSED — two
        streams on one device is the failure this avoids.
        """
        if self.live_session.thread is not None and self.live_session.thread.isRunning():
            return
        if self._calibration_mic.start():
            self.page_home.set_input_device_status(
                self._calibration_mic.device_name, self.input_device_fell_back
            )

    def _build_calibration_thread(self) -> LiveThread:
        """Build the card's capture and bind its two card-only signals.

        The session owns the lifecycle; this factory is the one place that
        knows the card needs the pitch feed and the real open mode.
        """
        thread = self.new_input_thread()
        thread.pitchFrame.connect(self._on_calibration_pitch)
        thread.captureOpened.connect(self._on_calibration_capture_opened)
        return thread

    def _stop_calibration_capture(self) -> None:
        """Drop the CARD's mic (the take's own thread is never touched)."""
        self._calibration_mic.stop()
        self._calibration_hold.rearm()
        self.page_home.set_calibration_driver_effects(False)

    def _on_calibration_pitch(self, t: float, hz: float) -> None:
        """The card's own capture: one of the two pitch feeds."""
        self.remember_calibration_pitch(hz)

    def _calibration_failed(self, msg: str, failure_key: str) -> None:
        """A microphone that never opened is SAID on the card.

        The session has already released the thread and handed the key it
        read before dropping it; no second read of a dead thread here.
        """
        self._calibration_hold.rearm()
        if self.page_home.calibration_open():
            self._calibration_timer.stop()
            self.page_home.set_calibration_driver_effects(False)
            self.page_home.set_calibration_error(msg, failure_key)

    def _calibration_feed_tick(self) -> None:
        """Feed the armed round a pitch only once the note has HELD.

        The card still sees what the capture hears, held or not; only a
        held pitch is evidence for the round. The hold rule keeps the seam
        frame of a note change from counting.
        """
        if not self.page_home.calibration_open():
            return
        now = time.monotonic()
        self.page_home.set_calibration_heard(self._calibration_hold.heard(now))
        hz = self._calibration_hold.held(now)
        if hz is None:
            return
        if self.page_home.feed_calibration(hz):
            self._calibration_hold.rearm()

    def _pump_replay_queue(self) -> None:
        """Start the next queued replay, ONLY when nothing competes for DSP.

        A replay's real-time DSP (the same `LiveCapture` -> YIN ->
        segmenter cost as a capture) competes with the LIVE capture's
        drain thread and with a file-analysis QThread when both run. The
        CONTROLLER owns the queue and the decision (its `pump_replay` reads
        the adapter's facts: capture timer, worker thread); this adapter only
        applies — start the named worker, re-pump from `on_stop_live`, from
        the replay's own `finished` signal and from the analysis thread's.
        """
        if replay_blocked(
            self.workflow.phase,
            signal_thread_running=self._signal_analysis_thread is not None,
        ):
            return
        # The workflow becomes IDLE when it ACCEPTS the completion, which can
        # be before the QThread has returned from run(). A replay started in
        # that window would compete with the analysis's DSP.
        if self.analyze_thread is not None and self.analyze_thread.isRunning():
            return
        capture_running = (
            self.live_session.thread is not None
            and self.live_session.thread.isRunning()
        )
        stem_name = self.take_ctl.pump_replay(
            capture_running=capture_running,
            timer_running=self.page_live.timer_active(),
            worker_running=(self._replay_worker is not None and self._replay_worker.isRunning()),
        )
        if not stem_name:
            return
        self._replay_worker = ReplayWorker(live_export_dir(stem_name) / stem_name)
        # the worker writes the sidecar from its own thread (the archive IS
        # the product); the GUI only echoes the verdict and chains the next
        self._replay_worker.done.connect(self.live_session.announce_replay_done)
        self._replay_worker.failed.connect(lambda msg: status_bar(self).showMessage(msg, 4_000))
        self._replay_worker.finished.connect(self._on_replay_worker_finished)
        self._replay_worker.start()

    def _on_replay_worker_finished(self) -> None:
        """One replay ended: tell the controller, then run or resume the queue."""
        self.take_ctl.replay_finished()
        pending = self._pending_analysis_path
        self._pending_analysis_path = None
        if pending is not None:
            # The wait is over: drop its line before the page takes over. The
            # stopped replay is no longer on the DSP, so the file analysis may
            # start; its own completion/failure re-pumps the queue.
            status_bar(self).clearMessage()
            self.start_analysis(pending)
        self._pump_replay_queue()

    def _finish_phrase_replacement(self, replacement_result, signal_bytes: bytes) -> None:
        """Splice the sung phrase, then rebuild evidence for the whole take."""
        context = self.workflow.replacement
        if context is None:
            return
        context = self.workflow.begin_splice_analysis(context.token)
        if context is None:
            return
        original = context.source
        original_signal = context.signal
        if original_signal is None:
            return
        first, last = context.first, context.last
        self.live.record_audio = context.record_audio
        self._apply_replacement_transition(self.workflow.replacement_transition())
        self.live.last_take_notes = []
        try:
            from ..core.edits import splice_phrase

            replacement_signal = np.frombuffer(signal_bytes, dtype=np.float32).copy()
            notes, merged_signal, delta = splice_phrase(
                original.notes,
                original_signal,
                replacement_result.notes,
                replacement_signal,
                first,
                last,
                original.sr,
                replacement_sr=replacement_result.sr,
            )
            phrase_window = (
                original.notes[first].start,
                original.notes[last].end + delta,
            )
        except Exception as error:
            self._apply_replacement_transition(
                self.workflow.fail_replacement(context.token), error=str(error)
            )
            return

        if not self.workflow.set_splice_window(context.token, phrase_window):
            self._apply_replacement_transition(self.workflow.fail_replacement(context.token))
            return
        self.result = original
        self.live.signal = original_signal
        self.take_ctl.set_signal(original_signal.tobytes())
        self._restage_sources()
        self.show_result(original, original_signal)
        self._apply_replacement_transition(self.workflow.replacement_transition())
        self._clear_reading_diff()
        worker = SignalAnalysisThread(merged_signal, original.sr, source="live")
        self._signal_analysis_thread = worker
        token = context.token
        worker.finishedOk.connect(
            lambda result, signal, token=token, current=worker: self._on_replacement_analysis_done(
                result, signal, token, current
            )
        )
        worker.failed.connect(
            lambda error, token=token, current=worker: self._on_replacement_analysis_failed(
                error, token, current
            )
        )
        worker.finished.connect(
            lambda current=worker: self._on_replacement_thread_finished(current)
        )
        worker.start()

    def _on_replacement_thread_finished(self, worker: SignalAnalysisThread) -> None:
        """Release a completed worker without clearing a newer worker reference."""
        if self._signal_analysis_thread is worker:
            self._signal_analysis_thread = None

    def _on_replacement_analysis_done(
        self,
        result: AnalysisResult,
        signal: np.ndarray,
        token: int | None = None,
        worker: SignalAnalysisThread | None = None,
    ) -> None:
        """Publish the spliced take and hand the decision to the singer.

        The splice is NOT applied yet: the views show the spliced take and
        the singer auditions it (the phrase clip, or the whole take with
        the play buttons), then keeps it — the splice becomes an undoable
        edit — or cancels it — the take returns to what it was.
        """
        transition = (
            self.workflow.accept_current(token, WorkflowPhase.SPLICE_ANALYSIS)
            if token is not None
            else None
        )
        if transition is None or transition.replacement is None:
            return
        if worker is not None and self._signal_analysis_thread is worker:
            self._signal_analysis_thread = None
        result.source = transition.replacement.source.source
        invalidate_breakdown(result)
        self.live.last_take_notes = []
        self.stop_playback()
        self.result = result
        spliced = np.asarray(signal, dtype=np.float32)
        self.live.signal = spliced
        self.take_ctl.set_signal(spliced.tobytes())
        self.cache_signal(result.source, spliced)

        self._restage_sources()
        self.show_result(result, self.live.signal)
        self._apply_replacement_transition(transition)
        status_bar(self).showMessage(tr("ui replacement pending"), 8_000)
        # Nothing is exported and no stale pre-decision replay may run
        # before the singer keeps or cancels the splice.

    def _on_accept_replacement(self) -> None:
        """Keep the spliced take: the decision becomes an undoable edit."""
        transition = self.workflow.resolve_replacement(accept=True)
        if transition is None or transition.resolution is None or self.result is None:
            return
        self._apply_replacement_transition(transition)

    def _on_cancel_replacement(self) -> None:
        """Refuse the splice: the take returns to what it was."""
        transition = self.workflow.resolve_replacement(accept=False)
        if transition is None or transition.resolution is None:
            return
        self._apply_replacement_transition(transition, status_key="ui replacement cancelled")

    def _abandon_pending_replacement(self) -> None:
        """Decide then apply an unaccepted splice (the live start path)."""
        self._apply_abandoned_replacement(self.workflow.abandon_replacement())

    def _apply_abandoned_replacement(self, transition: WorkflowTransition | None) -> None:
        """Apply an ALREADY decided abandonment to the page and live state.

        This never calls `abandon_replacement` itself: a file start receives
        the resolution from the same workflow call that accepted the new run,
        so applying it twice would lose the transition.
        """
        self._apply_replacement_transition(transition)

    def _apply_replacement_transition(
        self,
        transition: WorkflowTransition | None,
        *,
        error: str | None = None,
        status_key: str | None = None,
    ) -> None:
        """The ONE place a replacement transition reaches the pages and take.

        `transition.replacement_view` drives all four page facts in one order;
        a resolution then accepts the splice into history, restores the saved
        take, or abandons it without showing it again.
        """
        if transition is None:
            return
        view = transition.replacement_view
        if view is not None:
            self.page_results.set_replacement_active(view.active)
            self.page_results.set_replacement_pending(view.pending)
            self.page_results.set_replacement_analyzing(view.analyzing)
            self.page_live.set_replacement_mode(view.live_mode)
        resolution = transition.resolution
        if resolution is None:
            return
        replacement = resolution.replacement
        self.live.record_audio = replacement.record_audio
        if resolution.record_history:
            self.edits.record(replacement.before)
            if self.result is not None:
                self.result.manual_pitch_corrections = True
            if self.live.automatic_result is None:
                before = replacement.before.result
                automatic_result = copy.copy(before)
                automatic_result.notes = [copy.copy(note) for note in before.notes]
                automatic_result.manual_pitch_corrections = False
                self.live.automatic_result = automatic_result
            if self.live.automatic_signal is None and replacement.before.signal is not None:
                self.live.automatic_signal = np.asarray(
                    replacement.before.signal, dtype=np.float32
                ).copy()
            self._sync_edit_history()
            if self.result is not None:
                status_bar(self).showMessage(
                    tr("ui replacement accepted").format(count=note_count(len(self.result.notes))),
                    8_000,
                )
            self._pump_replay_queue()
            return
        if resolution.show_restored_state:
            self._apply_edit_state(replacement.before)
            self._sync_edit_history()
            if error is not None:
                self.show_error(tr("err replacement failed").format(e=error), timeout=8_000)
            if status_key is not None:
                status_bar(self).showMessage(tr(status_key), 6_000)
            self._pump_replay_queue()
            return
        self._apply_edit_state(replacement.before, show=False)

    def on_audition_replacement(self) -> None:
        """Play the re-sung phrase, as the spliced take will sound there."""
        replacement = self.workflow.replacement
        signal = self.live.signal
        if (
            replacement is None
            or replacement.phrase_window is None
            or signal is None
            or self.result is None
        ):
            return
        phrase_start, phrase_end = replacement.phrase_window
        sr = self.result.sr
        lo = max(0, int(round(phrase_start * sr)))
        hi = min(len(signal), int(round(phrase_end * sr)))
        if hi <= lo:
            return
        self._submit_audition(
            AuditionRequest(
                kind="phrase_replacement",
                identity=("phrase_replacement", phrase_start, phrase_end),
                clips=(np.asarray(signal[lo:hi], dtype=np.float32),),
                mode="voice",
            ),
            show=lambda: None,  # a phrase audition has no readout
        )
        self._sync_play_buttons()  # the button state follows the sounding clip

    def _submit_audition(self, request: AuditionRequest, *, show) -> bool:
        """Submit-then-apply: the window resolved the clip, the controller
        decides EVERYTHING — identity, toggle, replace, silence on a failed
        start — and the returned facts name the readout to clear. The
        window never pre-checks the active identity and never pre-stops:
        the Space toggle-off IS the controller's decision on a repeated
        same-identity submit (the approved spec puts the toggle behind this
        one entry). `show` renders this kind's page readout only while the
        audition stayed active; a toggle-off or a failed start leaves no
        timer running — the observer only watches a sounding clip. The
        sounding clip is replaced by the adapter's own stage/play: no
        separate cancel is needed for a REPLACE.
        """
        transition = self.auditions.start(request)
        self._apply_audition_transition(transition)
        if transition.active is not None:
            show()
            self._play_timer.start()
        else:
            # toggle-off, failure, or an idle controller: nothing to observe
            self._play_timer.stop()
        self._sync_play_buttons()  # the button state follows the sounding clip
        return transition.active is not None

    def _apply_audition_transition(self, transition) -> None:
        """The ONE place the controller's facts reach the pages: the kind
        names the readout to clear; the other kinds have none."""
        if transition.previous_kind == "note":
            self.page_results.stop_note_audition()
        elif transition.previous_kind == "live_note":
            self.page_live.stop_note_audition()

    def on_audition_note(self, index: int) -> None:
        """Play or stop ONE note's own segment (Space on table or roll).

        The clip is the take's CURRENT audio sliced between that note's
        onset and offset — the singer hears the capture before deleting it.
        A file take reads its cached signal, a live one its take signal.
        The controller owns identity: the same note's second Space toggles
        off, a different note replaces (its readout is the orphan cleared).
        """
        result = self.result
        signal = self._voice_signal()
        if result is None or signal is None:
            return
        if not 0 <= index < len(result.notes):
            return
        note = result.notes[index]
        sr = result.sr
        lo = max(0, int(round(note.start * sr)))
        hi = min(len(signal), int(round(note.end * sr)))
        if hi <= lo:
            return
        self._submit_audition(
            AuditionRequest(
                kind="note",
                identity=("result", index),
                clips=(np.asarray(signal[lo:hi], dtype=np.float32),),
                mode="voice",
            ),
            show=lambda: self.page_results.show_note_audition(index, note.midi, len(result.notes)),
        )

    # ------------------------------------------------------------------
    # the moved note's before/after audition (the drag's companion)
    # ------------------------------------------------------------------
    def _rendered_note(self, note) -> np.ndarray:
        """One note as the piano renders it (the take's own engine)."""
        from ..core.playback import render_notes

        return render_notes([note], sr=audio_io.SR, gain=self._piano_gain())

    def _start_move_audition(self, before, after) -> None:
        """Play the old note then the moved one, one clip each.

        The window prepares the two rendered clips; the controller owns the
        sequence (the 33 ms tick's completion starts the second clip) and
        every other start or stop cancels it — one owner of what sounds.
        """
        self._submit_audition(
            AuditionRequest(
                kind="drag",
                identity=("drag", after.start, after.midi),
                clips=(self._rendered_note(before), self._rendered_note(after)),
                mode="piano",
            ),
            show=lambda: None,  # the drag comparison has no readout
        )

    def on_audition_live_note(self, index: int) -> None:
        """Play or stop ONE CAPTURED note's segment (Space on the live roll).

        The frozen roll holds the take's captured reading
        (`_last_take_live_notes`), not the final analysis, so the clip is
        cut from that note's own onset/offset on the take's signal — the
        singer hears what the capture wrote before deciding to edit it. A
        second Space on the same note stops it; the readout lives on the
        live page, the page the review is shown on.
        """
        signal = self.live.signal
        notes = self.live.last_take_notes
        if signal is None or not notes or not 0 <= index < len(notes):
            return
        note = notes[index]
        sr = audio_io.SR
        lo = max(0, int(round(note.start * sr)))
        hi = min(len(signal), int(round(note.end * sr)))
        if hi <= lo:
            return
        self._submit_audition(
            AuditionRequest(
                kind="live_note",
                identity=("captured", index),
                clips=(np.asarray(signal[lo:hi], dtype=np.float32),),
                mode="voice",
            ),
            show=lambda: self.page_live.show_note_audition(index, note.midi, len(notes)),
        )

    def on_audition_original(self) -> bool:
        """Play the selected phrase's ORIGINAL audio, before re-singing it.

        The clip is cut from the take's CURRENT signal (the live take's, or
        a file's cached audio) between the first selected note's onset and
        the last one's offset — the same span a replacement would splice,
        so the singer can compare the two auditions like for like.
        """
        signal = self._voice_signal()
        if signal is None or self.result is None:
            return False
        indices = self.page_results.selected_note_indices()
        if not indices:
            return False
        notes = self.result.notes
        if indices[-1] >= len(notes):
            return False
        sr = self.result.sr
        lo = max(0, int(round(notes[indices[0]].start * sr)))
        hi = min(len(signal), int(round(notes[indices[-1]].end * sr)))
        if hi <= lo:
            return False
        return self._submit_audition(
            AuditionRequest(
                kind="phrase_original",
                identity=("phrase_original", indices[0], indices[-1]),
                clips=(np.asarray(signal[lo:hi], dtype=np.float32),),
                mode="voice",
            ),
            show=lambda: None,  # a phrase audition has no readout
        )

    def _edit_snapshot(self, action: str = "correction") -> EditState | None:
        """The whole current take state (the edit history's before/after unit).

        `action` names the edit that is ABOUT to overwrite this state — it
        only feeds the history's timeline labels.
        """
        res = self.result
        if res is None:
            return None
        signal = self.audio.displayed(res, self.live)
        return snapshot_state(res, signal, self.live.last_take_notes, action=action)

    def _sync_edit_history(self) -> None:
        """Push the history's branches and whole timeline to the results page."""
        res = self.result
        current = self._edit_snapshot() if res is not None else None
        if current is not None:
            self.page_results.set_edit_states(self.edits.entries(current))
        self.page_results.set_edit_history_state(
            self.edits.can_undo, self.edits.can_redo
        )

    def _edit_jumps_allowed(self) -> bool:
        """The shared guard for every note edit and every history move.

        Deleting, undoing, redoing and the state dropdown all answer NO at
        the same moments: no take, a splice awaiting its verdict, another
        page, a capture re-singing the phrase, or a splice re-analyzing.
        One owner of the rule, so the dropdown can never reach a state
        undo would refuse and Del can never fire where an edit cannot.
        """
        if self.result is None or self.workflow.phase is not WorkflowPhase.IDLE:
            return False
        # the shortcut is window-wide: it only acts where the edits live
        if self.stack.currentWidget() is not self.page_results:
            return False
        if self._signal_analysis_thread is not None:
            return False  # a capture or full reanalysis is in progress
        return True

    def _move_through_history(self, steps: int) -> None:
        """Apply `steps` undo (+) or redo (-) moves as ONE view restoration.

        The core move carries the acknowledgement key as data; this adapter
        only applies the state and renders that key on the status bar.
        """
        current = self._edit_snapshot()
        if current is None:
            return
        move = self.edits.walk(current, steps)
        if move is None:
            return
        self._apply_history_move(move)

    def _apply_history_move(self, move: EditMove) -> None:
        """Land one core move: swap its state in, refresh the timeline
        browser, acknowledge it — the ONE route for every edit move."""
        self._apply_edit_state(move.state)
        self._sync_edit_history()
        self._ack_edit(move.acknowledgement_key)

    def _ack_edit(self, key: str, **fields) -> None:
        """Announce one note edit (undo, redo, jump, deletion, correction).

        ONE route for every acknowledgement, so the wording, the timeout and
        the status bar itself live in one place: the handlers pass the i18n
        key and the fields it formats, never a message string.
        """
        status_bar(self).showMessage(tr(key).format(**fields), 6_000)

    def _publish_note_edit(
        self,
        intent: NoteEditIntent,
        *,
        acknowledgement_key: str,
        **acknowledgement_fields,
    ) -> EditOutcome:
        """Commit one direct edit, then publish its result to every GUI reader.

        The core transaction can fail while validating the intent or rebuilding
        derived facts. Keep every presentation change after it returns so a
        rejected candidate cannot clear the reading diff or disturb playback.
        """
        result = self.result
        if result is None:
            raise RuntimeError("there is no current result to edit")

        outcome = apply_note_edit(
            result,
            self.edits,
            signal=self._current_analysis_signal(),
            live_notes=self.live.last_take_notes,
            intent=intent,
        )
        self._clear_reading_diff()
        self.stop_playback()
        self.result = outcome.result
        self._restage_sources()
        self.show_result(outcome.result)
        self._sync_edit_history()
        self._ack_edit(acknowledgement_key, **acknowledgement_fields)
        return outcome

    def on_undo_edit(self) -> None:
        """Restore the take as it was before the last applied note edit."""
        if not self._edit_jumps_allowed():
            return
        self._move_through_history(1)

    def on_redo_edit(self) -> None:
        """Reapply the last undone note edit."""
        if not self._edit_jumps_allowed():
            return
        self._move_through_history(-1)

    def on_jump_edit_state(self, row_index: int) -> None:
        """Restore a state chosen in the results page's dropdown."""
        if not self._edit_jumps_allowed():
            return
        current = self._edit_snapshot()
        if current is None:
            return
        move = self.edits.jump(current, row_index)
        if move is None:
            return
        self._apply_history_move(move)

    def _apply_edit_state(self, state: EditState, *, show: bool = True) -> None:
        """Swap one whole-take state in (an undo, a redo, a cancelled splice)."""
        res = state.result
        # a restored state IS another reading: the diff it described is gone
        self._clear_reading_diff()
        self.stop_playback()
        self.result = res
        self.audio.clear()
        if res.source == "live":
            self.live.signal = (
                np.asarray(state.signal, dtype=np.float32) if state.signal is not None else None
            )
            if self.live.signal is not None:
                # the take's exportable audio follows the restored state
                self.take_ctl.set_signal(self.live.signal.tobytes())
        else:
            self.live.signal = None  # a file view must never show a live take
            if state.signal is not None:
                self.audio.cache_file(res.source, np.asarray(state.signal, dtype=np.float32))
        self.live.last_take_notes = list(state.live_notes)
        self._restage_sources()
        if show:
            self.show_result(res, state.signal)

    def _on_replacement_analysis_failed(
        self,
        error: str,
        token: int | None = None,
        worker: SignalAnalysisThread | None = None,
    ) -> None:
        """Restore the original take only for the current failed analysis."""
        transition = self.workflow.fail_replacement(token) if token is not None else None
        if transition is None or transition.replacement is None:
            return
        if worker is not None and self._signal_analysis_thread is worker:
            self._signal_analysis_thread = None
        self._apply_replacement_transition(transition, error=error)

    def on_correct_note(self, index: int, midi: int) -> None:
        """Correct one selected note and publish its committed take state."""
        result = self.result
        if result is None:
            return
        try:
            self._publish_note_edit(
                CorrectPitchIntent(index=index, midi=midi),
                acknowledgement_key="ui status note corrected",
                note=note_display_pair(midi),
            )
        except Exception as error:
            self.show_error(tr("err note correction failed").format(e=error), timeout=8_000)

    def on_note_moved(self, index: int, start_s: float, end_s: float, midi: int) -> None:
        """One dragged bar lands as ONE recorded edit (the roll's drag).

        The roll clamps the preview to the same bounds the core enforces,
        so a release that reaches here is already legal; the guard still
        answers NO where no edit may happen (another page, a splice, a
        re-singing capture) and the bar simply snaps back.
        """
        current = self.result
        if current is None or not self._edit_jumps_allowed():
            return
        try:
            outcome = self._publish_note_edit(
                MoveNoteIntent(index=index, start_s=start_s, end_s=end_s, midi=midi),
                acknowledgement_key="ui status note moved",
                note=note_display_pair(midi),
            )
            result = outcome.result
            # the drag's companion, LAST so the player rebuild above cannot
            # kill it: the OLD note, then the moved one — read from the
            # snapshot the edit records, so an undo-then-replay answers
            # exactly what the release played
            before_notes = outcome.before.result.notes
            if index < len(before_notes):
                self._start_move_audition(before_notes[index], result.notes[index])
        except Exception as error:
            self.show_error(tr("err note move failed").format(e=error), timeout=8_000)

    def on_delete_selection(self) -> None:
        """Delete the selected notes as ONE undoable edit (the Del key).

        No selection stays silent — Del belongs to other widgets too. The
        shared edit transaction records one whole before-state, so one undo
        restores every deleted note at once; a deletion that would empty the
        take is refused by the core and announced without changing history.
        """
        result = self.result
        if result is None or not self._edit_jumps_allowed():
            return
        indices = self.page_results.selected_note_indices()
        if not indices:
            return
        try:
            deleted = len(indices)
            self._publish_note_edit(
                DeleteNotesIntent(indices=tuple(indices)),
                acknowledgement_key=(
                    "ui status notes deleted one"
                    if deleted == 1
                    else "ui status notes deleted"
                ),
                n=deleted,
            )
        except Exception as error:
            self.show_error(tr("err note deletion failed").format(e=error), timeout=8_000)

    def on_start_phrase_replacement(self) -> None:
        """Start a live capture that replaces the selected contiguous notes."""
        result = self.result
        signal = self._voice_signal()
        indices = self.page_results.selected_note_indices()
        if result is None or result.source != "live" or signal is None:
            self.show_error(tr("err replacement live only"), timeout=6_000)
            return
        if not indices or indices != list(range(indices[0], indices[-1] + 1)):
            self.show_error(tr("err replacement selection"), timeout=6_000)
            return
        state = snapshot_state(result, signal, self.live.last_take_notes, action="replacement")
        replacement = self.workflow.begin_replacement(
            state, indices[0], indices[-1], self.live.record_audio
        )
        if replacement is None:
            return
        try:
            self.on_start_live()
        except Exception as error:
            self._cancel_phrase_replacement(str(error))
            return
        self.live.record_audio = replacement.record_audio
        self._apply_replacement_transition(self.workflow.replacement_transition())
        self.page_live.announce(tr("ui replacement prompt"))

    def on_finish_phrase_replacement(self) -> None:
        """Stop singing the replacement; the live finalizer handles its audio."""
        if self.workflow.phase is not WorkflowPhase.REPLACEMENT_CAPTURE:
            return
        self.on_stop_live()

    def on_audition_key(self, midi: int) -> None:
        """Play one short piano tone for a chosen key.

        The finder's click and the results page's pitch preview share this
        ONE tone: choosing a key must be heard before it is committed.
        Another choice or leaving stops the previous tone (the controller
        replaces it — a repeated click restarts, it never toggles off).
        """
        if midi <= 0:
            return
        from ..core.notes import Note
        from ..core.playback import render_notes

        tone = Note(0.0, 0.85, int(midi), 0.95, strength=0.8)
        self._submit_audition(
            AuditionRequest(
                kind="key",
                identity=int(midi),
                clips=(render_notes([tone], sr=audio_io.SR, gain=0.8),),
                mode="piano",
            ),
            show=lambda: None,  # a key tone has no readout
        )

    def cache_signal(self, source: str, samples: np.ndarray) -> None:
        """Remember the samples a source's waveform shows."""
        self.audio.cache_file(source, samples)


    def show_result(self, res, signal: np.ndarray | None = None) -> None:
        """Show a fresh result on the results page (file or live take)."""
        self.stack.setCurrentWidget(self.page_results)
        self.page_results.set_result(res, self.audio.displayed(res, self.live, signal))
        self._refresh_archive_comparison()

    def on_stop_live(self) -> None:
        """End the take: the session hands its facts over."""
        self.live_session.stop_take()

    def _cancel_phrase_replacement(self, error: str) -> None:
        """Restore the original take when replacement capture cannot finish."""
        context = self.workflow.replacement
        transition = self.workflow.fail_replacement(context.token) if context else None
        if transition is None or transition.replacement is None:
            return
        self._apply_replacement_transition(transition, error=error)

    def _announce_regression(self, snapshot=None) -> None:
        """Warn when the real-time health DEGRADED against the previous week.

        The journal was just refreshed with this take's audit: `regression_report`
        compares the last two weeks' contour rates (the ONE threshold,
        `coherence.REGRESSION_DELTA`); the banner shows the measured points,
        never a judgment. Silent when healthy, when the data is missing, or
        when a lone take cannot back the comparison.
        """
        snapshot = snapshot or self._coherence_snapshot()
        reg = snapshot.regression
        if reg is None:
            return
        self.show_error(
            tr("ui regression warning").format(
                delta=reg["delta_points"],
                last=reg["last_rate"] * 100,
                prev=reg["prev_rate"] * 100,
            ),
            timeout=12_000,
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's own name
        """Stop the background replay before the window dies.

        A replay costs the take's duration (real-time delivery): closing
        the app must break its wait loop (`stop()`), never join a running
        capture for the whole take again — and never leave a worker thread
        keeping the process alive after the window is gone. A file request
        waiting for that replay is cancelled HERE, before `stop()` can make
        its `finished` slot start pYIN on a window that is already closing.
        """
        self._pending_analysis_path = None
        worker = self._replay_worker
        if worker is not None:
            worker.stop()
            worker.wait(2_000)
        full_reanalysis = self._full_reanalysis_thread
        if full_reanalysis is not None and full_reanalysis.isRunning():
            # pYIN has no cancellation seam: finish before Qt destroys the
            # receiver, otherwise a still-running QThread outlives the window.
            full_reanalysis.wait()
        live = self.live_session.thread
        if live is not None and live.isRunning():
            live.stop()
            live.wait(2_000)  # the drain is bounded; the app is quitting anyway
        self._calibration_mic.stop()
        self.take_ctl.close()  # the session's queue dies with the window
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Metronome (optional): a steady click to practice regularity
    # ------------------------------------------------------------------
    def on_metronome_toggled(self, on: bool) -> None:
        """Start/stop the click; the spin box follows the same state."""
        self.page_live.set_bpm_enabled(on)
        if on:
            self.page_live.start_clicker()
            # the take's live grid (published by LiveTake) seeds the tempo
            bpm = self.live.grid.bpm
            if bpm and bpm != 120.0:
                self.page_live.set_bpm_silently(bpm)
            self.metronome = Metronome(self.page_live.bpm(), scheduler=qt_scheduler())
            self.metronome.on_beat = self._on_metronome_beat
            self.metronome.start()
        else:
            if self.metronome is not None:
                self.metronome.stop()
                self.metronome = None
            self.page_live.stop_clicker()
            self.page_live.show_beat("")

    def on_metronome_bpm_changed(self, bpm: int) -> None:
        """A tempo change applies immediately, without restarting the count."""
        if self.metronome is not None:
            self.metronome.bpm = bpm

    def _follow_detected_bpm(self, bpm: float) -> None:
        """The metronome tracks the take's detected tempo as it refines.

        The spin box stays the user's override: it is updated silently, so
        the user can still drag it away and be heard.
        """
        self.page_live.set_bpm_silently(bpm)
        if self.metronome is not None:
            self.metronome.bpm = bpm

    def _on_metronome_beat(self, beat: int, accent: bool) -> None:
        self.page_live.play_beat_click(accent)
        self.page_live.show_beat(tr("ui beat count").format(beat=beat))

    # ------------------------------------------------------------------
    # Note finder: "which note is this?" on a piano keyboard, nothing else.
    # The page is a Page module (gui/finder_page.py): it owns its widgets,
    # its state (session + thread) and its behavior. The window keeps the
    # public method names the home button and the tests use — thin
    # delegations, no finder logic left here.
    # ------------------------------------------------------------------
    def _read_input_device_key(self) -> str | None:
        """Load the device preference without making startup depend on it."""
        try:
            value = json.loads(INPUT_DEVICE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return value if isinstance(value, str) else None

    def _write_input_device_key(self, key: str | None) -> None:
        """Persist the user's selection best-effort."""
        try:
            if key is None:
                INPUT_DEVICE_FILE.unlink(missing_ok=True)
            else:
                INPUT_DEVICE_FILE.write_text(json.dumps(key), encoding="utf-8")
        except OSError:
            pass

    def _input_device_choices(self) -> list[tuple[str, str]]:
        return [(device.key, device.label) for device in audio_io.input_devices()]

    def _on_input_device_changed(self, key: str | None) -> None:
        """Keep the shared selection on the window and apply it next capture."""
        self._selected_input_key = key
        self._write_input_device_key(key)
        self._refresh_input_device_status()

    def _resolve_input_device(self) -> audio_io.ResolvedInputDevice:
        return audio_io.resolve_input_device(self._selected_input_key)

    def new_input_thread(self) -> LiveThread:
        """Resolve this capture's endpoint, announce a fallback, build its thread.

        A saved endpoint the system no longer offers falls back to the default
        and names it in the status line for 8 s. The thread asks for a raw
        (exclusive) open when the endpoint's effects chain would otherwise
        rewrite what the capture hears.
        """
        resolved = self._resolve_input_device()
        self._active_input_label = resolved.name
        self.input_device_fell_back = resolved.fell_back
        if resolved.fell_back:
            status_bar(self).showMessage(
                tr("ui input device missing").format(device=resolved.name), 8_000
            )
        return LiveThread(
            device=resolved.index,
            device_name=resolved.name,
            exclusive=driver_fx.driver_effects_active(resolved.name),
        )

    def _refresh_input_device_status(self) -> None:
        resolved = self._resolve_input_device()
        self._active_input_label = resolved.name
        self.input_device_fell_back = resolved.fell_back
        self.page_home.set_input_device_status(resolved.name, resolved.fell_back)

    def _new_finder_input_thread(self) -> LiveThread:
        """Build the finder capture and label its actually resolved device."""
        thread = self.new_input_thread()
        self.page_finder.set_input_device_status(thread.device_name, self.input_device_fell_back)
        thread.captureOpened.connect(self._on_finder_capture_opened)
        return thread

    def _on_calibration_capture_opened(self, raw: bool) -> None:
        """The card's own capture: name its endpoint's chain only if it applied."""
        thread = self._calibration_mic.thread
        name = thread.device_name if thread is not None else ""
        self.page_home.set_calibration_driver_effects(
            not raw and driver_fx.driver_effects_active(name)
        )

    def _on_finder_capture_opened(self, raw: bool) -> None:
        """The finder's capture: a raw open already bypassed the chain."""
        name = self.page_finder.capture_endpoint_name()
        self.page_finder.set_driver_effects(not raw and driver_fx.driver_effects_active(name))

    def on_open_finder(self) -> None:
        self.stack.setCurrentWidget(self.page_finder)
        self.page_finder.open()

    def on_close_finder(self) -> None:
        self.page_finder.leave()

    def _set_finder_note(self, midi_float, light: bool = True) -> None:
        self.page_finder.set_note(midi_float, light)

    def _expected_midi(self, t: float) -> int | None:
        if self.result is None:
            return None
        for note in self.result.notes:
            if note.start <= t < note.end:
                return note.midi
        return None

    # ------------------------------------------------------------------
    # Drag & drop
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        urls = mime.urls() if mime is not None else []
        if urls and any(u.toLocalFile().lower().endswith(AUDIO_EXTS) for u in urls):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        for url in (mime.urls() if mime is not None else []):
            path = url.toLocalFile()
            if path.lower().endswith(AUDIO_EXTS):
                self.start_analysis(path)
                break


def run_gui() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Voix → MIDI")
    win = MainWindow()
    app.setStyleSheet(widgets.theme_stylesheet())
    win.show()
    _install_console_quit(app, win)
    sys.exit(app.exec())


def _install_console_quit(app: QApplication, win: MainWindow) -> None:
    """Ctrl+C at the launching console closes the window instead of raising
    KeyboardInterrupt.

    A KeyboardInterrupt raised inside a Qt slot is left unhandled and PyQt
    aborts the whole process; the handler below runs between bytecode
    instructions on the GUI thread, so routing it through the window's own
    `close()` (closeEvent stops the workers) quits the session cleanly.
    """

    def _quit_on_sigint(signum: int, _frame: object) -> None:
        if signum == signal.SIGINT:
            win.close()

    signal.signal(signal.SIGINT, _quit_on_sigint)

"""The live page: widgets AND behavior, one owner.

A Page module, ADR-0010-shaped — the full shape now: this module builds
the live page's widgets (the roll, the staff, the indicator, the
metronome row, the recording box…) AND owns the behavior that drives
them. The window composes the page and keeps the `win.<widget>` faces
as properties over the page's attributes, so the 60+ external readers
(the tests, the smoke script) read the same objects at the same paths
without knowing who built them.

What lives here (was the window's live cluster):
- the widget build: the singing view (monitor + the roll that follows
  the voice) and its details disclosure;
- the 50 ms `_timer` — the ONE writer of the live render (`on_tick`:
  roll, staff, preview, cursor, pitch cloud, status);
- the note tick (`on_note`: indicator, instantaneous cents, accuracy
  history, key color by expected-vs-sung);
- the pitch cloud (`on_pitch`: the scrolling window's buffers);
- the silence watch (`watch_silence`, the 2 s advisory);
- the per-note accuracy line + plot (`refresh_accuracy`).

The state (buffers, clock, silence watch) lives on the take's
`LiveRenderState` — swapped WHOLESALE by `on_start_live`, so a stale
value from the previous take is structurally impossible. The page reads
it through one injected getter; the window publishes the same state as
`win.live`, and the cloud's plot item is the page's own.

The mic is faked in tests at the `sounddevice.InputStream` level; the
thread is injected as a zero-arg factory and the page never imports the
audio stack.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, ClassVar

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.accuracy import AccuracyHistory
from ..core.i18n import format_number, note_count, note_display_pair, tr
from ..core.intonation import LiveIntonation
from ..core.liveseg import LiveNote
from ..core.music import on_piano
from . import widgets
from .clicks import ClickPlayer
from .display_stabilizer import DisplayStabilizer
from .keyboard import PianoView
from .live_take_facts import LowLevelWatch, SilenceWatch, live_frame
from .meters import AccuracyPlot, LevelMeter, LiveIndicator
from .retheme import retheme_tree
from .roll import PianoRoll
from .staff import StaffView
from .widgets import (
    MISMATCH_COLOR,
    action_button_style,
    cents_deviation,
    intonation_lines,
    page_scroll,
    render_driver_effects,
    render_note_audition,
    tuning_color,
)


def clock(t: float) -> str:
    """mm:ss, the live status clock (moved with its only readers)."""
    minutes, seconds = divmod(int(t), 60)
    return f"{minutes:02d}:{seconds:02d}"


if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMainWindow

    from .live_capture import LiveThread
    from .live_take_facts import LiveRenderState


class LivePage(QWidget):
    """The live page: its widgets (built here) and its behavior (the tick)."""

    SURFACE: ClassVar[frozenset[str]] = frozenset(
        {
            "announce",
            "begin_take_render",
            "bind_accuracy_seek",
            "bpm",
            "clear_preview",
            "end_take_render",
            "enter_review",
            "exit_review",
            "on_block",
            "on_failed",
            "on_live_note_closed",
            "on_note",
            "on_pitch",
            "play_beat_click",
            "record_audio_checked",
            "refresh_accuracy",
            "refresh_expected",
            "refresh_theme",
            "reset_accuracy",
            "retranslate",
            "review_active",
            "set_bpm_enabled",
            "set_bpm_silently",
            "set_comparison_notes",
            "set_comparison_visible",
            "set_cursor",
            "set_driver_effects",
            "set_input_device_status",
            "set_input_state",
            "set_replacement_mode",
            "show_beat",
            "show_note_audition",
            "start_clicker",
            "start_timer",
            "stop_clicker",
            "stop_note_audition",
            "stop_timer",
            "timer_active",
        }
    )

    def __init__(
        self,
        window: "QMainWindow",
        state_getter: Callable[[], "LiveRenderState"],
        thread_getter: Callable[[], "LiveThread | None"],
        on_stop: Callable[[], None],
        toggle_metronome: Callable[[bool], None],
        metronome_bpm_changed: Callable[[int], None],
        expected_note: Callable[[float], "int | None"],
        silence_message: Callable[[str], None],
        error_message: Callable[[str], None],
        gate_rms: Callable[[], float],
        on_review_back: Callable[[], None],
        audition_note: Callable[[int], None],
        stop_audition: Callable[[], None],
        go_home: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._win = window
        self._state = state_getter
        self._thread = thread_getter
        self._on_stop = on_stop
        self._toggle_metronome = toggle_metronome
        self._metronome_bpm_changed = metronome_bpm_changed
        self._expected_note = expected_note
        self._silence_message = silence_message
        # a failure is not an advisory: the silence line passes in 2.5 s, the
        # sentence that says what to DO must stay where the eye finds it
        self._error_message = error_message
        self._gate_rms = gate_rms
        self._on_review_back = on_review_back
        self._audition_note = audition_note
        self._stop_audition = stop_audition
        self._go_home = go_home if go_home is not None else (lambda: None)
        self._replacement_mode = False
        self._reviewing = False
        self._details_expanded = False
        self._input_device_name = ""
        self._input_device_fell_back = False
        self._driver_effects = False
        # the captured roll's audition readout: the note the singer is
        # hearing and the stop action that ends it (results-page pattern)
        self._note_audition: tuple[int, int, int] | None = None
        self._comparison_notes: tuple[list, set[int]] | None = None
        self._comparison_visible = True
        # the pitch cloud is DRAWN here: the item belongs to the page, the
        # frames belong to the take's state (`push_pitch`)
        self._pitch_curve = None
        # the accuracy history is the PAGE's domain state (it is the only
        # writer, note by note) — the window consumes it for the archive
        self.accuracy = AccuracyHistory()
        # the take-so-far intonation feedback (share of in-tune notes +
        # the cumulative lean): fed at `note_closed`, read in the render
        # tick — one core owner, the report's own evidence table
        self.intonation = LiveIntonation()
        self._input_state_key = "ui mic waiting"
        self._input_state_values: dict[str, object] = {}
        self._note_confirm: str | None = None
        # the big NAME channel is vibration-tolerant (a ±0.5-st beginner
        # vibrato must not flicker the name across the seam): the needle
        # stays instantaneous, the name takes the stabilizer's decision
        self._stabilizer = DisplayStabilizer()
        self._build()
        # the render tick: ONE owner (50 ms) — the audio thread only
        # publishes notes, so the roll stays in sync even if a block or
        # an event is late
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.on_tick)

    # ------------------------------------------------------------------
    # widgets (moved from pages.build_live_page, unchanged layout)
    # ------------------------------------------------------------------
    def _build(self) -> None:
        """Assemble the page from named sections, in the order a take is read.

        The page's whole content sits in ONE vertical scroll surface: the
        roll and the staff still grow with the window, and a SHORT window
        scrolls to the settings and the piano instead of clipping them. A
        section owns one block of the screen: the ones that place widgets in
        the page column receive it, and the disclosure's own widgets are
        created first and placed by `_build_details`.
        """
        content = QWidget()
        root = QVBoxLayout(content)
        self._build_top_bar(root)
        self._build_hint()
        self._build_controls()
        self._build_monitor(root)
        self._build_feedback()
        self._build_details(root)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = page_scroll(content)
        outer.addWidget(self.scroll_area)

        self._apply_focus_order()

    def _build_top_bar(self, root: QVBoxLayout) -> None:
        """The stop/review actions, the status line and the capture facts."""
        top = QHBoxLayout()
        # the quiet way out and the take's primary action are two controls:
        # leaving for home is not finishing the take
        self.btn_home = QPushButton("")
        self.btn_home.setStyleSheet(widgets.link_button_style())
        self.btn_home.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_home.clicked.connect(self._leave_for_home)
        top.addWidget(self.btn_home)
        self.btn_stop_live = QPushButton("")
        self.btn_stop_live.setStyleSheet(action_button_style(primary=True))
        self.btn_stop_live.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop_live.clicked.connect(self._on_stop)
        top.addWidget(self.btn_stop_live)
        # shown only while REVIEWING a stopped take's frozen roll (the way
        # back to the final analysis, which a fresh take hides)
        self.btn_review_back = QPushButton("")
        self.btn_review_back.clicked.connect(self._on_review_back)
        self.btn_review_back.setVisible(False)
        top.addWidget(self.btn_review_back)
        self.label_status = QLabel("")
        top.addWidget(self.label_status, stretch=1)
        self.label_input_device = QLabel("")
        self.label_input_device.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_input_device.setWordWrap(True)
        # the driver's effects chain, when THIS capture did not get a raw
        # stream: the take may have been filtered before the app heard it
        self.label_driver_effects = QLabel("")
        self.label_driver_effects.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_driver_effects.setWordWrap(True)
        self.label_driver_effects.setVisible(False)
        self.label_expected = QLabel("")
        self.label_expected.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_expected.setWordWrap(True)
        # the frozen roll's audition: which CAPTURED note is sounding, and
        # the stop action (hidden until Space picks a note — Qt skips it)
        self.label_live_audition = QLabel("")
        self.label_live_audition.setVisible(False)
        top.addWidget(self.label_live_audition)
        self.btn_live_audition_stop = QPushButton("")
        self.btn_live_audition_stop.clicked.connect(self._stop_audition_cb)
        self.btn_live_audition_stop.setVisible(False)
        top.addWidget(self.btn_live_audition_stop)
        root.addLayout(top)
        root.addWidget(self.label_input_device)
        root.addWidget(self.label_driver_effects)
        root.addWidget(self.label_expected)

    def _build_hint(self) -> None:
        """The disclosure's hint line (read by retranslate on every switch)."""
        self.label_hint = QLabel("")
        # the tokens are read THROUGH the module: a `from .widgets import`
        # copy keeps the palette it was imported with, so a saved light theme
        # opened with this card still painted in the dark sheet (#0D1218)
        self.label_hint.setStyleSheet(widgets.HINT_STYLE)
        self.label_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_hint.setWordWrap(True)  # one sentence per line, never a width floor

    def _build_controls(self) -> None:
        """The take's optional controls and the disclosure toggle.

        The singer's primary view stays short: the current note, mic level,
        confirmed-note count and stop action remain visible. The score,
        tuning history and optional controls live in one disclosure.
        """
        self.box_controls = QGroupBox("")
        controls = QVBoxLayout(self.box_controls)
        metro = QHBoxLayout()
        self.chk_metronome = QCheckBox("")
        self.chk_metronome.toggled.connect(self._toggle_metronome)
        metro.addWidget(self.chk_metronome)
        self.spin_bpm = QSpinBox()
        self.spin_bpm.setRange(40, 208)
        self.spin_bpm.setValue(90)
        self.spin_bpm.valueChanged.connect(self._metronome_bpm_changed)
        metro.addWidget(self.spin_bpm)
        self.label_bpm = QLabel("")
        metro.addWidget(self.label_bpm)
        self.label_beat = QLabel("")
        self.label_beat.setStyleSheet(f"color: {widgets.TEXT}; font-weight: bold;")
        metro.addWidget(self.label_beat, stretch=1)
        metro.addStretch(1)
        controls.addLayout(metro)

        # optional: keep the take's AUDIO beside its artifacts, only in
        # live mode. The box is read when the take STARTS (a mid-take
        # toggle must not change what this take writes). ON by default:
        # the audio is the only way a failed take stays diagnosable.
        rec = QHBoxLayout()
        self.chk_record_audio = QCheckBox("")
        self.chk_record_audio.setChecked(True)
        rec.addWidget(self.chk_record_audio)
        rec.addStretch(1)
        controls.addLayout(rec)
        self.details_toggle = QPushButton("")
        self.details_toggle.setCheckable(True)
        self.details_toggle.toggled.connect(self._set_details_expanded)

    def _build_monitor(self, root: QVBoxLayout) -> None:
        """The singing view: the note and mic verdict, then the roll.

        The roll is the scene, not a detail to unfold — a singer watching the
        melody build must not open a disclosure first.
        """
        self.box_monitor = QGroupBox("")
        mid = QHBoxLayout(self.box_monitor)
        self.live_indicator = LiveIndicator()
        mid.addWidget(self.live_indicator, stretch=1)
        # the mic level bar, the silence gate drawn on it (the finder's
        # LevelMeter pattern): "am I being heard?" is answerable BEFORE
        # starting a take, and during one by the same bar. Injected: the
        # gate is audio_io's fact, the page never re-derives it.
        self.level_meter = LevelMeter()
        self.level_meter.set_gate_rms(self._gate_rms())
        mid.addWidget(self.level_meter)
        self.piano_live = PianoRoll()
        self.piano_live.setMinimumHeight(200)
        self.piano_live.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        # Space on the frozen roll auditions a CAPTURED note; the window
        # slices the take's audio at that note (the roll never holds it)
        self.piano_live.audition_requested.connect(self._audition_note_cb)
        self.live_indicator.set_theme()
        # the page's smaller counter plate (the widget's own is 30 pt):
        # `refresh_theme` reapplies it, or a switch would grow the count
        self.live_indicator.label_note_count.setStyleSheet(
            f"font-size: {widgets.TYPE_SECTION:g}pt; color: {widgets.TEXT};"
        )
        self.live_indicator.label_input_state.setWordWrap(True)
        self.live_indicator.label_rms.setVisible(False)
        root.addWidget(self.box_monitor)
        root.addWidget(self.piano_live, stretch=1)

    def _build_feedback(self) -> None:
        """The two tuning views, the staff and the mirror keys the disclosure places."""
        # Both tuning views share a card: the latest notes and the whole-take
        # trend answer different questions, but belong to the same feedback.
        self.box_feedback = QGroupBox("")
        feedback = QVBoxLayout(self.box_feedback)
        self.label_accuracy = QLabel("")
        self.label_accuracy.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        feedback.addWidget(self.label_accuracy)
        self.accuracy_plot = AccuracyPlot()
        feedback.addWidget(self.accuracy_plot)
        self.label_intonation = QLabel("")
        self.label_intonation.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        feedback.addWidget(self.label_intonation)
        self.staff_live = StaffView(live=True)
        self.piano_live_keys = PianoView()
        self.clicks = ClickPlayer()

    def _build_details(self, root: QVBoxLayout) -> None:
        """The disclosure that packs the hint, controls, feedback and staff."""
        self.details_panel = QWidget()
        details = QVBoxLayout(self.details_panel)
        details.setContentsMargins(0, 0, 0, 0)
        # the disclosure packs its sections: every pixel it adds below the
        # roll is a pixel of the take the singer can no longer see
        details.setSpacing(widgets.SPACE_TIGHT)
        details.addWidget(self.label_hint)
        details.addWidget(self.box_controls)
        details.addWidget(self.box_feedback)
        details.addWidget(self.staff_live, stretch=2)
        details.addWidget(self.piano_live_keys)
        self.details_panel.setVisible(False)
        root.addWidget(self.details_toggle)
        root.addWidget(self.details_panel, stretch=1)

    def _apply_focus_order(self) -> None:
        """Keyboard traversal in task order: take, roll, settings, captured notes.

        The mirror keyboard (`piano_live_keys`) is deliberately NOT a Tab
        stop: it only draws what is sounding and has no action of its own.
        """
        focus_order = (
            self.btn_home,
            self.btn_stop_live,
            self.btn_review_back,
            self.piano_live,
            self.details_toggle,
            self.chk_metronome,
            self.spin_bpm,
            self.chk_record_audio,
            self.btn_live_audition_stop,
        )
        self._focus_order = focus_order
        # the chain pairs each stop with the NEXT one: one item shorter by
        # construction, so a strict zip would raise on every page
        for first, second in zip(focus_order, focus_order[1:], strict=False):
            QWidget.setTabOrder(first, second)

    def retheme(self) -> None:
        """Re-ink the page's painted widgets from the active palette."""
        retheme_tree(self)

    def refresh_theme(self) -> None:
        """Refresh page-local text and meter colors from the active palette."""
        self.label_input_device.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_driver_effects.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_expected.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_accuracy.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_intonation.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_beat.setStyleSheet(f"color: {widgets.TEXT}; font-weight: bold;")
        self.label_hint.setStyleSheet(widgets.HINT_STYLE)
        # the widget restores its own 30 pt counter; the page's plate is local
        self.live_indicator.label_note_count.setStyleSheet(
            f"font-size: {widgets.TYPE_SECTION:g}pt; color: {widgets.TEXT};"
        )
        self.level_meter.refresh_theme()

    def retranslate(self) -> None:
        """The page's user-facing strings (the window's retranslate calls it)."""
        self.staff_live.setToolTip(tr("ui staff tooltip"))
        self.piano_live.set_axis_labels(tr("ui axis note"), tr("ui axis time"))
        self.btn_home.setText(tr("ui back home"))
        self.btn_home.setToolTip(tr("ui live home tooltip"))
        self.btn_stop_live.setText(
            tr("ui finish replacement") if self._replacement_mode else tr("ui finish take")
        )
        self.set_input_device_status(
            self._input_device_name or tr("ui input device default name"),
            self._input_device_fell_back,
        )
        self.live_indicator.set_input_state(self._input_state_key, **self._input_state_values)
        self._render_driver_effects()
        self.label_hint.setText(
            tr("ui replacement prompt") if self._replacement_mode else tr("ui live hint")
        )
        self.chk_metronome.setText(tr("ui metronome"))
        self.spin_bpm.setToolTip(tr("ui metronome tooltip"))
        self.label_bpm.setText(tr("ui bpm unit"))
        if self.chk_metronome.isChecked():
            self.label_beat.setText(tr("ui beat count").format(beat="—"))
        else:
            self.label_beat.setText("")
        self.box_controls.setTitle(tr("ui live controls"))
        self.details_toggle.setText(
            tr("ui hide live details") if self._details_expanded else tr("ui show live details")
        )
        self.details_toggle.setAccessibleName(tr("ui live details"))
        self.box_monitor.setTitle(tr("ui live monitor"))
        self.box_feedback.setTitle(tr("ui live feedback"))
        self.chk_record_audio.setText(tr("ui record audio"))
        self.chk_record_audio.setToolTip(tr("ui record audio tooltip"))
        self.btn_review_back.setText(tr("ui back to results"))
        self.btn_review_back.setToolTip(tr("ui back to results tooltip"))
        self.btn_live_audition_stop.setText(tr("ui piano stop audition"))
        self.btn_live_audition_stop.setToolTip(tr("ui piano stop audition tooltip"))
        self.live_indicator.retranslate()
        self._render_note_state()
        self._render_note_audition()  # the readout follows the language
        self.refresh_intonation()  # the feedback line follows the language
        if self._reviewing:
            self.label_status.setText(tr("ui live roll review"))
        if self._replacement_mode:
            self.label_hint.setText(tr("ui replacement prompt"))
            self.btn_stop_live.setText(tr("ui finish replacement"))

    def _set_details_expanded(self, expanded: bool) -> None:
        """Show secondary score, tuning history and take controls on request."""
        self._details_expanded = expanded
        self.details_panel.setVisible(expanded)
        self.details_toggle.setText(
            tr("ui hide live details") if expanded else tr("ui show live details")
        )

    # ------------------------------------------------------------------
    # the frozen roll's audition readout (Space on the captured roll)
    # ------------------------------------------------------------------
    def _audition_note_cb(self, index: int) -> None:
        """Space picked a captured note: ask the window to play its slice."""
        self._audition_note(index)

    def _stop_audition_cb(self) -> None:
        """The readout's stop action shares the window's ONE stop path."""
        self._stop_audition()

    def show_note_audition(self, index: int, midi: int, count: int) -> None:
        """Identify the captured note sounding from Space and expose its stop."""
        self._note_audition = (index, midi, count)
        self._render_note_audition()

    def stop_note_audition(self) -> None:
        """Hide the note-specific readout when its audition ends."""
        self._note_audition = None
        self._render_note_audition()

    def _render_note_audition(self) -> None:
        """Render the current live-audition fact in the active language."""
        render_note_audition(
            self.label_live_audition, self.btn_live_audition_stop, self._note_audition
        )

    # ------------------------------------------------------------------
    # lifecycle the window drives
    # ------------------------------------------------------------------
    def set_input_device_status(self, name: str, fell_back: bool = False) -> None:
        """Name the input endpoint used by the current or next capture."""
        self._input_device_name = name
        self._input_device_fell_back = fell_back
        key = "ui input device fallback" if fell_back else "ui input device active"
        self.label_input_device.setText(tr(key).format(device=name))

    def set_driver_effects(self, flagged: bool) -> None:
        """Say whether the driver may have processed THIS capture.

        The flag is page state and the sentence is named by KEY, so switching
        language re-renders the same fact instead of keeping a stale string.
        """
        self._driver_effects = flagged
        self._render_driver_effects()

    def _render_driver_effects(self) -> None:
        render_driver_effects(self.label_driver_effects, self._driver_effects)

    def start_timer(self) -> None:
        self._timer.start()

    def stop_timer(self) -> None:
        self._timer.stop()

    def timer_active(self) -> bool:
        """The controller reads this fact, it never reaches into the timer."""
        return self._timer.isActive()

    def set_replacement_mode(self, active: bool) -> None:
        self._replacement_mode = active
        self.btn_home.setVisible(not active)
        self.retranslate()

    def _leave_for_home(self) -> None:
        """The quiet home link: the window stops a capture and shows home."""
        self._go_home()

    def set_comparison_notes(self, notes, moved=None) -> None:
        """Remember the final reading beside the frozen captured roll."""
        self._comparison_notes = (list(notes), set(moved or ()))
        self._render_comparison()

    def set_comparison_visible(self, visible: bool) -> None:
        """Toggle only the final-reading overlay, leaving captured notes intact."""
        self._comparison_visible = visible
        self._render_comparison()

    def _render_comparison(self) -> None:
        if self._comparison_visible and self._comparison_notes is not None:
            notes, moved = self._comparison_notes
            self.piano_live.set_comparison_notes(notes, moved=moved)
        else:
            self.piano_live.clear_comparison()

    def enter_review(self) -> None:
        """Freeze-frame the last take: the roll as it was captured.

        The stopped take's closed notes stay on this page's roll; review
        makes that reading reachable from the results page and offers the
        way back to the final analysis.
        """
        self._reviewing = True
        self.btn_review_back.setVisible(True)
        self.details_toggle.setChecked(True)
        self.label_status.setText(tr("ui live roll review"))

    def exit_review(self) -> None:
        """Leave the frozen roll (a fresh take or the back action)."""
        if not self._reviewing:
            return
        self._reviewing = False
        self.btn_review_back.setVisible(False)

    def review_active(self) -> bool:
        """Whether the page is showing the frozen roll for a stopped take."""
        return self._reviewing

    # ------------------------------------------------------------------
    # the named surface (ADR 0039): the window calls verbs, it never
    # reaches into this page's widgets
    # ------------------------------------------------------------------
    def begin_take_render(self, *, notation: bool) -> None:
        """A starting take: the roll locked pick-less, in notation mode,
        the staff cleared, and a fresh pitch cloud this page draws."""
        self.details_toggle.setChecked(False)
        self.piano_live.set_selectable(False)  # a running take is never picked
        self.piano_live.begin_live()
        self.piano_live.set_notation_mode(notation)
        self.staff_live.clear()
        # a new take starts from an empty cloud: drop the previous item, then
        # create this take's (the page is its only owner)
        if self._pitch_curve is not None:
            self.piano_live.removeItem(self._pitch_curve)
        self._pitch_curve = self.piano_live.plot(
            [], [], pen=None, symbol="o", symbolSize=3, symbolBrush=(120, 200, 255, 180)
        )

    def end_take_render(self) -> None:
        """The take is over: closed notes stay frozen, now pickable."""
        self.piano_live.set_live_preview(None)
        self.piano_live.set_selectable(True)
        self.piano_live_keys.set_pressed()
        self.staff_live.clear()

    def clear_preview(self) -> None:
        """Drop the sounding note's preview bar (an aborted feed)."""
        self.piano_live.set_live_preview(None)

    def set_cursor(self, t: float) -> None:
        """Move the live roll's follow cursor (the 50 ms tick normally owns it)."""
        self.piano_live.set_live_cursor(max(0.0, t))

    def announce(self, text: str) -> None:
        """The page's status line (the window supplies the translated sentence)."""
        self.label_status.setText(text)

    def show_beat(self, text: str) -> None:
        """The metronome's beat counter line ("" = hidden)."""
        self.label_beat.setText(text)

    def start_clicker(self) -> None:
        """Start the metronome's beat click."""
        self.clicks.start()

    def stop_clicker(self) -> None:
        """Stop the metronome's beat click."""
        self.clicks.stop()

    def play_beat_click(self, accent: bool) -> None:
        """Play one metronome beat click (accented on the first beat)."""
        self.clicks.play(accent)

    def bind_accuracy_seek(self, callback: Callable[[float], None]) -> None:
        """Bind the accuracy plot's point click to `callback`, replacing any prior slot."""
        try:
            self.accuracy_plot.pointClicked.disconnect()
        except TypeError:
            pass
        self.accuracy_plot.pointClicked.connect(callback)

    def reset_accuracy(self) -> None:
        """Clear the take's accuracy history (a new take starts empty)."""
        self.accuracy.reset()

    def set_bpm_enabled(self, on: bool) -> None:
        """The metronome's BPM control follows the click's state."""
        self.spin_bpm.setEnabled(on)

    def set_bpm_silently(self, bpm: float) -> None:
        """Seed the BPM spin without firing its valueChanged (the take's
        published grid feeds the metronome; the spin stays the user's
        override — a silent update, never a program click)."""
        self.spin_bpm.blockSignals(True)
        self.spin_bpm.setValue(int(round(bpm)))
        self.spin_bpm.blockSignals(False)

    def bpm(self) -> float:
        """The BPM spin's current value (the metronome reads it)."""
        return self.spin_bpm.value()

    def record_audio_checked(self) -> bool:
        """Whether the take should write its WAV (read at START, never live)."""
        return self.chk_record_audio.isChecked()

    def begin_take(self) -> None:
        """A new take: drop the previous pitch cloud."""
        live = self._state()
        live.pitch_t = []
        live.pitch_m = []
        live.t = 0.0
        self._comparison_notes = None
        self._comparison_visible = True
        self.piano_live.clear_comparison()
        self.set_input_state("ui mic waiting")
        self._note_confirm = None
        self._render_note_state()
        self.accuracy.reset()
        self.intonation.reset()
        self.refresh_intonation()
        self._stabilizer.reset()

    # ------------------------------------------------------------------
    # the 50 ms render tick (single owner of the live rendering)
    # ------------------------------------------------------------------
    def on_tick(self) -> None:
        """Live follow (~20 fps): render the tick's facts, scroll, move the cursor."""
        thr = self._thread()
        if thr is None or thr.segmenter is None:
            return
        live = self._state()
        frame = live_frame(thr.segmenter, live, thr.elapsed())
        piano_live = self.piano_live
        piano_live.set_notes(frame.notes)
        piano_live.set_live_preview(frame.preview)
        piano_live.set_live_pitch_range(frame.midis)
        piano_live.set_live_cursor(frame.t)
        self.staff_live.set_live(frame.notes, frame.preview, grid=live.grid)
        self.refresh_expected(frame.t)
        # the big counter answers "is it following me?" at a glance
        self.live_indicator.set_note_count(frame.count)
        self.label_status.setText(
            tr("ui live progress").format(
                t=clock(frame.t), count=note_count(frame.count), meter=live.grid.meter.label
            )
        )

    def refresh_expected(self, t: float) -> None:
        """Name the note the take expects at `t`, or the no-expected line."""
        expected = self._expected_note(t)
        if expected is None:
            self.label_expected.setText(tr("ui expected none"))
        else:
            self.label_expected.setText(
                tr("ui expected note").format(note=note_display_pair(expected))
            )

    # ------------------------------------------------------------------
    # event handlers (the thread's signals)
    # ------------------------------------------------------------------
    def on_block(self, t: float, rms: float) -> None:
        """Telemetry from each captured block: clock, level, the phase's watch."""
        self._state().t = t
        self.live_indicator.update_rms(rms)
        self.level_meter.set_level(rms)
        state = self._state()
        if state.low_watch.heard_once:
            if rms > self._gate_rms():
                self.set_input_state("ui mic received")
            else:
                silent_since = state.silence_watch.since
                silent_for = t - silent_since if silent_since is not None else 0.0
                if silent_since is not None and silent_for >= SilenceWatch.THRESHOLD_S:
                    self.set_input_state("ui mic silence", s=int(silent_for))
                else:
                    self.set_input_state("ui mic waiting")
            self.watch_silence(t, rms)  # the take has started: phrase gaps
        else:
            if rms > self._gate_rms():
                self.set_input_state("ui mic received")
            else:
                low_since = state.low_watch.since
                silent_for = t - low_since if low_since is not None else 0.0
                if silent_for >= LowLevelWatch.THRESHOLD_S:
                    self.set_input_state("ui mic low level")
                else:
                    self.set_input_state("ui mic waiting")
            self.watch_low_level(t, rms)  # pre-take: name a weak mic early

    def set_input_state(self, key: str, **values: object) -> None:
        self._input_state_key = key
        self._input_state_values = values
        self.live_indicator.set_input_state(key, **values)

    def watch_low_level(self, t: float, rms: float) -> None:
        """Name a mute or weak mic BEFORE the take starts (3 s under the gate).

        The threshold and the `heard_once` latch belong to `LowLevelWatch`
        (Qt-free, tested without a page); this method only names the message.
        A voiced block disarms the watch for the whole take, and the state
        swap re-arms it for the next one.
        """
        notice = self._state().low_watch.observe(t, rms, self._gate_rms())
        if notice is None:
            return
        self._silence_message(tr("ui live low mic").format(s=notice.seconds))

    def watch_silence(self, t: float, rms: float) -> None:
        """Warn the singer when the capture hears NOTHING for over 2 s.

        The threshold and the clock belong to `SilenceWatch` (Qt-free, tested
        without a page): a voiced block resets it silently, and past the
        threshold the status bar says WHEN the sound stopped and for HOW
        LONG. An advisory, never a fault on the take.
        """
        notice = self._state().silence_watch.observe(t, rms, self._gate_rms())
        if notice is None:
            return
        self._silence_message(tr("ui live silence").format(s=notice.seconds))

    def on_note(self, cur) -> None:
        """Render the recognition state published by the live engine."""
        midi = int(round(cur[0])) if cur else None
        hz = cur[1] if cur else float("nan")
        # the deviation shown is the INSTANTANEOUS one (last smoothed
        # frames): correcting the pitch mid-note must move the needle now
        thr = self._thread()
        seg = thr.segmenter if thr is not None else None
        inst = seg.recent_midi() if seg is not None else None
        cents_inst = cents_deviation(inst) if inst is not None else None
        confirmed_fn = getattr(seg, "confirmed", None)
        confirmed_note = confirmed_fn() if callable(confirmed_fn) else None
        # the NAME comes from the stabilized reading (a ±0.5-st vibrato
        # must not flicker the name across the seam every ~90 ms); the
        # hz line and the tuning needle stay INSTANTANEOUS — correcting
        # the pitch mid-note must move the needle now. The stabilizer
        # state is the live tick's clock (wall time), not the audio t.
        shown = self._stabilizer.feed(time.monotonic(), cur[0] if cur else None)
        shown_float = cur[0] if cur is not None else None
        if shown is not None:
            shown_float = float(shown) if cur is None else self._blend(shown, cur[0])
        self.live_indicator.update_note(shown_float, hz, cents_inst)
        if not cur:
            self._note_confirm = None
        elif confirmed_note is None:
            self._note_confirm = "pending"
        else:
            self._note_confirm = "confirmed"
        self._render_note_state()
        midi = midi if midi is not None and on_piano(midi) else None
        cents = cents_deviation(cur[0]) if cur else None
        onset = None
        if seg is not None:
            onset = seg.note_start if seg.note_start is not None else seg.pending_start
        self.accuracy.add(midi, cents, onset=onset if onset is not None else self._state().t)
        # the key carries the tuning feedback: a wrong note is red however
        # pure, a right/unknown one is green/amber/red by its cents error
        color = None
        if midi is not None:
            expected = self._expected_note(self._state().t)
            if expected is not None and midi != expected:
                color = MISMATCH_COLOR
            else:
                # instantaneous when the stream provides it, note median
                # otherwise (no info must not read as "out of tune")
                color = tuning_color(cents_inst if cents_inst is not None else cents)
        self.piano_live_keys.set_pressed(
            {midi} if midi is not None else (),
            colors=({midi: color} if color is not None else None),
        )
        self.refresh_accuracy()

    @staticmethod
    def _blend(shown: int, midi_float: float) -> float:
        """The stabilized name carrying the REAL excursion for the meter.

        `update_note` derives the cents from the float midi against its
        nearest note; clamping the excursion at ±0.5 st keeps the needle
        honest at vibrato's extremes (a ±0.5-st swing reads ±50 ¢) while
        the NAME stays the stabilized one. `cents` (the instantaneous
        argument) already overrides it when the stream provides one —
        this only fixes the fallback path.
        """
        excursion = max(-0.5, min(0.5, midi_float - shown))
        return shown + excursion

    def _render_note_state(self) -> None:
        """Name whether the displayed note is provisional or confirmed."""
        if self._note_confirm == "pending":
            self.live_indicator.set_note_state("· " + tr("ui live note pending"))
        elif self._note_confirm == "confirmed":
            self.live_indicator.set_note_state("· " + tr("ui live note confirmed"))
        else:
            self.live_indicator.set_note_state("")

    def refresh_accuracy(self) -> None:
        """Per-note mean deviation so far: the text line and the plot.

        Both views read the same `AccuracyHistory`, so they can never
        disagree; the line shows the last six notes, the plot the whole
        take in singing order. Each plot point carries its note's onset
        so a click seeks the roll there (live) or to the results
        playhead (after the final analysis).
        """
        items = list(self.accuracy.points)
        self.accuracy_plot.set_points(items, times=self.accuracy.onsets)
        if not items:
            self.label_accuracy.setText(tr("ui accuracy empty"))
            return
        parts = "  ".join(
            f"{note_display_pair(m)} {format_number(v, 0)}¢" for m, v in reversed(items[-6:])
        )
        self.label_accuracy.setText(tr("ui accuracy title") + " " + parts)

    def on_live_note_closed(self, note: LiveNote) -> None:
        """One closed live note enters the intonation feedback.

        The core mints the step (a note IS closed); the page only feeds
        the accumulator and repaints. Reading through the render tick
        keeps the single-writer rule for the live render.
        """
        self.intonation.add(note)
        self.refresh_intonation()

    def refresh_intonation(self) -> None:
        """Render the current summary with the report's shared painter.

        A new take starts with zero notes, and `intonation_lines` renders
        that empty summary as no text.
        """
        self.label_intonation.setText(" · ".join(intonation_lines(self.intonation.summary())))

    def on_pitch(self, t: float, hz: float) -> None:
        """The pitch cloud: the state keeps the frames, the page paints them."""
        live = self._state()
        if not live.push_pitch(t, hz, self.piano_live.LIVE_SPAN):
            return
        if self._pitch_curve is not None:
            self._pitch_curve.setData(live.pitch_t, live.pitch_m)

    def on_failed(self, msg: str) -> None:
        self._timer.stop()
        self._note_confirm = None
        self._render_note_state()
        self.set_input_state("ui mic waiting")
        self.label_status.setText(tr("ui mic preparing"))
        self._error_message(msg)  # the window's persistent error surface

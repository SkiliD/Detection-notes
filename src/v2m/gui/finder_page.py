"""The note finder page: "which note is this?" and nothing else.

A Page module, ADR-0010-shaped: the page owns BOTH its widgets and its
behavior, dependencies are injected at construction, and the window
only composes it (navigation + the callables the page cannot own —
where home is, where errors go). Python state that outlives a click
lives HERE, not on the window: `FinderSession` (the readings/history
deep module), the capture session and the level meter. The window keeps
no finder mirror.

The two contracts this page serves (measured, see FinderSession):
- the BIG name answers from the PENDING plateau too — hiding it read
  as "the mic is ignored";
- the key lights on a CONFIRMED note only — a rumble holds no 90 ms.

Product fixes, all measured:
- the mic level is VISIBLE (`LevelMeter`, the silence gate drawn on the
  bar) — a mic too far away or muted is indistinguishable from a
  silent page without it;
- the RAW instant pitch is shown (`seg.heard()`) when the segmenter
  holds nothing — a glide, a wavering beginner tone or a quiet voice
  still read as "chantez une note…" while YIN saw the pitch fine;
- an honest idle line distinguishes "silence" from "sound but no note
  yet" (the mic is working, the confirmation window has not filled).

Layout decisions, each answering a measured reading of the page:
- the answer is ONE card: the name, the tuning needle and the mic's
  reception belong to the same question, so they share one surface
  instead of reading as three unrelated rows;
- the tuning scale NAMES its direction ("plus grave" / "plus aigu")
  under the needle: a dot left of centre means nothing to a singer who
  does not read cents, while the measured cents stay in the detail line;
- the history is a short row of PLAYABLE chips, not an empty box: each
  confirmed note is one click (or one Tab + Enter) away from being heard;
- the keyboard shows a SPAN CHOSEN EXPLICITLY (a singing range rather
  than the whole piano, where a 88-key row cannot name its keys) and is
  never recentred under the pointer.

The mic is faked in tests at the `sounddevice.InputStream` level (the
`LiveThread` module global), so the thread is injected as a zero-arg
factory and the page stays Qt-and-audio agnostic. The factory's thread
lifecycle belongs to `MicSession`; the page only binds its own frame
signals there and renders the session's failure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, ClassVar, cast

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core import capture_failure
from ..core.i18n import format_number, note_display, note_display_pair, tr
from ..core.music import PIANO_MAX_MIDI, PIANO_MIN_MIDI, on_piano
from . import widgets
from .display_stabilizer import DisplayStabilizer
from .finder_session import FinderSession
from .keyboard import PianoView
from .meters import LevelMeter, TuningMeter
from .mic_session import MicSession
from .retheme import retheme_tree
from .widgets import (
    action_button_style,
    cents_deviation,
    page_scroll,
    render_driver_effects,
    tuning_advice,
)

if TYPE_CHECKING:
    from .live_capture import LiveThread

# The invite and the answer do not share a style: a 34 pt accent name is
# an answer, and a first-run page must not shout one it does not have.
def finder_note_style() -> str:
    """Style the answer note with the current theme's prominent text color."""
    return (
        f"font-size: {widgets.TYPE_DISPLAY:g}pt; font-weight: bold; "
        f"color: {widgets.NOTE_TEXT_COLOR};"
    )


def finder_idle_style() -> str:
    """Keep an idle prompt quiet while respecting the active text palette."""
    return f"font-size: {widgets.TYPE_SECTION:g}pt; color: {widgets.TEXT_FAINT};"


# The answer card is a reading column, not a page-wide table: bounded so
# the needle keeps a readable scale on a wide window.
ANSWER_CARD_MAX_W = 620
def caption_style() -> str:
    return f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"


def chip_style() -> str:
    return (
        "QPushButton {"
        f" background: {widgets.BG_CARD}; border: 1px solid {widgets.BORDER}; "
        f"border-radius: 12px; padding: 3px 12px; font-weight: bold; color: {widgets.TEXT};"
        "}"
        f"QPushButton:hover {{ border-color: {widgets.TEXT}; }}"
        # The shell's focus ring, not a second hover: the padding pays for
        # the 2 px edge, so focusing a filter chip never grows the row.
        f"QPushButton:focus {{ border: 2px dashed {widgets.TEXT}; padding: 2px 11px; }}"
    )
# The keyboard's spans, in the order the selector lists them: a singer
# reads a voice range (three octaves around the sung register), a low
# voice one octave down, and the whole piano only when asked for.
KEYBOARD_RANGES: tuple[tuple[str, int, int], ...] = (
    ("ui finder range voice", 48, 84),  # C3–C6
    ("ui finder range low", 36, 72),  # C2–C5
    ("ui finder range all", PIANO_MIN_MIDI, PIANO_MAX_MIDI),
)
_UNSET = object()


class FinderPage(QWidget):
    """Build, run and render the finder — the page IS the feature."""

    SURFACE: ClassVar[frozenset[str]] = frozenset(
        {
            "capture_endpoint_name",
            "leave",
            "open",
            "refresh_theme",
            "retranslate",
            "set_driver_effects",
            "set_input_device_status",
            "set_note",
        }
    )

    def __init__(
        self,
        thread_factory: Callable[[], "LiveThread"],
        go_home: Callable[[], None],
        show_error: Callable[[str], None],
        clear_error: Callable[[], None],
        audition_note: Callable[[int], None],
    ) -> None:
        super().__init__()
        self._thread_factory = thread_factory
        # the auxiliary capture's lifecycle has ONE owner; this page connects
        # its own frame signals in the factory and renders the session's
        # failure through its existing vocabulary
        self.mic = MicSession(self._build_thread, self)
        self.mic.failed.connect(self._on_failed)
        self._go_home = go_home
        self._show_error = show_error
        self._clear_error = clear_error
        self._audition_note = audition_note
        self.session = FinderSession()
        # the name channel is vibration-tolerant (a ±0.5-st vibrato must
        # not flicker the big name): DisplayStabilizer decides the name
        self._stabilizer = DisplayStabilizer()
        self._last_rms = 0.0
        self._note_heard = False
        self._gate_rms: float = 0.008  # refreshed from the capture at open
        self._tuning_cents: float | None = None
        self._input_device_name = ""
        self._input_device_fell_back = False
        # what the chips currently show: rebuilding them on every audio
        # block at 20 Hz would churn the widgets and steal their focus
        self._history_shown: tuple[int, ...] = ()
        self._chips: list[QPushButton] = []
        self._build()

    # ------------------------------------------------------------------
    # widgets
    # ------------------------------------------------------------------
    def _build(self) -> None:
        """Assemble the page from named sections, in the order it listens.

        The page's whole content sits in ONE vertical scroll surface: the
        big name, the history and the piano keys all stay reachable in a
        SHORT window instead of being clipped. Each section adds itself to
        the layout it is handed, so the calls read as the screen does and one
        section can be changed without the other sections in the same scope.
        """
        content = QWidget()
        root = QVBoxLayout(content)
        self._build_top_bar(root)
        self._build_answer(root)
        self._build_hint(root)
        self._build_history(root)
        self._build_keyboard(root)

        self._apply_focus_order()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = page_scroll(content)
        outer.addWidget(self.scroll_area)
        self._refresh_history(force=True)

    def _build_top_bar(self, root: QVBoxLayout) -> None:
        """The way back, the listening toggle, the state and the capture facts."""
        top = QHBoxLayout()
        self.btn_back = QPushButton("")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.clicked.connect(self.leave)
        top.addWidget(self.btn_back)
        self.btn_toggle = QPushButton("")
        self.btn_toggle.setMinimumHeight(38)
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.clicked.connect(self.toggle)
        top.addWidget(self.btn_toggle)
        self.label_state = QLabel("")
        self.label_state.setStyleSheet(caption_style())
        top.addWidget(self.label_state)
        top.addStretch(1)
        self.label_input_device = QLabel("")
        self.label_input_device.setStyleSheet(caption_style())
        top.addWidget(self.label_input_device)
        # the endpoint's driver chain is named for THIS capture, never for the
        # next one: a sentence about processing belongs to a stream that opened
        self._driver_effects = False
        self.label_driver_effects = QLabel("")
        self.label_driver_effects.setStyleSheet(caption_style())
        self.label_driver_effects.setWordWrap(True)
        self.label_driver_effects.setVisible(False)
        top.addWidget(self.label_driver_effects)
        root.addLayout(top)

    def _build_answer(self, root: QVBoxLayout) -> None:
        """The answer card: the name, the tuning needle and the mic's reception.

        They answer the same question ("what does the mic hear right now?"),
        so sharing a surface keeps them read as one composition.
        """
        self.box_answer = QGroupBox("")
        answer = QVBoxLayout(self.box_answer)
        self.label_note = QLabel("")
        self.label_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_note.setMinimumHeight(66)
        answer.addWidget(self.label_note)

        self.tuning = TuningMeter()
        self.tuning.setMaximumWidth(360)
        answer.addWidget(self.tuning, alignment=Qt.AlignmentFlag.AlignHCenter)
        # The needle's SCALE is named: a dot left of centre is "plus grave",
        # right is "plus aigu" — the cents stay in the detail line below.
        # The captions share the needle's width so an end name sits under its
        # own end of the track.
        scale_host = QWidget()
        scale_host.setMaximumWidth(360)
        scale = QHBoxLayout(scale_host)
        scale.setContentsMargins(0, 0, 0, 0)
        self.label_tuning_low = QLabel("")
        self.label_tuning_low.setStyleSheet(caption_style())
        scale.addWidget(self.label_tuning_low)
        scale.addStretch(1)
        self.label_tuning_centre = QLabel("")
        self.label_tuning_centre.setStyleSheet(caption_style())
        scale.addWidget(self.label_tuning_centre)
        scale.addStretch(1)
        self.label_tuning_high = QLabel("")
        self.label_tuning_high.setStyleSheet(caption_style())
        scale.addWidget(self.label_tuning_high)
        answer.addWidget(scale_host, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.label_tuning = QLabel("")
        self.label_tuning.setAlignment(Qt.AlignmentFlag.AlignCenter)
        answer.addWidget(self.label_tuning)

        # the mic level, gate drawn on it: what the mic hears, at a glance
        self.level = LevelMeter()
        answer.addWidget(self.level)
        # the diagnostic line: silence vs sound-without-note vs … (idle)
        self.label_heard = QLabel("")
        self.label_heard.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_heard.setStyleSheet(caption_style())
        answer.addWidget(self.label_heard)
        self.box_answer.setMaximumWidth(ANSWER_CARD_MAX_W)
        card_row = QHBoxLayout()
        card_row.addStretch(1)
        card_row.addWidget(self.box_answer, stretch=4)
        card_row.addStretch(1)
        root.addLayout(card_row)

    def _build_hint(self, root: QVBoxLayout) -> None:
        """The bounded one-line hint under the answer card."""
        self.label_hint = QLabel("")
        self.label_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_hint.setWordWrap(True)
        self.label_hint.setMaximumWidth(560)
        # a bounded reading width, but wide enough to read in two lines
        self.label_hint.setMinimumWidth(440)
        hint_lay = QHBoxLayout()
        hint_lay.addStretch(1)
        hint_lay.addWidget(self.label_hint)
        hint_lay.addStretch(1)
        root.addLayout(hint_lay)

    def _build_history(self, root: QVBoxLayout) -> None:
        """The playable chips of heard notes (rebuilt with every reading)."""
        # The history: a short row of PLAYABLE chips rather than an empty
        # box — each entry is the note itself, and one click hears it again.
        self.label_history = QLabel("")
        self.label_history.setStyleSheet(f"color: {widgets.TEXT_DIM}; font-weight: bold;")
        # The heading shares the answer card's centered axis, above the chips
        # and the empty invitation that already sit on it.
        self.label_history.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.label_history)
        self.history_row = QWidget()
        self._history_layout = QHBoxLayout(self.history_row)
        self._history_layout.setContentsMargins(0, 0, 0, 0)
        self._history_layout.setSpacing(widgets.SPACE_TIGHT)
        self._history_layout.addStretch(1)
        self._history_layout.addStretch(1)
        root.addWidget(self.history_row)
        self.label_history_empty = QLabel("")
        self.label_history_empty.setStyleSheet(caption_style())
        self.label_history_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.label_history_empty)
        root.addStretch(1)

    def _apply_focus_order(self) -> None:
        """Keyboard traversal in task order: leave, listen, read, then audition.

        The history chips are rebuilt with the readings, so
        `_link_history_tab_order` keeps this chain true as they appear and
        disappear.
        """
        self._focus_order = (self.btn_back, self.btn_toggle, self.keys)
        QWidget.setTabOrder(self.btn_back, self.btn_toggle)
        QWidget.setTabOrder(self.btn_toggle, self.keys)

    def _build_keyboard(self, root: QVBoxLayout) -> None:
        """The range choice and the piano the page auditions from."""
        # The keyboard's span is CHOSEN, never guessed: a singing range names
        # its keys, an explicit choice widens it to the whole piano.
        keys_row = QHBoxLayout()
        self.label_range = QLabel("")
        self.label_range.setStyleSheet(caption_style())
        keys_row.addWidget(self.label_range)
        self.combo_range = QComboBox()
        self.combo_range.currentIndexChanged.connect(self._on_range_changed)
        keys_row.addWidget(self.combo_range)
        keys_row.addStretch(1)
        root.addLayout(keys_row)

        start = KEYBOARD_RANGES[0]
        self.keys = PianoView(min_midi=start[1], max_midi=start[2])
        self.keys.setMinimumHeight(150)
        # a keyboard, not a floor: stretched to the page it drew key faces a
        # tenth of the window tall
        self.keys.setMaximumHeight(190)
        # the piano is this page's audition action FROM THE KEYBOARD: Tab
        # reaches it, an arrow stages a key, Enter plays it (a plain
        # QWidget is no Tab stop, so the policy is set here)
        self.keys.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.keys.key_clicked.connect(self._audition_note)
        root.addWidget(self.keys, stretch=2)

    # ------------------------------------------------------------------
    # page surface (what the window composes)
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.mic.running

    @property
    def thread(self) -> "LiveThread | None":
        """The capture thread, for callers that must stop and wait (tests)."""
        return self.mic.thread

    def capture_endpoint_name(self) -> str:
        """The endpoint name of the finder's current capture thread, or empty."""
        thread = self.thread
        return thread.device_name if thread is not None else ""

    @property
    def history_chips(self) -> tuple[QPushButton, ...]:
        """The history's chips, oldest first — what a Tab walk reaches."""
        return tuple(self._chips)

    def open(self) -> None:
        """Enter the finder; listening starts right away."""
        self._clear_error()
        if not self.running:
            self.toggle()

    def leave(self) -> None:
        """Leave the finder: the capture is dropped, never analysed nor exported."""
        self._stop()
        self._audition_note(0)  # stop the currently auditioned key
        self._go_home()

    def retheme(self) -> None:
        """Re-ink the page's painted widgets from the active palette."""
        retheme_tree(self)

    def refresh_theme(self) -> None:
        """Reapply local theme-dependent colors and redraw the finder views."""
        self.label_state.setStyleSheet(caption_style())
        self.label_input_device.setStyleSheet(caption_style())
        self.label_tuning_low.setStyleSheet(caption_style())
        self.label_tuning_centre.setStyleSheet(caption_style())
        self.label_tuning_high.setStyleSheet(caption_style())
        self.label_heard.setStyleSheet(caption_style())
        self.label_history.setStyleSheet(f"color: {widgets.TEXT_DIM}; font-weight: bold;")
        self.label_history_empty.setStyleSheet(caption_style())
        self.label_range.setStyleSheet(caption_style())
        self.label_note.setStyleSheet(
            finder_note_style() if self.session.display is not None else finder_idle_style()
        )
        self.label_tuning.setStyleSheet(
            f"color: {widgets.TEXT}; font-size: {widgets.TYPE_BODY:g}pt;"
        )
        self.level.refresh_theme()
        self._refresh_history(force=True)
        self.update()

    def retranslate(self) -> None:
        self.btn_back.setText(tr("ui back home"))
        self.set_input_device_status(
            self._input_device_name or tr("ui input device default name"),
            self._input_device_fell_back,
        )
        self.box_answer.setTitle(tr("ui finder answer"))
        self.label_tuning_low.setText(tr("ui tuning lower"))
        self.label_tuning_centre.setText(tr("ui tuning centre"))
        self.label_tuning_high.setText(tr("ui tuning higher"))
        self.label_hint.setText(tr("ui finder hint"))
        self.label_history.setText(tr("ui finder history"))
        self.label_history_empty.setText(tr("ui finder history empty"))
        self.label_range.setText(tr("ui finder range"))
        self.combo_range.setToolTip(tr("ui finder range tooltip"))
        self._render_range_items()
        self._refresh_state()
        self._refresh_input_state()
        self._render_driver_effects()  # the sentence follows the language
        self._render_tuning()  # the verdict follows the language
        self._refresh_history(force=True)  # the chips follow too

    # ------------------------------------------------------------------
    # behavior
    # ------------------------------------------------------------------
    def toggle(self) -> None:
        if self.running:
            self._stop()
            return
        self._clear_error()
        self.set_note(None)
        self.set_tuning(None)
        self.session.reset()
        self._stabilizer.reset()
        self._last_rms = 0.0
        self._note_heard = False
        self.level.set_level(0.0)
        self._refresh_input_state()
        self._refresh_history()
        self._driver_effects = False  # the previous capture's fact
        self._render_driver_effects()
        self.mic.start()
        # the gate mark on the level bar is the REAL silence gate: read
        # from the capture the thread opens (the same number the DSP uses)
        thread = self.mic.thread
        capture = thread.capture if thread is not None else None
        if capture is not None:
            self._gate_rms = capture.gate_rms
            self.level.set_gate_rms(capture.gate_rms)
        self._refresh_state()
        self._refresh_input_state()

    def _build_thread(self) -> "LiveThread":
        """Build the capture and bind this page's frame signals before start."""
        thread = self._thread_factory()
        thread.finderFrame.connect(self._on_note)
        thread.blockStats.connect(self._on_block)
        return thread

    def _stop(self) -> None:
        self.mic.stop()
        self._driver_effects = False
        self._render_driver_effects()
        self._refresh_state()
        self._refresh_input_state()

    def set_input_device_status(self, name: str, fell_back: bool = False) -> None:
        """Name the endpoint selected next or opened by the running capture."""
        self._input_device_name = name
        self._input_device_fell_back = fell_back
        self._render_input_device_status()

    def set_driver_effects(self, flagged: bool) -> None:
        """Say whether the driver may have processed the capture it opened."""
        self._driver_effects = flagged
        self._render_driver_effects()

    def _render_driver_effects(self) -> None:
        render_driver_effects(self.label_driver_effects, self._driver_effects)

    def _render_input_device_status(self) -> None:
        if self._input_device_fell_back:
            key = "ui input device fallback" if self.running else "ui input device fallback next"
        else:
            key = "ui input device active" if self.running else "ui input device next"
        self.label_input_device.setText(tr(key).format(device=self._input_device_name))

    def _refresh_state(self) -> None:
        """One writer for the things that must agree: the button (its label,
        and its weight — the inviting action is the filled one), the state
        line, the level meter (gate position), and the note area, which
        falls back on the invite when nothing is being sung."""
        running = self.running
        self.btn_toggle.setText(tr("ui finder stop") if running else tr("ui finder start"))
        self.btn_toggle.setStyleSheet(action_button_style(primary=not running))
        self.label_state.setText(tr("ui finder live") if running else tr("ui finder off"))
        self._render_input_device_status()
        if not running:
            self._last_rms = 0.0
            self.level.set_level(0.0)
            self.label_heard.setText("")
            self.set_note(None)
            self.set_tuning(None)

    def _on_block(self, _t: float, rms: float) -> None:
        """The mic's ear, per block: level bar + the honest idle line."""
        self._last_rms = rms
        if rms < self._gate_rms:
            self._note_heard = False
        self.level.set_level(rms)
        self._refresh_input_state()

    def _refresh_input_state(self) -> None:
        if not self.running:
            self.label_heard.setText("")
        elif self._note_heard:
            self.label_heard.setText(tr("ui finder note heard"))
        elif self._last_rms <= 0.0:
            self.label_heard.setText(tr("ui finder waiting"))
        elif self._last_rms < self._gate_rms:
            self.label_heard.setText(tr("ui finder silence"))
        else:
            self.label_heard.setText(tr("ui finder no note"))

    def _on_note(self, cur, confirmed=_UNSET, heard=_UNSET) -> None:
        """Render one block's readings and retain its confirmed pitch.

        The readings arrive together from the audio thread. Qt signals are
        queued while the GUI is busy, so querying the mutable segmenter here
        can observe a later note (or silence) than the frame being rendered.
        """
        if confirmed is _UNSET or heard is _UNSET:
            # Legacy test doubles and callers that publish only the immediate
            # reading retain the old behavior; production events always carry
            # the block's full snapshot, including explicit None readings.
            thread = self.mic.thread
            seg = thread.segmenter if thread is not None else None
            if confirmed is _UNSET:
                confirmed = seg.confirmed() if seg is not None else None
            if heard is _UNSET:
                heard = seg.heard() if seg is not None else None
        confirmed_reading = cast(tuple[float, float] | None, confirmed)
        heard_reading = cast(tuple[float, float] | None, heard)
        midi = int(round(confirmed_reading[0])) if confirmed_reading else None
        # the immediate reading for the big name (PENDING answers too)
        forming = cur[0] if cur else None
        forming_midi = int(round(forming)) if forming is not None else None
        display = forming_midi if forming_midi is not None else midi
        heard_midi = int(round(heard_reading[0])) if heard_reading else None
        # heard() only fills the name when the segmenter holds nothing:
        # current() (median, confirmed window) stays the honest answer
        if display is None and heard_midi is not None:
            display = heard_midi
        if display is None and heard_midi is None:
            self.session.note_idle()  # the mic heard nothing on this tick
        self.session.feed(forming_midi, midi)
        self._note_heard = display is not None or heard_midi is not None
        self._refresh_input_state()
        shown = self._stabilizer.feed(self.session.last_reading or 0.0, forming)
        # confirmed presence lights the key even while the name channel
        # holds the previous note (a vibrato excursion near the seam)
        self.set_note(shown if shown is not None else display, light=midi is not None)
        # the tuning follows the same reading: the note's own median (stable)
        # when it has one, the raw instant otherwise, so the verdict never
        # lags the name it sits under
        probe = (
            cur[0] if cur is not None else (heard_reading[0] if heard_reading is not None else None)
        )
        self.set_tuning(cents_deviation(probe) if probe is not None else None)
        self._refresh_history()

    def _on_failed(self, msg: str, failure_key: str = "") -> None:
        """The session failed: announce in the page's own vocabulary.

        The session has already stopped and joined the capture, and it hands
        the failure key it read before dropping the thread; this page owns
        only the sentence (refused, missing, busy), never the lifecycle.
        """
        sentence = capture_failure.capture_failure_message(msg, failure_key)
        self._driver_effects = False
        self._render_driver_effects()
        self._refresh_state()
        self._refresh_input_state()
        self._show_error(sentence)

    def set_note(self, midi_float, light: bool = True) -> None:
        """Show the note as a name and, when `light`, a lit key.

        `light=False` shows the name alone: the key records only CONFIRMED
        notes — a pending plateau must answer "the mic hears you" without
        convincing the keyboard, and a rumble's fleeting periodic frames
        light nothing at all (the anti-rumble contract).
        """
        midi = None if midi_float is None else int(round(float(midi_float)))
        if midi is None or not on_piano(midi):
            self.label_note.setText(tr("ui finder idle"))
            self.label_note.setStyleSheet(finder_idle_style())
            self.keys.set_pressed()
            return
        self.label_note.setText(note_display_pair(midi))
        self.label_note.setStyleSheet(finder_note_style())
        self.keys.set_pressed({midi} if light else None)

    def set_tuning(self, cents: float | None) -> None:
        """The tuning verdict of the note being sung: needle + named advice.

        `cents` None hides both — nothing is being sung, and the page keeps
        the same right to say nothing the rest of it keeps on a quiet mic.
        """
        self._tuning_cents = cents
        self.tuning.set_cents(cents)
        self._render_tuning()

    def _render_tuning(self) -> None:
        """Render the current tuning fact in the active language."""
        cents = self._tuning_cents
        if cents is None:
            self.label_tuning.setText("")
            return
        self.label_tuning.setStyleSheet(
            f"color: {widgets.TEXT}; font-size: {widgets.TYPE_BODY:g}pt;"
        )
        self.label_tuning.setText(
            f"{format_number(cents, 0, sign=True)} ¢ — {tuning_advice(cents)}"
        )

    # ------------------------------------------------------------------
    # the keyboard's span
    # ------------------------------------------------------------------
    def _render_range_items(self) -> None:
        """Name the three spans in the active language, keeping the choice.

        The span label carries both key names so the choice reads as a
        range ("Voix (Do3 – Do6)"), not as a size.
        """
        index = max(0, self.combo_range.currentIndex())
        self.combo_range.blockSignals(True)
        self.combo_range.clear()
        for key, low, high in KEYBOARD_RANGES:
            self.combo_range.addItem(tr(key).format(lo=note_display(low), hi=note_display(high)))
        self.combo_range.setCurrentIndex(index)
        self.combo_range.blockSignals(False)

    def _on_range_changed(self, index: int) -> None:
        """Show the chosen span in place: keys keep their light and place."""
        if not 0 <= index < len(KEYBOARD_RANGES):
            return
        _key, low, high = KEYBOARD_RANGES[index]
        self.keys.set_range(low, high)

    # ------------------------------------------------------------------
    # the history chips
    # ------------------------------------------------------------------
    def _refresh_history(self, force: bool = False) -> None:
        """Re-render the history as chips, only when the readings changed.

        The page refreshes on every audio block: rebuilding identical chips
        at 20 Hz would churn widgets and drop the focus of the chip being
        played. `force` is for a language switch, where the labels change
        while the notes do not.
        """
        shown = tuple(self.session.history)
        self.label_history_empty.setVisible(not shown)
        self.history_row.setVisible(bool(shown))
        if shown == self._history_shown and not force:
            return
        self._history_shown = shown
        while self._history_layout.count() > 2:  # the two end stretches stay
            item = self._history_layout.takeAt(1)
            if item is None:  # the layout keeps its two end stretches
                break
            widget = item.widget()
            if widget is not None:
                # taking it out of the layout is not enough: an unparented
                # layout item keeps painting at its last geometry (measured:
                # a stale chip drew a 640x480 band over the page until the
                # next event-loop cleanup), so it leaves the widget tree now
                # Qt's own `setParent(None)` detaches the widget; the stub types
                # the argument as QWidget, so the None travels through a cast.
                widget.setParent(cast(QWidget, None))
                widget.deleteLater()
        self._chips = []
        for position, midi in enumerate(shown):
            chip = QPushButton(note_display(midi))
            chip.setMinimumHeight(26)
            chip.setStyleSheet(chip_style())
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(tr("ui finder history tooltip").format(note=note_display_pair(midi)))
            chip.clicked.connect(lambda _checked=False, pitch=midi: self._audition_note(pitch))
            self._history_layout.insertWidget(position + 1, chip)
            self._chips.append(chip)
        self._link_history_tab_order()

    def _link_history_tab_order(self) -> None:
        """Keep the Tab chain in task order as chips come and go.

        Qt's default chain follows widget CREATION order, so chips built
        after the piano would be reached after it — the history belongs
        between listening and the keyboard.
        """
        previous: QWidget = self.btn_toggle
        for chip in self._chips:
            QWidget.setTabOrder(previous, chip)
            previous = chip
        QWidget.setTabOrder(previous, self.keys)

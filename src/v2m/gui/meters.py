"""The live meters: accuracy trend, tuning needle, level bar, live readout."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt

from ..core.i18n import (
    format_number,
    note_display,
    note_display_pair,
    tr,
)
from . import widgets
from .qt_stubs import signal, widget_parent
from .widgets import (
    CENTER_CENTS,
    LEVEL_FULL_SCALE,
    LEVEL_GATE_COLOR,
    NEAR_CENTS,
    cents_deviation,
    level_bar_style,
    tuning_advice,
    tuning_color,
)


class AccuracyPlot(pg.QtWidgets.QWidget):
    """Chronological cents deviation of the take, one point per note.

    The history line above says WHICH note drifted and by how much; this
    plot says WHEN in the take it drifted. It reuses the meter's ±50-cent
    frame and the shared green/amber/red scale, so needle, key and plot read
    as one instrument. A painter widget: a few dozen points, a full repaint
    per refresh is cheap and stateless.

    A point carries its note's onset time, and clicking it seeks the piano
    roll there (`pointClicked`) — the plot is not just a summary, it is a
    way back into the take: drift at 0:42, click, hear what happened.
    """

    pointClicked = signal(float)  # onset time (s) of the clicked note

    def __init__(self, parent: pg.QtWidgets.QWidget | None = None):
        super().__init__(widget_parent(parent))
        self.setFixedHeight(96)
        self._points: list[tuple[int, float]] = []
        self._times: list[float] = []  # onset of each point (same order)

    def set_points(self, points, times=None) -> None:
        """(midi, mean |cents|) in singing order; [] clears to the empty state.

        `times` (onsets in seconds, same length) enables the click-to-seek;
        without it the plot stays a plain summary.
        """
        self._points = list(points)
        self._times = list(times) if times is not None else []
        self.update()

    def _index_at(self, x: float) -> int | None:
        """Index of the point under x (same geometry as the paint), else None."""
        n = len(self._points)
        if not n or len(self._times) != n:
            return None
        pad = 16.0
        ww = (self.width() - 2 * pad) / n
        if ww <= 0:
            return None
        i = int((x - pad) // ww)
        return i if 0 <= i < n else None

    def mousePressEvent(self, ev) -> None:  # noqa: N802 (Qt naming)
        pos = ev.position().x() if hasattr(ev, "position") else float(ev.x())
        i = self._index_at(pos)
        if i is not None:
            self.pointClicked.emit(self._times[i])

    def paintEvent(self, ev) -> None:  # noqa: N802 (Qt naming)
        from PyQt6.QtCore import QPointF, QRectF
        from PyQt6.QtGui import QColor, QPainter, QPen

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        # instrument frame, consistent with the reading surfaces
        p.setPen(QPen(QColor(widgets.BORDER), 1))
        p.setBrush(QColor(widgets.BG_CARD))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 10, 10)
        pad, top, bottom = 16.0, 10.0, 22.0  # bottom leaves room for names
        mid = (top + h - bottom) / 2
        span = (h - bottom - top) / 2
        # the meter's landmarks: ±25 guides and the ±10 in-tune zone
        p.setPen(QPen(QColor(230, 180, 80, 70), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(pad, mid - span * 0.5), QPointF(w - pad, mid - span * 0.5))
        p.drawLine(QPointF(pad, mid + span * 0.5), QPointF(w - pad, mid + span * 0.5))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(80, 210, 120, 26))
        p.drawRect(QRectF(pad, mid - span * 0.2, w - 2 * pad, span * 0.4))
        p.setPen(QPen(QColor(widgets.BORDER_SOFT), 1))
        p.drawLine(QPointF(pad, mid), QPointF(w - pad, mid))
        n = len(self._points)
        if n:
            ww = (w - 2 * pad) / n
            f = p.font()
            f.setPointSizeF(widgets.TYPE_CAPTION)
            for i, (midi, cents) in enumerate(self._points):
                c = max(-50.0, min(50.0, cents))
                x = pad + (i + 0.5) * ww
                y = mid - (c / 50.0) * span
                color = tuning_color(cents)
                p.setPen(QPen(QColor(*color), 0))
                p.setBrush(QColor(*color))
                p.drawEllipse(QPointF(x, y), 4.0, 4.0)
                if ww >= 34.0:  # room for a compact name under each point
                    p.setPen(QColor(widgets.TEXT_DIM))
                    p.setFont(f)
                    p.drawText(QPointF(x - ww / 2, h - 8), note_display(midi))
        p.end()


class TuningMeter(pg.QtWidgets.QWidget):
    """Horizontal ±50-cent meter: how far the sung pitch is from the note.

    A painter widget, not a gauge of bars: an intonation meter reads like the
    one on a tuner — a centered needle, green inside ±10 cents (in tune by
    every practical standard), fading to amber then red as the error grows.
    Height is fixed; the parent layout stretches it in width.
    """

    CENTER_ST = CENTER_CENTS / 100.0
    NEAR_ST = NEAR_CENTS / 100.0

    def __init__(self, parent: pg.QtWidgets.QWidget | None = None):
        super().__init__(widget_parent(parent))
        self.setFixedHeight(26)
        self._cents: float | None = None

    def sizeHint(self):  # noqa: N802 (Qt naming)
        """A gauge needs a readable span even where no layout stretches it.

        Centering a painter widget with no size hint gives it ZERO width
        (measured on the finder's answer card: the needle drew nothing).
        """
        from PyQt6.QtCore import QSize

        return QSize(340, self.height())

    def minimumSizeHint(self):  # noqa: N802 (Qt naming)
        from PyQt6.QtCore import QSize

        return QSize(180, self.height())

    def set_cents(self, cents: float | None) -> None:
        self._cents = None if cents is None or cents != cents else max(-50.0, min(50.0, cents))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        from PyQt6.QtCore import QPointF, QRectF
        from PyQt6.QtGui import QColor, QPainter, QPen

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        track = QRectF(6.0, h / 2 - 3.0, w - 12.0, 6.0)
        p.setPen(QPen(QColor(widgets.BORDER), 1.0))
        p.setBrush(QColor(widgets.BG_CARD))
        p.drawRoundedRect(track, 3.0, 3.0)
        # center tick: the target (the nearest piano note)
        p.setPen(QPen(QColor(widgets.TEXT_DIM), 1.6))
        p.drawLine(QPointF(w / 2, h / 2 - 8), QPointF(w / 2, h / 2 + 8))
        c = self._cents
        if c is not None:
            x = w / 2 + (c / 50.0) * (w / 2 - 10.0)
            color = tuning_color(c)
            p.setPen(QPen(QColor(*color), 0))
            p.setBrush(QColor(*color))
            p.drawEllipse(QPointF(x, h / 2), 5.0, 5.0)
            p.end()
            return
        p.end()


class LevelMeter(pg.QtWidgets.QWidget):
    """The mic level as one thin bar, the silence gate drawn on it.

    The bar makes the LEVEL visible and the gate mark makes the SILENCE
    DECISION visible: a fill that cannot reach the red mark is the mic
    saying "trop faible", not "rien entendu". No decay, no smoothing:
    the raw block RMS, redrawn per event (a width change on a QLabel is
    cheap at 20 Hz).

    The other end is just as decision-bearing: a block whose RMS reaches
    the rail (CLIP_THRESHOLD >= 0.95) turns the fill to the gate's red —
    "the input is clipping, turn the input DOWN". The 0.95 threshold is
    an ABSOLUTE: the WAV is PCM_16, the rail is physical, not a
    relative heuristic.
    """

    CLIP_THRESHOLD = 0.95
    HEIGHT = 8
    WIDTH_HINT = 120
    MIN_WIDTH = 80

    def __init__(self) -> None:
        super().__init__()
        # A plain QWidget does not paint a stylesheet background/border by
        # itself; without this the bar is transparent on its card.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._fill = pg.QtWidgets.QLabel(self)
        self._fill.hide()
        self._gate = pg.QtWidgets.QLabel(self)
        self._gate.setFixedWidth(2)
        self._gate_share = 0.04
        self._clipping = False
        self.setFixedHeight(self.HEIGHT)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        """Reapply the frame, fill and gate from the active palette.

        The frame's selector-less QSS also reaches its QLabel children, so
        both reset the inherited 1 px border: on the 2 px gate that border
        would replace its whole width and hide the red decision mark.
        """
        self.setStyleSheet(level_bar_style())
        self._fill.setStyleSheet(self._fill_stylesheet())
        self._gate.setStyleSheet(f"background: {LEVEL_GATE_COLOR}; border: none;")

    def _fill_stylesheet(self) -> str:
        colour = LEVEL_GATE_COLOR if self._clipping else widgets.NOTE_TEXT_COLOR
        return f"background: {colour}; border: none; border-radius: 2px;"

    def sizeHint(self):  # noqa: N802 (Qt naming)
        """A bar needs a visible span where a horizontal layout would give it 0."""
        from PyQt6.QtCore import QSize

        return QSize(self.WIDTH_HINT, self.height())

    def minimumSizeHint(self):  # noqa: N802 (Qt naming)
        from PyQt6.QtCore import QSize

        return QSize(self.MIN_WIDTH, self.height())

    def set_gate_rms(self, gate_rms: float, full_scale: float = LEVEL_FULL_SCALE) -> None:
        """Where the silence gate sits on the bar (fraction of full scale)."""
        self._gate_share = max(0.02, min(1.0, gate_rms / full_scale))
        self._place()

    def set_level(self, rms: float) -> None:
        share = max(0.0, min(1.0, rms / LEVEL_FULL_SCALE))
        if share <= 0.001:
            self._fill.hide()
            if self._clipping:
                # silence ends the clipping state: the next healthy block
                # must not inherit the rail's red
                self._clipping = False
                self._fill.setStyleSheet(self._fill_stylesheet())
            self._gate.raise_()
            return
        clipping = rms >= self.CLIP_THRESHOLD
        if clipping != self._clipping:
            # the gate's red: one red per bar, already a CSS string — the
            # clipping fill is the same "turn it down" family of signal
            self._clipping = clipping
            self._fill.setStyleSheet(self._fill_stylesheet())
        self._fill.show()
        self._fill.setFixedWidth(max(2, int(round(share * self.width()))))
        self._fill.setFixedHeight(self.height() - 2)
        self._fill.move(1, 1)
        self._fill.raise_()
        # The fill covers the whole bar at ordinary levels; the gate's decision
        # must stay readable ON it, so it is the last child raised.
        self._gate.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        self._gate.setFixedHeight(self.height())
        self._gate.move(int(round(self._gate_share * self.width())), 0)
        self._gate.raise_()


class LiveIndicator(pg.QtWidgets.QWidget):
    """Real-time display: current note, frequency, level and tuning meter."""

    def __init__(self, parent: pg.QtWidgets.QWidget | None = None):
        super().__init__(widget_parent(parent))
        lay = pg.QtWidgets.QHBoxLayout(self)
        left = pg.QtWidgets.QVBoxLayout()
        self.label_note = pg.QtWidgets.QLabel("")
        self.label_note.setStyleSheet(
            f"font-size: {widgets.TYPE_SECTION:g}pt; font-weight: bold; "
            f"color: {widgets.NOTE_TEXT_COLOR};"
        )
        self.label_note_state = pg.QtWidgets.QLabel("")
        self.label_note_state.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_hz = pg.QtWidgets.QLabel("")
        self.label_rms = pg.QtWidgets.QLabel("")
        self.label_input_state = pg.QtWidgets.QLabel("")
        self.label_input_state.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.tuning = TuningMeter()
        self.label_tuning = pg.QtWidgets.QLabel("")
        self._tuning_cents: float | None = None
        self._rms = 0.0
        self._has_note = False
        left.addWidget(self.label_note)
        left.addWidget(self.label_note_state)
        left.addWidget(self.label_hz)
        left.addWidget(self.tuning)
        left.addWidget(self.label_tuning)
        left.addWidget(self.label_rms)
        left.addWidget(self.label_input_state)
        lay.addLayout(left, stretch=1)
        # the CONFIRMED-note counter, BIG: "is the recognition following me?"
        # is the singer's first question, and the status line was too small to
        # answer it — a glance answers now. Updated by the same live tick that
        # renders the roll (one owner of the live rendering).
        right = pg.QtWidgets.QVBoxLayout()
        self.label_note_count = pg.QtWidgets.QLabel("0")
        self.label_note_count.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignRight)
        self.label_note_count.setStyleSheet(
            f"font-size: {widgets.TYPE_DISPLAY:g}pt; font-weight: bold; "
            f"color: {widgets.TEXT};"
        )
        self.label_count_unit = pg.QtWidgets.QLabel("")
        self.label_count_unit.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignRight)
        self.label_count_unit.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        right.addWidget(self.label_note_count)
        right.addWidget(self.label_count_unit)
        right.addStretch(1)
        lay.addLayout(right)
        self.retranslate()

    def set_note_count(self, count: int) -> None:
        self.label_note_count.setText(str(count))

    def retranslate(self) -> None:
        if not self._has_note:
            self.label_note.setText(tr("ui live note idle"))
        self.update_rms(self._rms)
        self.label_count_unit.setText(tr("ui live notes label"))
        self.label_tuning.setText(
            tuning_advice(self._tuning_cents) if self._tuning_cents is not None else ""
        )

    def update_note(self, midi_float: float | None, hz: float, cents: float | None = None) -> None:
        """Show the note; `cents` overrides the derived deviation.

        The name comes from the note's median (stable); the meter can take
        the instantaneous deviation instead — while practicing, correcting
        the pitch mid-note must move the needle NOW, not drown in the
        note-long average.
        """
        if midi_float is None or hz != hz:  # NaN check
            self._has_note = False
            self.label_note.setText(tr("ui live note idle"))
            self.label_hz.setText("")
            self.tuning.set_cents(None)
            self._tuning_cents = None
            self.label_tuning.clear()
            return
        nearest = int(round(midi_float))
        self._has_note = True
        self.label_note.setText(note_display_pair(nearest))
        self.label_hz.setText(f"{format_number(hz, 1)} Hz")
        # the sung pitch vs its NEAREST piano note, in cents — the number a
        # singer works with when practicing intonation
        deviation = cents_deviation(midi_float) if cents is None else cents
        self._tuning_cents = deviation if np.isfinite(deviation) else None
        self.tuning.set_cents(self._tuning_cents)
        self.label_tuning.setText(
            tuning_advice(self._tuning_cents) if self._tuning_cents is not None else ""
        )

    def set_input_state(self, key: str, **values: object) -> None:
        self.label_input_state.setText(tr(key).format(**values))

    def set_note_state(self, text: str) -> None:
        """The confirmation line under the note (page owns its wording)."""
        self.label_note_state.setText(text)

    def set_theme(self) -> None:
        """Refresh the local styles that are assembled when this view is built."""
        self.label_note.setStyleSheet(
            f"font-size: {widgets.TYPE_SECTION:g}pt; font-weight: bold; "
            f"color: {widgets.NOTE_TEXT_COLOR};"
        )
        self.label_input_state.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_note_state.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.label_note_count.setStyleSheet(
            f"font-size: {widgets.TYPE_DISPLAY:g}pt; font-weight: bold; "
            f"color: {widgets.TEXT};"
        )
        self.label_count_unit.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.tuning.update()
        self.update()

    def update_rms(self, rms: float) -> None:
        self._rms = rms
        if rms <= 0:
            self.label_rms.setText(tr("ui level idle"))
            return
        bars = int(min(1.0, rms * 20) * 20)
        self.label_rms.setText(tr("key level") + " : " + "█" * bars + "░" * (20 - bars))

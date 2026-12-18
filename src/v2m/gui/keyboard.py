"""The piano keyboard: the roll's reader, lit by the notes it hears."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt

from ..core.i18n import (
    note_display,
)
from . import widgets
from .qt_stubs import signal, widget_parent


class PianoView(pg.QtWidgets.QWidget):
    """Piano keyboard showing which notes are played — or being sung.

    Black keys are drawn over the whites; a key lights up in the accent
    color while its note sounds. `set_notes` indexes the detected notes by
    pitch and `set_playhead` lights the keys sounding at time `t`; the note
    finder calls `set_pressed` to light the keys it is hearing right now.

    The range is a parameter, so the finder can show the 88 keys of a piano
    instead of the three octaves the analysis view needs.
    """

    MIN_MIDI, MAX_MIDI = 48, 84  # 3 octaves around the middle register
    WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)
    SHARP_AFTER = (0, 2, 5, 7, 9)  # C, D, F, G, A are followed by a black key

    key_clicked = signal(int)

    def __init__(
        self,
        parent: pg.QtWidgets.QWidget | None = None,
        min_midi: int | None = None,
        max_midi: int | None = None,
    ):
        super().__init__(widget_parent(parent))
        self.min_midi = self.MIN_MIDI if min_midi is None else min_midi
        self.max_midi = self.MAX_MIDI if max_midi is None else max_midi
        self._whites = [
            m for m in range(self.min_midi, self.max_midi + 1) if m % 12 in self.WHITE_PCS
        ]
        self._spans: dict[int, list[tuple[float, float]]] = {}
        self._active: set[int] = set()
        self._active_colors: dict[int, tuple[int, int, int]] = {}
        self._keyboard_cursor: int | None = None
        self.setMinimumHeight(78)
        self.setCursor(pg.QtCore.Qt.CursorShape.PointingHandCursor)

    def set_range(self, min_midi: int, max_midi: int) -> None:
        """Show exactly this span, keeping what is sounding.

        The finder chooses its span explicitly (a singing range rather than
        the whole piano, where the keys are too narrow to name). Changing it
        must not move a key under the pointer: the keyboard is redrawn in
        place, the lit keys stay lit, and a staged cursor that falls outside
        the new span is dropped rather than slid to an edge nobody chose.
        """
        self.min_midi = int(min_midi)
        self.max_midi = int(max_midi)
        self._whites = [
            m for m in range(self.min_midi, self.max_midi + 1) if m % 12 in self.WHITE_PCS
        ]
        cursor = self._keyboard_cursor
        if cursor is not None and not self.min_midi <= cursor <= self.max_midi:
            self._keyboard_cursor = None
        self.update()

    def set_keyboard_cursor(self, midi: int | None) -> None:
        """Highlight the piano key chosen from the keyboard."""
        self._keyboard_cursor = midi
        self.update()

    @property
    def keyboard_cursor(self) -> int | None:
        """The pitch staged for Enter — the highlighted key itself."""
        return self._keyboard_cursor

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Publish the key under the pointer, checking black keys first."""
        if event.button() != pg.QtCore.Qt.MouseButton.LeftButton:
            return
        midi = self._midi_at(event.position().x(), event.position().y())
        if midi is not None:
            self.key_clicked.emit(midi)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """The keyboard's route: arrows stage a key, Enter publishes it.

        One convention for every owner of a `PianoView`: an arrow with
        nothing staged yet starts from middle C (clamped into this
        keyboard's range), the arrows step one semitone, Enter emits
        `key_clicked` for the staged key. The results page installs an
        event filter that stages the SELECTED note first and consumes the
        same keys, so it keeps its own semantics; this route is what a
        keyboard with no selection (the finder's) falls back on.
        """
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = -1 if key in (Qt.Key.Key_Left, Qt.Key.Key_Down) else 1
            current = self._keyboard_cursor
            if current is None:
                current = min(self.max_midi, max(self.min_midi, 60))
            self.set_keyboard_cursor(min(self.max_midi, max(self.min_midi, current + step)))
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._keyboard_cursor is not None:
                self.key_clicked.emit(self._keyboard_cursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """The staged key belongs to the focused keyboard: blur clears it."""
        self.set_keyboard_cursor(None)
        super().focusOutEvent(event)

    def _midi_at(self, x: float, y: float) -> int | None:
        """Map a keyboard position to its key; black keys overlay whites."""
        if not 0 <= x < self.width() or not 0 <= y < self.height():
            return None
        if not self._whites:
            return None
        white_width = self.width() / len(self._whites)
        black_width = white_width * 0.62
        if y < self.height() * 0.62:
            for index in range(len(self._whites) - 1):
                base = self._white_midi(index)
                if self._has_black_after(base):
                    left = (index + 1) * white_width - black_width / 2
                    if left <= x < left + black_width:
                        return base + 1
        index = min(len(self._whites) - 1, int(x / white_width))
        return self._white_midi(index)

    def set_notes(self, notes) -> None:
        """Index the detected notes by pitch: {midi: [(start, end), ...]}"""
        self._spans = {}
        for n in notes:
            self._spans.setdefault(n.midi, []).append((n.start, n.end))
        self.update()

    def set_playhead(self, t: float) -> None:
        """Light the keys sounding at time `t` (follows the player)."""
        self._active = {m for m, spans in self._spans.items() if any(s <= t < e for s, e in spans)}
        self._active_colors = {}
        self.update()

    def set_pressed(self, midis=None, colors=None) -> None:
        """Light exactly these keys, optionally with per-key RGB colors."""
        self._active = set(midis or ())
        self._active_colors = dict(colors or {})
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802 (Qt naming)
        from PyQt6.QtGui import QColor, QFontMetricsF, QPainter, QPen

        p = QPainter(self)
        w, h = self.width(), self.height()
        n_white = len(self._whites)
        ww = w / n_white
        # label a white key with its own name whenever the caption name FITS:
        # the labels take the caption step, so the widest one sets the floor
        f = p.font()
        f.setPointSizeF(widgets.TYPE_CAPTION)
        show_names = ww >= QFontMetricsF(f).horizontalAdvance("Sol4") + 4.0
        # white keys
        for i in range(n_white):
            midi = self._white_midi(i)
            x = i * ww
            key_on = midi in self._active
            face = (
                QColor(*self._active_colors[midi])
                if midi in self._active_colors
                else QColor(widgets.ACCENT)
                if key_on
                else QColor(widgets.KEY_WHITE)
            )
            p.fillRect(int(x), 0, int(ww) - 1, h, face)
            if key_on:
                # A lit key is drawn INSET, not just recoloured: a darker band
                # under its top edge reads as the key held down, the way the
                # roll's sounding bars carry a shadowed outline.
                p.fillRect(int(x) + 1, 1, max(1, int(ww) - 3), 3, face.darker(175))
            p.setPen(
                QPen(
                    QColor(widgets.ACCENT)
                    if midi == self._keyboard_cursor
                    else QColor(widgets.BORDER),
                    2 if midi == self._keyboard_cursor else 1,
                )
            )
            p.drawRect(int(x), 0, int(ww) - 1, h - 1)
        # black keys (drawn over)
        bw, bh = ww * 0.62, h * 0.62
        for i in range(n_white - 1):
            midi = self._white_midi(i)
            if self._has_black_after(midi):
                x = (i + 1) * ww - bw / 2
                key_on = midi + 1 in self._active
                face = (
                    QColor(*self._active_colors[midi + 1])
                    if midi + 1 in self._active_colors
                    else QColor(widgets.ACCENT_SOFT)
                    if key_on
                    else QColor(widgets.KEY_BLACK)
                )
                p.fillRect(int(x), 0, int(bw), int(bh), face)
                if key_on:
                    # The same inset as the white keys, one pixel shallower.
                    p.fillRect(int(x) + 1, 1, max(1, int(bw) - 2), 2, face.darker(160))
                # an outline keeps the ebony keys an OBJECT on the dark
                # theme, where their fill is all but the page's own color
                p.setPen(
                    QPen(
                        QColor(widgets.ACCENT)
                        if midi + 1 == self._keyboard_cursor
                        else QColor(widgets.BORDER),
                        2 if midi + 1 == self._keyboard_cursor else 1,
                    )
                )
                p.drawRect(int(x), 0, int(bw), int(bh))
        # note names on the white keys (all of them when they fit, else the Cs)
        p.setPen(QColor(widgets.KEY_LABEL))
        p.setFont(f)
        for i in range(n_white):
            midi = self._white_midi(i)
            if show_names or midi % 12 == 0:
                p.drawText(int(i * ww) + 2, h - 4, note_display(midi))
        # one frame around the instrument: the keyboard is an object in the
        # page, not a band of stripes running edge to edge
        p.setPen(QPen(QColor(widgets.BORDER), 1))
        p.setBrush(pg.QtCore.Qt.BrushStyle.NoBrush)
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()

    # keyboard mapping helpers -----------------------------------------
    def _white_midi(self, idx: int) -> int:
        """MIDI note of the idx-th white key of this keyboard."""
        return self._whites[idx]

    def _has_black_after(self, midi: int) -> bool:
        return midi % 12 in self.SHARP_AFTER and midi + 1 <= self.max_midi

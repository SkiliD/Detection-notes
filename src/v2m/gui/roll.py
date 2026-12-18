"""The note roll: the pitch/time grid a take is read and corrected on."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QItemSelection, QItemSelectionModel, Qt

from ..core.figures import short_label
from ..core.i18n import (
    format_number,
    note_display_pair,
)
from ..core.note_selection import NoteSelection
from . import widgets
from .qt_stubs import graphics_scene, plot_item, signal
from .widgets import (
    COMPARE_FILL,
    COMPARE_MOVED_FILL,
    HIGH_COLOR,
    LOW_COLOR,
    SILENCE_COLOR,
    figure_color,
    ink_plot,
)


class NotesTable(pg.QtWidgets.QTableWidget):
    """The results notes table: the ONE selection owner, keyboard-driven.

    The table already owned the selection (the roll renders it); the
    keyboard makes the whole take reachable without the mouse: Up/Down step
    one note, Home/End jump to the first/last, Shift extends the range, and
    Space asks for the cursor note's audition. These keys and the roll's
    arrow keys run the SAME Qt-free policy (`core.note_selection`) — the
    table stays the single owner, the roll a renderer of it.
    """

    audition_requested = signal(int)  # the cursor row to play alone

    def __init__(self, ncols: int, parent=None) -> None:
        super().__init__(0, ncols, parent)
        header = self.horizontalHeader()
        assert header is not None, "a table owns its header"
        header.setStretchLastSection(True)
        vertical = self.verticalHeader()
        assert vertical is not None, "a table owns its header"
        vertical.setVisible(False)
        self.setEditTriggers(pg.QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setMinimumHeight(78)
        self.setMaximumHeight(280)
        # focusable so the arrow keys steer the selection as soon as a row is
        # clicked (the same contract the roll carries)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Up/Down/Home/End move the selection; Space auditions the cursor."""
        key = event.key()
        if key == Qt.Key.Key_Space:
            row = self.currentRow()
            if row >= 0:
                self.audition_requested.emit(row)
                event.accept()
                return
        if self.rowCount() and key in (
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
            Qt.Key.Key_Home,
            Qt.Key.Key_End,
        ):
            self._move_cursor(
                key, extend=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            )
            event.accept()
            return
        super().keyPressEvent(event)

    def _move_cursor(self, key, extend: bool) -> None:
        """Move the selection cursor one row (Home/End jump to the ends).

        The shape of the range is `core.note_selection`'s decision; this
        adapter only reads the table's current state, applies the returned
        rows (SelectionBehavior is SelectRows) and leaves the current cell on
        the returned cursor. Shift keeps the FAR edge in the direction of
        travel, so 3–5 with the cursor on 3 Shift+Up is 2–5.
        """
        rows = self.rowCount()
        if rows == 0:
            return
        column = self.currentColumn()
        if column < 0:
            column = 0
        selected = sorted({i.row() for i in self.selectedIndexes()})
        current = self.currentRow()
        policy = NoteSelection.of(
            selected,
            cursor=current if current >= 0 else None,
            count=rows,
        )
        if key == Qt.Key.Key_Home:
            moved = policy.jump("home", rows, extend=extend)
        elif key == Qt.Key.Key_End:
            moved = policy.jump("end", rows, extend=extend)
        elif key == Qt.Key.Key_Up:
            moved = policy.step(-1, rows, extend=extend)
        else:
            moved = policy.step(1, rows, extend=extend)
        if moved.cursor is None:
            return
        self.setCurrentCell(moved.cursor, column)
        if moved.indices:
            model = self.model()
            selection = self.selectionModel()
            assert model is not None and selection is not None, (
                "a built table owns its model and its selection"
            )
            selection.select(
                QItemSelection(
                    model.index(moved.indices[0], 0),
                    model.index(moved.indices[-1], 0),
                ),
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )


class PitchAxis(pg.AxisItem):
    """Left axis of the roll: both names of every labelled note row.

    The pitch of a note is what a musician reads, and the keyboard below the
    roll says the same thing — raw numbers only force a conversion the ear
    has already made. Both spellings travel together (`note_display_pair`:
    'Do4 / C4', current language first), so readers can recognize either
    notation directly on the ordinate.

    The labelled rows are OCTAVE-ANCHORED. pyqtgraph's automatic spacing marks
    arbitrary semitone multiples — a take spanning 60..72 came out labelled
    D4 / E4 / F#4 / G#4 / C5, correct rows nobody counts from.
    `LABEL_STEPS` walks 1, 2, 3, 4, 6 semitones then whole octaves: every step
    divides or is divided by the octave, so the C rows are always in the
    labelled set, and the walk stops as soon as the rows sit `MIN_LABEL_PX`
    apart. The second level keeps a finer grid line (`MIN_TICK_PX` at least)
    and carries no text.
    """

    OCTAVE = 12.0
    MIN_LABEL_PX = 34.0  # one named row needs this much room to stay readable
    MIN_TICK_PX = 6.0  # grid lines closer than this read as a smear
    LABEL_STEPS = (1.0, 2.0, 3.0, 4.0, 6.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0)

    # The labelled level, set by tickSpacing right before pyqtgraph asks for
    # the strings (it calls tickStrings once per level with that level's own
    # spacing): naming the fine grid too would stack a label between two
    # labels. None (a direct call) names whatever it is given.
    _labelled: float | None = None

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph API)
        if self._labelled is not None and spacing != self._labelled:
            return [""] * len(values)
        return [note_display_pair(int(round(v))) for v in values]

    def tickSpacing(self, minVal, maxVal, size):  # noqa: N802 (pyqtgraph API)
        """Rows `MIN_LABEL_PX` apart, on a grid that includes every C row."""
        span = abs(maxVal - minVal)
        if span == 0 or size <= 0:
            return []
        per_st = size / span  # pixels of one semitone
        self._labelled = next(
            (step for step in self.LABEL_STEPS if per_st * step >= self.MIN_LABEL_PX),
            self.LABEL_STEPS[-1],
        )
        minor = 1.0
        while minor * 2 <= self._labelled and per_st * minor < self.MIN_TICK_PX:
            minor *= 2.0
        if minor >= self._labelled:
            return [(self._labelled, 0.0)]  # the labels are already the grid
        return [(self._labelled, 0.0), (minor, 0.0)]


class SecondAxis(pg.AxisItem):
    """The timeline's seconds, written in the window's language.

    pyqtgraph formats its own tick strings with `%.*f`, which writes a dot in
    every language: a French roll read "0.5 / 1.0" beside a French table
    reading "0,5 s / 1,0 s". The page's floor has ONE number formatter; this
    is the tick that calls it, so the painted seconds follow a language
    switch with every label around them.
    """

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph API)
        # The precision follows pyqtgraph's own spacing rule: whole seconds on
        # a wide view, then tenths, then hundredths as the view zooms in.
        digits = 0 if spacing >= 1.0 else (1 if spacing >= 0.1 else 2)
        return [format_number(v, digits) for v in values]


class PianoRoll(pg.PlotWidget):
    """Piano roll: rectangles = notes, curve = fine pitch.

    In "notation" mode each note is colored by its figure and carries a
    short label (R, B, N, C, DC, 3N, trailing dot = dotted).
    A playhead line tracks playback; double-click seeks (seek_requested).

    A SELECTABLE roll (the results page) also selects on the graph:
    a click picks one bar, Shift-click extends a contiguous range from
    the anchor, Ctrl/Cmd-click toggles one bar, and a click on empty
    space clears. Every gesture runs through `core.note_selection`, the
    SAME policy the notes table uses; the roll EMITS the result and the
    table remains the one selection owner, this widget only renders it.

    The emitted value is `(rows, cursor)`: a list alone cannot say which
    end of a range is the moving one, and a backward Shift must leave the
    table's current row on the new note, not on the old far edge.
    """

    seek_requested = signal(float)
    note_selection = signal(list, int)  # selected rows, cursor (-1 = cleared)
    audition_requested = signal(int)  # the cursor note to play alone
    # one dragged note (index, start_s, end_s, midi) — emitted ONCE at
    # release, only when something moved; the window owns the edit
    note_dragged = signal(int, float, float, int)

    MIDI_MIN, MIDI_MAX = 21, 108
    LIVE_SPAN = 10.0  # seconds of history kept visible during live capture
    LIVE_Y_MIN = 14.0  # minimum visible pitch band, in semitones

    def __init__(self, parent=None, *, selectable: bool = False):
        super().__init__(
            parent,
            axisItems={
                "left": PitchAxis(orientation="left"),
                "bottom": SecondAxis(orientation="bottom"),
            },
            enableMenu=False,
        )
        self.setBackground(widgets.BG_APP)
        ink_plot(self)
        plot_item(self).showGrid(x=True, y=True, alpha=0.12)
        self.set_axis_labels()  # titled by the window's retranslate()
        self._bar_items: list = []
        self._labels: list = []
        self._compare_items: list = []  # the final reading beside the captured one
        self._ghost_items: list = []  # the previous reading (a re-analysis diff)
        self._curve = None
        self._notation_mode = False
        self._last_notes: list = []
        self._rendered_figures: list = []
        self._selectable = selectable
        self._editable = False
        self._selection: list[int] = []
        # the moving end of a Shift range: the table's current row, pushed
        # with the selection; a list alone cannot say which end it is
        self._selection_cursor: int | None = None
        # an EDITABLE roll drags the pressed bar instead of extending the
        # selection: (index, mode, grab_t, grab_m, orig_start, orig_end,
        # orig_midi) — mode 'move' slides the whole bar, 'resize' drags
        # its right edge; pitch rides along in whole semitones
        self._note_drag: tuple | None = None
        # the note a Shift-click extends FROM (the last single-note choice,
        # made here or in the notes table)
        self._selection_anchor: int | None = None
        self._press_pos: tuple[float, float] | None = None  # empty press: click vs pan
        self._pan_moved = False
        self._live_span = self.LIVE_SPAN
        self._live_preview = None
        self._live_preview_midi: int | None = None
        self._live_band: tuple[float, float] | None = None
        self.setLimits(xMin=0)
        # arrow keys navigate the selection on a selectable roll, so the
        # roll must be able to take focus when a bar is pressed
        self.setFocusPolicy(pg.QtCore.Qt.FocusPolicy.StrongFocus)
        # playhead: an orange vertical line + a marker on the notes
        self._play_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen((255, 150, 60), width=1.6)
        )
        self._play_line.hide()
        self.addItem(self._play_line)
        self._play_marker = pg.TextItem("▶", color=(255, 150, 60), anchor=(0.5, 1.0))
        self._play_marker.hide()
        self.addItem(self._play_marker)
        graphics_scene(self).sigMouseClicked.connect(self._on_click)

    def set_axis_labels(self, note: str = "", time: str = "") -> None:
        """Axis titles in the current language, and in seconds on the bottom.

        The pitch axis prints note NAMES (`PitchAxis`); these two titles are
        the only other text in the plot, so they follow the language like
        every label — and `tr()` is only safe after `set_language`, hence a
        `retranslate()` call rather than a default at construction.
        """
        item = plot_item(self)
        item.setLabel("left", note, color=widgets.TEXT_DIM)
        item.setLabel("bottom", time, units="s", color=widgets.TEXT_DIM)

    def retheme(self) -> None:
        """Re-ink this roll from the current palette, keeping what it holds.

        A theme switch replaces the shared tokens behind every brush, pen and
        axis string, and the roll paints from them: the SAME notes are
        re-rendered (a forced rebuild, not a diff), and the live preview and
        the selection are redrawn with them. The roll owns that knowledge, so
        no window has to reach into `_last_notes` or `_render_selection`.
        """
        self.setBackground(widgets.BG_APP)
        ink_plot(self)
        self.set_notes(self._last_notes, force=True)
        self.set_live_preview(self._live_preview)
        self._render_selection()

    def _move_playhead(self, t: float) -> None:
        """Place the playhead line + marker on the timeline and show them."""
        self._play_line.setPos(t)
        self._play_marker.setPos(t, 109.0)
        self._play_line.show()
        self._play_marker.show()

    def set_playhead(self, t: float, follow: bool = True) -> None:
        """Move the playhead; with `follow`, scroll the view along with it.

        `follow=False` (a seek) moves the playhead only: scrolling there too
        would yank the view away from what the user just clicked.
        """
        self._move_playhead(t)
        vb = plot_item(self).vb
        (x0, x1), _ = vb.viewRange()
        if follow and not (x0 <= t <= x1):
            span = x1 - x0
            vb.setXRange(max(0.0, t - span * 0.1), t + span * 0.9, padding=0)

    def hide_playhead(self) -> None:
        self._play_line.hide()
        self._play_marker.hide()

    # --------------------------------------------------------------- live
    def begin_live(self, span: float | None = None) -> None:
        """Reset the roll for a live take: empty timeline, fixed-width window."""
        self._live_span = span or self.LIVE_SPAN
        self.set_live_preview(None)
        self._clear_notes()
        self._last_notes = []
        self._move_playhead(0.0)
        plot_item(self).vb.setXRange(0.0, self._live_span, padding=0)
        self._live_band = None
        self.set_live_pitch_range([48, 84])  # default frame, refined while singing

    def set_live_cursor(self, t: float) -> None:
        """Live capture: scroll a fixed-width window so the cursor stays visible."""
        self._move_playhead(t)
        span = self._live_span
        x1 = t + span * 0.12  # a little look-ahead so the cursor is not at the edge
        plot_item(self).vb.setXRange(max(0.0, x1 - span), x1, padding=0)

    def set_live_pitch_range(self, midis) -> None:
        """Frame the live view on the pitches actually being sung.

        Y auto-range would follow every octave error of the live pitch
        cloud and squash the roll into a sliver; a stable band around the
        segmented notes keeps the follow readable.
        """
        vals = [int(m) for m in midis]
        if not vals:
            return
        lo, hi = float(min(vals) - 4), float(max(vals) + 4)
        if hi - lo < self.LIVE_Y_MIN:
            mid = (lo + hi) / 2
            lo, hi = mid - self.LIVE_Y_MIN / 2, mid + self.LIVE_Y_MIN / 2
        band = (max(float(self.MIDI_MIN), lo), min(float(self.MIDI_MAX), hi))
        if band == self._live_band:
            return  # nothing moved: leave the view alone
        self._live_band = band
        plot_item(self).vb.setYRange(band[0], band[1], padding=0)

    def set_live_preview(self, note) -> None:
        """Draw the note being sung right now (created once, then updated).

        Notes only enter the segmenter's list when they end, so without this
        preview a long note stays invisible until it is over.
        """
        if note is None:
            if self._live_preview is not None:
                self._live_preview.hide()
            return
        if self._live_preview is None:
            self._live_preview = pg.BarGraphItem(
                x0=[note.start],
                x1=[note.end],
                y0=[note.midi - 0.4],
                y1=[note.midi + 0.4],
                brush=(255, 200, 110, 170),
                pen=pg.mkPen(None),
            )
            self.addItem(self._live_preview)
            self._live_preview_midi = note.midi
        elif note.midi != self._live_preview_midi:
            self._live_preview.setOpts(y0=[note.midi - 0.4], y1=[note.midi + 0.4])
            self._live_preview_midi = note.midi
        self._live_preview.setOpts(x0=[note.start], x1=[note.end])
        self._live_preview.show()

    def _on_click(self, event) -> None:
        """Click in the plot seeks the playhead via the double-click hook."""
        if event.double():
            pos = event.scenePos()
            if self.sceneBoundingRect().contains(pos):
                t = plot_item(self).vb.mapSceneToView(pos).x()
                if t >= 0:
                    self.seek_requested.emit(float(t))

    # ------------------------------------------------------- note selection
    def _note_at(self, t: float, midi: float, tol: float = 0.6) -> int | None:
        """Index of the note under (time, pitch); nearest pitch on ties.

        A bar spans midi ±0.4, so `tol` is the pick margin in semitones:
        the event path widens it to a few SCREEN pixels at the current
        zoom (zoomed out, a bar shrinks below its own half-height), while
        the default keeps hit-testing exact.
        """
        best: int | None = None
        best_d: float | None = None
        for i, n in enumerate(self._last_notes):
            if not (n.start <= t <= n.end):
                continue
            d = abs(midi - n.midi)
            if d <= tol and (best_d is None or d < best_d):
                best, best_d = i, d
        return best

    def _hit(self, event) -> int | None:
        """The note under the event, tolerance scaled to the view's zoom."""
        vb = plot_item(self).vb
        data = vb.mapSceneToView(self.mapToScene(event.position().toPoint()))
        (_x0, _x1), (y0, y1) = vb.viewRange()
        per_px = (y1 - y0) / max(1, vb.height())
        return self._note_at(float(data.x()), float(data.y()), tol=max(0.6, per_px * 8))

    def set_selection(self, indices, cursor: int | None = None) -> None:
        """Highlight the selected bars — the notes TABLE's selection, rendered.

        The page calls this when the table's selection changes; a roll
        gesture instead EMITS `note_selection` so the table applies it —
        one selection (the table), two views, no mirrored state here.

        `cursor` is the table's current row (the moving end of a Shift
        range). A SINGLE row chosen in the table becomes the anchor a later
        Shift-click on the graph extends from; a multi-note selection says
        nothing about which note the singer last picked, so it leaves the
        anchor alone.

        On a non-selectable roll (the live page has no table) nothing is
        ever highlighted: `selectable` gates BOTH directions.
        """
        if not self._selectable:
            return
        selection = NoteSelection.of(
            indices,
            cursor=cursor,
            anchor=self._selection_anchor,
            count=len(self._last_notes) or None,
        )
        if not selection.indices:
            # an empty selection has no cursor: the table's current row may
            # still be the old one, but the next arrow must ENTER at an end
            selection = NoteSelection((), None, selection.anchor)
        self._selection = list(selection.indices)
        self._selection_cursor = selection.cursor
        if len(self._selection) == 1:
            self._selection_anchor = self._selection[0]
        self._render_selection()

    def set_selectable(self, enabled: bool) -> None:
        """Turn graph selection on or off (the live page's take lifecycle).

        The results page builds its roll selectable and never changes it;
        the live roll starts frozen out and becomes selectable only when a
        capture has STOPPED — the closed notes are then explorable, and
        starting the next take clears whatever was picked.
        """
        if enabled == self._selectable:
            return
        self._selectable = enabled
        self._selection = []
        self._selection_cursor = None
        self._selection_anchor = None
        self._press_pos = None
        self._note_drag = None
        self._render_selection()  # any highlight goes back to the own colors

    def set_editable(self, enabled: bool) -> None:
        """Turn bar-dragging on or off (an EDITABLE roll moves its notes).

        Only the results page's roll is editable: a drag there becomes ONE
        recorded edit through the window. The live review roll stays
        pick-only — its notes describe the CAPTURED take, the edit history
        belongs to the final reading.
        """
        self._editable = bool(enabled)
        if not self._editable:
            self._note_drag = None

    def _render_selection(self) -> None:
        """Rebrush only the bars whose state changed (a click on a big
        take must not repaint 3000 pictures) — the RAW color goes into
        `opts["brush"]`, exactly as `_add_note` stores it.
        """
        chosen = set(self._selection)
        for i, item in enumerate(self._bar_items):
            if i >= len(self._last_notes):
                break  # defensive: bars and notes are built together
            want = widgets.ACCENT if i in chosen else self._color_for(self._last_notes[i])
            item.setOpts(brush=want, pen=self._pen_for(self._last_notes[i], i in chosen))

    def _selection_value(self) -> NoteSelection:
        """The roll's current rows as the policy's value."""
        return NoteSelection.of(
            self._selection,
            cursor=self._selection_cursor,
            anchor=self._selection_anchor,
            count=len(self._last_notes) or None,
        )

    def _emit_selection(self, indices, cursor: int | None = None) -> None:
        """Publish a gesture's selection and its cursor (silent if unchanged).

        ONE signal carries both facts: the page cannot apply rows from a
        gesture whose cursor arrived on another channel, so the moving end
        of a backward Shift always reaches the table's current row.
        """
        rows = sorted({int(i) for i in indices})
        if cursor is None:
            cursor = rows[-1] if rows else None
        if rows == self._selection and cursor == self._selection_cursor:
            return
        self._selection = rows
        self._selection_cursor = cursor
        self._render_selection()
        self.note_selection.emit(list(rows), cursor if cursor is not None else -1)

    def _move_selection(self, step: int, extend: bool = False) -> None:
        """Walk the selection note by note with the arrow keys.

        A plain arrow moves a SINGLE-note cursor to the next/previous note
        in time order (the ends hold, no wrap); with nothing selected the
        first arrow enters at the near end. Shift+arrow uses the SAME policy
        as the notes table: it keeps the far edge of the current range and
        moves the cursor one note toward the arrow, so 3–5 with the cursor on
        3 Shift+Left becomes 2–5 instead of the old 2–3. The roll stays a
        renderer: it EMITS the result, exactly like a click, so the table
        keeps owning the selection.
        """
        count = len(self._last_notes)
        if count == 0:
            return
        selection = self._selection_value().step(step, count, extend=extend)
        self._selection_anchor = selection.anchor
        self._emit_selection(selection.indices, selection.cursor)

    def _selection_for_press(self, idx: int, modifiers) -> tuple[NoteSelection, bool]:
        """The selection a press on `idx` means, and whether it was PLAIN.

        A plain click picks that note alone; Shift-click extends a
        CONTIGUOUS range from the anchor (the last single-note choice);
        Ctrl-click (Cmd on macOS) adds or removes that one note and leaves
        the rest alone. This is the selection convention every editor and
        list shares — dragging across bars no longer selects, because on
        this roll a drag means something else (moving a bar).

        `plain` is returned because ONLY a plain press may start a bar
        move: a modifier is a selection gesture, never an edit.
        """
        ctrl_mod = (
            pg.QtCore.Qt.KeyboardModifier.ControlModifier
            | pg.QtCore.Qt.KeyboardModifier.MetaModifier
        )
        ctrl = bool(modifiers & ctrl_mod)
        shift = bool(modifiers & pg.QtCore.Qt.KeyboardModifier.ShiftModifier)
        count = len(self._last_notes)
        selection = self._selection_value().press(
            idx, count, extend=shift, toggle=ctrl
        )
        return selection, not (ctrl or shift)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Press on a bar selects it; a plain drag on an editable roll moves it.

        A press on EMPTY space stays pyqtgraph's own gesture — the view
        keeps panning the timeline — and its click (no movement) clears
        the selection. On a non-selectable roll (the live page) every
        event passes through untouched. On an editable roll a PLAIN drag
        moves the bar; a press with Shift or Ctrl/Cmd selects instead and
        never starts a move.
        """
        if self._selectable and event.button() == pg.QtCore.Qt.MouseButton.LeftButton:
            idx = self._hit(event)
            if idx is not None:
                self._press_pos = None
                self.setFocus()  # so the arrow keys steer the selection next
                selection, plain = self._selection_for_press(idx, event.modifiers())
                self._selection_anchor = selection.anchor
                self._emit_selection(selection.indices, selection.cursor)
                if self._editable and plain:
                    t, m = self._view_at(event)
                    self._begin_note_drag(idx, t, m)
                event.accept()
                return
            self._press_pos = (event.position().x(), event.position().y())
            self._pan_moved = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._note_drag is not None:
            t, m = self._view_at(event)
            self._preview_note_drag(t, m)
            event.accept()
            return
        if self._press_pos is not None:
            x0, y0 = self._press_pos
            if abs(event.position().x() - x0) + abs(event.position().y() - y0) > 4:
                self._pan_moved = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() == pg.QtCore.Qt.MouseButton.LeftButton:
            if self._note_drag is not None:
                t, m = self._view_at(event)
                self._end_note_drag(t, m)
                event.accept()
                return
            clicked_empty = self._press_pos is not None and not self._pan_moved
            self._press_pos = None
            if clicked_empty:
                self._emit_selection([])  # a click on empty space clears
        super().mouseReleaseEvent(event)

    # --------------------------------------------------------- note dragging
    def _view_at(self, event) -> tuple[float, float]:
        """The event's position in DATA coordinates (seconds, midi)."""
        vb = plot_item(self).vb
        data = vb.mapSceneToView(self.mapToScene(event.position().toPoint()))
        return float(data.x()), float(data.y())

    def _begin_note_drag(self, idx: int, t: float, m: float) -> None:
        """Arm the bar drag: MOVE anywhere on the bar, RESIZE its last quarter.

        The quarter is of the BAR's own duration (view-independent), so the
        grab zone stays honest at every zoom level.
        """
        n = self._last_notes[idx]
        mode = "resize" if t >= n.start + 0.75 * (n.end - n.start) else "move"
        self._note_drag = (
            idx,
            mode,
            float(t),
            float(m),
            float(n.start),
            float(n.end),
            int(n.midi),
            self._label_for_bar(idx),
        )

    def _label_for_bar(self, idx: int):
        """The figure label riding this bar, found by its stored position."""
        n = self._last_notes[idx]
        x, y = (n.start + n.end) / 2 - 0.03, n.midi + 0.45
        for lbl in self._labels:
            pos = lbl.pos()
            if abs(pos.x() - x) < 0.05 and abs(pos.y() - y) < 0.6:
                return lbl
        return None

    def _dragged_geometry(self, t: float, m: float) -> tuple[int, float, float, int]:
        """The clamped (index, start, end, midi) for the drag at (t, m).

        The clamp mirrors the core's `move_note` bounds exactly — inside
        the take, clear of the neighbours, positive duration, piano pitch —
        so a preview the edit would refuse never reaches the singer's eye.
        """
        # the drag state machine is bounded (`_note_drag` is armed on press
        # and cleared on release) — the unpacking asserts it for the type
        # checker without re-deriving the bounds
        assert self._note_drag is not None
        idx, mode, grab_t, grab_m, o_start, o_end, o_midi, _lbl = self._note_drag
        notes = self._last_notes
        dt = t - grab_t
        prev_end = notes[idx - 1].end if idx > 0 else 0.0
        next_start = notes[idx + 1].start if idx + 1 < len(notes) else float("inf")
        if mode == "resize":
            start = o_start
            end = min(max(o_end + dt, start + 0.02), max(next_start, start + 0.02))
        else:
            # a MOVE keeps the duration: the onset slides inside the gap
            # the neighbours leave, and a too-narrow gap means no move
            dur = o_end - o_start
            lo, hi = prev_end, next_start - dur
            if lo > hi:
                start, end = o_start, o_end
            else:
                start = min(max(o_start + dt, lo), hi)
                end = start + dur
        midi = int(min(108, max(21, o_midi + round(m - grab_m))))
        return idx, start, end, midi

    def _preview_note_drag(self, t: float, m: float) -> None:
        """Move the bar (and its figure label) with the pointer — a preview:
        the roll never touches the real notes, the window owns the edit."""
        assert self._note_drag is not None
        idx, _mode, _gt, _gm, o_start, o_end, o_midi, lbl = self._note_drag
        _idx, start, end, midi = self._dragged_geometry(t, m)
        item = self._bar_items[idx]
        item.setOpts(x0=[start], x1=[end], y0=[midi - 0.4], y1=[midi + 0.4])
        if lbl is not None:
            lbl.setPos((start + end) / 2 - 0.03, midi + 0.45)

    def _end_note_drag(self, t: float, m: float) -> None:
        """Release: put the bar back on the real note, publish ONE move.

        The window's edit re-renders the roll from the changed notes; if
        the release is a no-op (nothing moved) the restore alone undoes
        the preview, so the roll never disagrees with `_last_notes`.
        """
        assert self._note_drag is not None
        idx, _mode, _gt, _gm, o_start, o_end, o_midi, lbl = self._note_drag
        _idx, start, end, midi = self._dragged_geometry(t, m)
        self._bar_items[idx].setOpts(x0=[o_start], x1=[o_end], y0=[o_midi - 0.4], y1=[o_midi + 0.4])
        if lbl is not None:
            lbl.setPos((o_start + o_end) / 2 - 0.03, o_midi + 0.45)
        self._note_drag = None
        if (start, end, midi) != (o_start, o_end, o_midi):
            self.note_dragged.emit(idx, float(start), float(end), int(midi))

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Left/Right step the selection note by note (Shift extends).

        Only a selectable roll with notes reacts; every other key falls
        through to pyqtgraph's own handling.
        """
        if (
            self._selectable
            and self._last_notes
            and event.key()
            in (
                pg.QtCore.Qt.Key.Key_Left,
                pg.QtCore.Qt.Key.Key_Right,
            )
        ):
            self._move_selection(
                -1 if event.key() == pg.QtCore.Qt.Key.Key_Left else 1,
                extend=bool(event.modifiers() & pg.QtCore.Qt.KeyboardModifier.ShiftModifier),
            )
            event.accept()
            return
        if self._selectable and event.key() == pg.QtCore.Qt.Key.Key_Space and self._selection:
            # Space auditions the CURSOR note (the moving edge of the range,
            # which a backward Shift leaves at the START)
            cursor = self._selection_cursor
            if cursor is None or cursor not in self._selection:
                cursor = self._selection[-1]
            self.audition_requested.emit(cursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def set_notation_mode(self, enabled: bool) -> None:
        if enabled == self._notation_mode:
            return  # idempotent: live mode re-checks on every note-on
        self._notation_mode = enabled
        if self._last_notes:
            self.set_notes(self._last_notes, force=True)  # recolor every bar

    def set_notes(self, notes, force: bool = False) -> None:
        notes = list(notes)
        # fast path for the live scroll: the list only grows, so append the
        # new bars instead of rebuilding every Qt item on each note event.
        # Figures are labeled in place after the fact, so the shared prefix
        # must be unchanged AND still carry the figures already rendered.
        n_old = len(self._last_notes)
        figures = [n.figure for n in notes]
        if (
            not force
            and n_old
            and len(notes) >= n_old
            and all(a is b for a, b in zip(self._last_notes, notes[:n_old], strict=True))
            and figures[:n_old] == self._rendered_figures
        ):
            for n in notes[n_old:]:
                self._add_note(n)
            self._last_notes = notes
            self._rendered_figures = figures
            return
        self._last_notes = notes
        self._clear_notes()
        for n in notes:
            self._add_note(n)
        self._rendered_figures = figures
        self._render_selection()  # a rebuild keeps the table's selection visible

    def _color_for(self, n) -> tuple:
        """The bar's own color: figure in notation mode, confidence ramp else."""
        return figure_color(n.figure) if self._notation_mode else self._color_for_conf(n.confidence)

    def _pen_for(self, n, selected: bool):
        """The bar's outline: selection first, then the published doubt.

        ONE rule for the two writers (`_add_note` at build time and
        `_render_selection` on every selection change): a doubt cue set only
        at build time was erased by the first repaint. A real QPen, not
        `mkPen` — BarGraphItem normalises the latter back to NoPen (measured).
        """
        if selected:
            return pg.mkPen(widgets.TEXT, width=3)
        if getattr(n, "voice_doubt", False):
            return pg.QtGui.QPen(
                pg.QtGui.QColor(217, 167, 108, 220), 1.2, pg.QtCore.Qt.PenStyle.DashLine
            )
        return pg.mkPen(None)

    def _add_note(self, n) -> None:
        item = pg.BarGraphItem(
            x0=[n.start],
            x1=[n.end],
            y0=[n.midi - 0.4],
            y1=[n.midi + 0.4],
            brush=self._color_for(n),
            pen=self._pen_for(n, False),
        )
        self.addItem(item)
        self._bar_items.append(item)
        # label only when the bar is wide enough to carry it
        if self._notation_mode and n.figure and (n.end - n.start) > 0.12:
            lbl = pg.TextItem(short_label(n.figure), color=(235, 235, 235))
            lbl.setPos((n.start + n.end) / 2 - 0.03, n.midi + 0.45)
            self.addItem(lbl)
            self._labels.append(lbl)

    def set_pitch_curve(self, track) -> None:
        if self._curve is not None:
            self.removeItem(self._curve)
            self._curve = None
        if track is None:
            return
        with np.errstate(invalid="ignore"):
            midi = 69.0 + 12.0 * np.log2(np.asarray(track.hz, dtype=float) / 440.0)
        self._curve = self.plot(
            np.asarray(track.times, dtype=float),
            midi,
            pen=pg.mkPen((255, 210, 120, 160), width=1.0),
            connect="finite",  # NaN gaps break the line instead of plunging
        )

    def _color_for_conf(self, conf: float) -> tuple:
        """Interpolate the confidence ramp; near-silence stays gray."""
        if conf <= 0.05:
            return SILENCE_COLOR + (180,)
        conf = min(1.0, max(0.0, conf))
        r = int(LOW_COLOR[0] + (HIGH_COLOR[0] - LOW_COLOR[0]) * conf)
        g = int(LOW_COLOR[1] + (HIGH_COLOR[1] - LOW_COLOR[1]) * conf)
        b = int(LOW_COLOR[2] + (HIGH_COLOR[2] - LOW_COLOR[2]) * conf)
        return (r, g, b, 220)

    def set_comparison_notes(self, notes, moved=None) -> None:
        """Draw a SECOND reading BESIDE the captured one (live vs final).

        The live/final gap is shown side by side, not as an outline: every
        final note is drawn as a translucent bar at ITS OWN pitch, on the
        same timeline as the captured bars — a note the offline pass moved
        reads as two bars at two heights, in one glance. The notes the single
        matching policy (`core.compare.match`) flagged carry the solid widgets.ACCENT
        so the eye lands on them first; `moved` is the set of indices into
        `notes` (the final reading).

        The overlay belongs to the CURRENT roll: `_clear_notes` (a rebuild, a
        new take) drops it with the bars it annotates.
        """
        self.clear_comparison()  # idempotent: ONE overlay per reading
        chosen = set(moved or ())
        for i, n in enumerate(notes):
            is_moved = i in chosen
            item = pg.BarGraphItem(
                x0=[n.start],
                x1=[n.end],
                y0=[n.midi - 0.4],
                y1=[n.midi + 0.4],
                brush=pg.mkBrush(COMPARE_MOVED_FILL if is_moved else COMPARE_FILL),
                pen=pg.mkPen(widgets.ACCENT if is_moved else None),
            )
            item.setZValue(1)  # over the captured bars: a translucent tint
            self.addItem(item)
            self._compare_items.append(item)

    def clear_comparison(self) -> None:
        """Drop the other reading's overlay (a new reading replaces it)."""
        for it in self._compare_items:
            self.removeItem(it)
        self._compare_items = []

    def set_ghost_notes(self, ghost_notes, changed_afters=tuple(), near_afters=tuple()) -> None:
        """Draw the PREVIOUS reading as translucent ghost bars (a re-diff).

        `ghost_notes` carry (start, end, midi) snapshots of the OLD reading;
        `changed_afters`/`near_afters` are the AFTER-note indices whose
        pair is 'changed'/'near', accented so the eye lands on the
        differences first. The overlay belongs to the CURRENT roll:
        `_clear_notes` (a rebuild, a new take) drops it with the bars it
        annotates, exactly like the live/final comparison.
        """
        self.clear_ghost_notes()  # idempotent: ONE diff overlay per reading
        changed = set(changed_afters)
        near = set(near_afters)
        for g in ghost_notes:
            item = pg.BarGraphItem(
                x0=[g[0]],
                x1=[g[1]],
                y0=[g[2] - 0.4],
                y1=[g[2] + 0.4],
                brush=pg.mkBrush(widgets.GHOST_FILL),
                pen=pg.mkPen(None),
            )
            item.setZValue(1)
            self.addItem(item)
            self._ghost_items.append(item)
        for idx in changed | near:
            item = pg.BarGraphItem(
                x0=[self._last_notes[idx].start],
                x1=[self._last_notes[idx].end],
                y0=[self._last_notes[idx].midi - 0.4],
                y1=[self._last_notes[idx].midi + 0.4],
                brush=pg.mkBrush(
                    widgets.GHOST_CHANGED_FILL if idx in changed else widgets.GHOST_NEAR_FILL
                ),
                pen=pg.mkPen(None),
            )
            item.setZValue(2)
            self.addItem(item)
            self._ghost_items.append(item)

    def clear_ghost_notes(self) -> None:
        """Drop the previous-reading overlay (a new reading replaces it)."""
        for it in self._ghost_items:
            self.removeItem(it)
        self._ghost_items = []

    def _clear_notes(self) -> None:
        for it in self._bar_items:
            self.removeItem(it)
        for it in self._labels:
            self.removeItem(it)
        for it in self._compare_items:
            self.removeItem(it)
        for it in self._ghost_items:
            self.removeItem(it)
        self._bar_items = []
        self._labels = []
        self._note_drag = None  # the dragged bar no longer exists
        self._compare_items = []
        self._ghost_items = []
        self._rendered_figures = []

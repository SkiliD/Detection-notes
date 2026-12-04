"""One note-selection policy, with no Qt and no widgets.

The results page has ONE selection, as a value: sorted rows, a cursor and
the last plain pick. The table and the roll translate Qt events into
`step`/`jump`/`press` and paint the returned value; neither owns a second
rule.

A Shift step keeps the FAR edge of the current range in the direction of
travel and moves the other end to the new note: moving up fixes
`indices[-1]`, moving down fixes `indices[0]`. This is the table's rule, so
a 3–5 range with the cursor on 3 Shift+Up is 2–5. A click with Shift extends
from the last plain pick (the anchor); Ctrl/Cmd toggles one note.

The widgets translate a Qt event into one of these value-returning calls and
paint the returned state. This module never reads a row, a bar, a focus or a
modifier: a policy bug is a unit test, not a widget test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

Edge = Literal["home", "end"]


@dataclass(frozen=True)
class NoteSelection:
    """A sorted set of note rows, its cursor and the last plain pick.

    `cursor` is the note the next plain step leaves from — the moving end of a
    Shift range. `anchor` is the note a Shift-click extends from; a range
    selection does not move it. `indices` is always sorted and unique.
    """

    indices: tuple[int, ...] = ()
    cursor: int | None = None
    anchor: int | None = None

    @classmethod
    def of(
        cls,
        indices: Iterable[int],
        *,
        cursor: int | None = None,
        anchor: int | None = None,
        count: int | None = None,
    ) -> NoteSelection:
        """Normalize a widget's rows into the policy's value.

        A row outside `[0, count)` is dropped rather than clamped: a stale
        table row is a stale fact, not a note at the edge. `cursor` and
        `anchor` may point outside the selected set (a Ctrl-click that removed
        the cursor's note still leaves a sensible place to continue from).
        """
        rows = sorted({int(i) for i in indices})
        if count is not None:
            rows = [i for i in rows if 0 <= i < count]
            if cursor is not None and not 0 <= cursor < count:
                cursor = None
            if anchor is not None and not 0 <= anchor < count:
                anchor = None
        if cursor is None and rows:
            cursor = rows[-1]
        return cls(tuple(rows), cursor, anchor)

    @property
    def empty(self) -> bool:
        """True when no note is selected."""
        return not self.indices

    def step(self, delta: int, count: int, *, extend: bool = False) -> NoteSelection:
        """Move the cursor one note, or extend the range toward that note.

        A plain step selects the single target. With Shift, the range keeps
        the edge AWAY from the direction of travel and moves the near edge:
        this is exactly `NotesTable._move_cursor`'s rule, so a backward step
        from 3–5 (cursor 3) gives 2–5, not 2–3. The ends hold; no wrap.
        """
        if count <= 0:
            return self
        current = self.cursor
        if current is None and not self.indices:
            # entering from nothing: the first plain arrow picks the near
            # end, it does not step PAST it (the roll's long-standing entry)
            target = 0 if delta > 0 else count - 1
            return NoteSelection((target,), target, target)
        if current is None:
            current = 0 if delta > 0 else count - 1
        target = max(0, min(count - 1, current + delta))
        if extend and self.indices:
            fixed = self.indices[0] if delta > 0 else self.indices[-1]
            lo, hi = sorted((fixed, target))
            return NoteSelection(tuple(range(lo, hi + 1)), target, self.anchor)
        return NoteSelection((target,), target, target)

    def jump(self, edge: Edge, count: int, *, extend: bool = False) -> NoteSelection:
        """Home/End: jump the cursor to an end, extending the range with Shift.

        The fixed edge follows the table's own Home/End rule: Home keeps the
        current range's last row, End keeps its first, and the other end
        becomes 0 / count-1.
        """
        if count <= 0:
            return self
        target = 0 if edge == "home" else count - 1
        if extend and self.indices:
            fixed = self.indices[-1] if edge == "home" else self.indices[0]
            lo, hi = sorted((fixed, target))
            return NoteSelection(tuple(range(lo, hi + 1)), target, self.anchor)
        return NoteSelection((target,), target, target)

    def press(
        self,
        index: int,
        count: int,
        *,
        extend: bool = False,
        toggle: bool = False,
    ) -> NoteSelection:
        """A press on one note: plain, Shift-extend or Ctrl/Cmd-toggle.

        Shift extends from the anchor (the last plain pick), not from the
        current cursor: a click is a range gesture in every editor. A toggle
        leaves the rest of a separated selection alone and makes the clicked
        note the new anchor, matching the roll's existing Ctrl/Cmd behavior.
        """
        if count <= 0 or not 0 <= index < count:
            return self
        # Ctrl/Cmd wins when both modifiers are held: the roll has always
        # treated the toggle as the stronger gesture, and a Ctrl+Shift-click
        # must not silently become a range extension.
        if toggle:
            chosen = set(self.indices)
            chosen.symmetric_difference_update({index})
            return NoteSelection(tuple(sorted(chosen)), index, index)
        if extend:
            anchor = self.anchor if self.anchor is not None else index
            lo, hi = sorted((anchor, index))
            return NoteSelection(tuple(range(lo, hi + 1)), index, anchor)
        return NoteSelection((index,), index, index)

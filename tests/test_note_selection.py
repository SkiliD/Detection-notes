"""The note-selection policy, without a widget or a QApplication.

The table and the roll answer the same gesture through ONE rule: a Shift
step keeps the far edge of the current range and moves the cursor one note
toward the arrow; Shift-click extends from the last plain pick; Ctrl/Cmd
toggles one note. The table's behavior is the reference, so the uncovered
3–5 backward case is here, not only in a widget test.
"""

from __future__ import annotations

from v2m.core.note_selection import NoteSelection


def test_a_backward_shift_keeps_the_far_edge_of_a_multi_note_range():
    """The table's rule: 3–5 with the cursor on 3, Shift+Up is 2–5."""
    moved = NoteSelection.of([3, 4, 5], cursor=3).step(-1, 10, extend=True)

    assert moved.indices == (2, 3, 4, 5)
    assert moved.cursor == 2


def test_a_forward_shift_keeps_the_near_edge_of_a_multi_note_range():
    """Moving down keeps the range's first row and grows at the bottom."""
    moved = NoteSelection.of([3, 4, 5], cursor=5).step(1, 10, extend=True)

    assert moved.indices == (3, 4, 5, 6)
    assert moved.cursor == 6


def test_shift_from_the_other_edge_shrinks_the_range_like_the_table():
    """The rule follows the cursor: on 5, Shift+Up leaves 4–5, not 3–5."""
    moved = NoteSelection.of([3, 4, 5], cursor=5).step(-1, 10, extend=True)

    assert moved.indices == (4, 5)
    assert moved.cursor == 4


def test_a_plain_step_selects_one_note_and_the_ends_hold():
    """A plain arrow is a single cursor, with no wrap at either end."""
    assert NoteSelection.of([3, 4, 5], cursor=3).step(-1, 10).indices == (2,)
    assert NoteSelection.of([3, 4, 5], cursor=3).step(-1, 10).cursor == 2
    assert NoteSelection.of([3, 4, 5], cursor=5).step(1, 10).indices == (6,)
    assert NoteSelection.of([0], cursor=0).step(-1, 10).indices == (0,)
    assert NoteSelection.of([9], cursor=9).step(1, 10).indices == (9,)


def test_no_selection_enters_at_the_near_end():
    """The first arrow picks an end; it does not step past it."""
    forward = NoteSelection().step(1, 4)
    backward = NoteSelection().step(-1, 4)

    assert forward.indices == (0,) and forward.cursor == 0
    assert backward.indices == (3,) and backward.cursor == 3


def test_home_and_end_extend_like_the_table():
    """Home fixes the range's last row; End fixes its first."""
    home = NoteSelection.of([3, 4, 5], cursor=3).jump("home", 10, extend=True)
    end = NoteSelection.of([3, 4, 5], cursor=5).jump("end", 10, extend=True)

    assert home.indices == (0, 1, 2, 3, 4, 5) and home.cursor == 0
    assert end.indices == (3, 4, 5, 6, 7, 8, 9) and end.cursor == 9


def test_shift_press_extends_from_the_anchor_not_the_cursor():
    """A click extends from the last plain pick; a range leaves it alone."""
    picked = NoteSelection.of([0], cursor=0, anchor=0).press(2, 4, extend=True)
    narrowed = picked.press(1, 4, extend=True)

    assert picked.indices == (0, 1, 2) and picked.cursor == 2 and picked.anchor == 0
    assert narrowed.indices == (0, 1) and narrowed.cursor == 1 and narrowed.anchor == 0


def test_ctrl_press_toggles_one_note_and_moves_the_anchor():
    """Ctrl/Cmd adds or removes one note and leaves the rest alone."""
    added = NoteSelection.of([0, 2], cursor=2, anchor=2).press(1, 4, toggle=True)
    removed = added.press(0, 4, toggle=True)

    assert added.indices == (0, 1, 2) and added.cursor == 1 and added.anchor == 1
    assert removed.indices == (1, 2) and removed.cursor == 0 and removed.anchor == 0


def test_ctrl_shift_press_keeps_the_toggle_precedence():
    """Ctrl/Cmd wins over Shift, as the roll's press has always decided."""
    selection = NoteSelection.of([0, 1], cursor=1, anchor=1)

    toggled = selection.press(2, 4, extend=True, toggle=True)

    assert toggled.indices == (0, 1, 2)
    assert toggled.cursor == 2


def test_a_plain_press_replaces_the_selection():
    picked = NoteSelection.of([0, 1, 2], cursor=1).press(3, 4)

    assert picked.indices == (3,)
    assert picked.cursor == 3
    assert picked.anchor == 3


def test_normalization_drops_stale_rows_and_repoints_an_out_of_range_cursor():
    """A stale row is dropped, never clamped onto a note at the edge."""
    normalized = NoteSelection.of([2, 0, 2, 9], cursor=9, count=5)

    assert normalized.indices == (0, 2)
    assert normalized.cursor == 2  # the last surviving row is the fallback


def test_a_press_outside_the_take_is_a_no_op():
    selection = NoteSelection.of([1], cursor=1)

    assert selection.press(3, 3) == selection
    assert selection.press(-1, 3) == selection


def test_an_empty_take_never_moves():
    selection = NoteSelection.of([0], cursor=0)

    assert selection.step(1, 0) == selection
    assert selection.jump("end", 0) == selection
    assert selection.press(0, 0) == selection

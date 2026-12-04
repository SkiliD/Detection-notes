"""The live tick's facts, asserted without a page, a timer or a QApplication.

The page keeps the painting; what a tick MEANS — which clock it reads, which
notes it carries, what the piano's pitch range spans — is one dataclass, so a
rendering bug can be told apart from a fact bug.
"""

from __future__ import annotations

from types import SimpleNamespace

from v2m.gui.live_take_facts import LiveFrame, live_frame


def _note(midi: int) -> SimpleNamespace:
    return SimpleNamespace(midi=midi)


def _segmenter(notes, preview=None, seen=None):
    def active_note(t: float):
        if seen is not None:
            seen.append(t)
        return preview

    return SimpleNamespace(notes=list(notes), active_note=active_note)


def _state(t: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(t=t)


def test_the_capture_clock_wins_when_it_has_ticked():
    frame = live_frame(_segmenter([]), _state(1.25), elapsed=9.0)
    assert frame.t == 1.25


def test_the_elapsed_clock_is_the_fallback_before_the_first_block():
    frame = live_frame(_segmenter([]), _state(0.0), elapsed=0.4)
    assert frame.t == 0.4


def test_the_frame_carries_the_notes_and_their_count():
    notes = [_note(60), _note(64), _note(67)]
    frame = live_frame(_segmenter(notes), _state(0.5), elapsed=0.0)
    assert isinstance(frame, LiveFrame)
    assert frame.notes == tuple(notes)
    assert frame.count == 3


def test_the_preview_extends_the_pitch_range():
    notes = [_note(60), _note(64)]
    frame = live_frame(_segmenter(notes, preview=_note(69)), _state(0.5), elapsed=0.0)
    assert frame.preview.midi == 69
    assert frame.midis == (60, 64, 69)


def test_without_a_preview_the_range_is_the_notes_only():
    frame = live_frame(_segmenter([_note(60)]), _state(0.5), elapsed=0.0)
    assert frame.preview is None
    assert frame.midis == (60,)


def test_the_pitch_range_keeps_the_last_64_notes():
    notes = [_note(40 + i) for i in range(70)]
    frame = live_frame(_segmenter(notes), _state(0.5), elapsed=0.0)
    assert frame.count == 70
    assert frame.midis == tuple(n.midi for n in notes[-64:])


def test_the_preview_is_read_at_the_frame_clock():
    seen: list[float] = []
    live_frame(_segmenter([], seen=seen), _state(2.5), elapsed=9.0)
    assert seen == [2.5]

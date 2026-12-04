"""The two mic watches, asserted without a page, a window or a locale.

The page keeps only the wording; the threshold, the clock and the pre-take
latch are the watches' own facts, so a composer's rest and a mute mic are
told apart here rather than through a status bar.
"""

from __future__ import annotations

from v2m.gui.live_take_facts import (
    LiveRenderState,
    LowLevelWatch,
    SilenceWatch,
    WatchNotice,
)

GATE = 0.01


def test_silence_opens_its_clock_and_stays_quiet_under_the_threshold():
    watch = SilenceWatch()
    assert watch.observe(1.0, 0.0, GATE) is None
    assert watch.since == 1.0
    assert watch.observe(2.0, 0.0, GATE) is None
    assert watch.observe(2.99, 0.0, GATE) is None


def test_silence_names_itself_once_past_two_seconds():
    watch = SilenceWatch()
    watch.observe(1.0, 0.0, GATE)

    notice = watch.observe(3.4, 0.0, GATE)

    assert notice == WatchNotice("silence", 2)
    assert notice.seconds == 2


def test_a_voiced_block_closes_the_silence_clock():
    watch = SilenceWatch()
    watch.observe(1.0, 0.0, GATE)
    watch.observe(5.0, 0.0, GATE)
    assert watch.since == 1.0

    assert watch.observe(5.1, GATE * 3.0, GATE) is None
    assert watch.since is None


def test_the_two_watches_are_ordered_by_patience():
    assert SilenceWatch.THRESHOLD_S < LowLevelWatch.THRESHOLD_S


def test_low_level_names_a_weak_mic_after_three_seconds():
    watch = LowLevelWatch()
    assert watch.observe(0.0, 0.0, GATE) is None
    assert watch.since == 0.0
    assert watch.observe(3.1, 0.0, GATE) == WatchNotice("low", 3)


def test_a_clear_block_latches_the_take_and_disarms_the_low_watch():
    watch = LowLevelWatch()
    watch.observe(0.0, 0.0, GATE)

    assert watch.observe(0.4, GATE * 2.0, GATE) is None
    assert watch.heard_once is True
    assert watch.since is None
    # past the threshold, a mute block is the DURING-take watch's business
    assert watch.observe(4.0, 0.0, GATE) is None


def test_a_new_state_carries_fresh_watches():
    first = LiveRenderState()
    first.low_watch.observe(0.0, GATE * 2.0, GATE)
    first.silence_watch.observe(0.0, 0.0, GATE)

    second = LiveRenderState()

    assert second.low_watch.heard_once is False
    assert second.low_watch.since is None
    assert second.silence_watch.since is None

"""The calibration SEQUENCE without Qt: targets, gate, advance, verdict.

The card used to carry these as private fields, so the e2e test had to read
the widget to know which round was armed. `CalibrationRun` is the public
state now; these tests pin the rule the widget renders.
"""

from __future__ import annotations

import pytest

from v2m.core import mic_cal


def test_start_arms_five_rising_semitone_targets():
    run = mic_cal.CalibrationRun()
    run.start()

    assert len(run.targets) == mic_cal.ROUNDS
    assert run.targets[0] == pytest.approx(261.6256, abs=0.01)  # middle C
    for lower, higher in zip(run.targets, run.targets[1:], strict=False):
        assert higher / lower == pytest.approx(2 ** (1 / 12), rel=1e-9)
    assert run.round == 0
    assert run.target == run.targets[0]
    assert not run.finished
    assert run.verdict is None


def test_an_off_target_pitch_never_advances_or_counts():
    run = mic_cal.CalibrationRun()
    run.start()
    away = run.targets[0] * 2 ** (60 / 1200)  # +0.6 st: past the ±0.5 st gate

    assert run.feed(away) is False
    assert run.round == 0
    assert run.heard == []
    assert run.feed(None) is False
    assert run.feed(float("nan")) is False
    assert run.feed(0.0) is False


def test_each_held_target_advances_exactly_once_and_the_verdict_is_collected():
    run = mic_cal.CalibrationRun()
    run.start()
    offset = 20.0  # a device reading 20 cents sharp

    for index in range(mic_cal.ROUNDS):
        target = run.targets[index]
        assert run.feed(target * 2 ** (offset / 1200)) is True
        assert run.round == index + 1
        # the same pitch arriving again must not consume the next round
        if not run.finished:
            assert run.feed(target * 2 ** (offset / 1200)) is False

    assert run.finished
    assert len(run.heard) == mic_cal.ROUNDS
    assert run.verdict is not None
    assert run.verdict.recordable
    assert run.verdict.offset_cents == pytest.approx(offset, abs=0.2)
    assert run.verdict.n_used == mic_cal.ROUNDS
    assert run.target is None


def test_a_scattered_run_reaches_a_verdict_that_refuses_to_record():
    run = mic_cal.CalibrationRun()
    run.start()

    for index, target in enumerate(run.targets):
        cents = 18.0 if index % 2 else -18.0
        assert run.feed(target * 2 ** (cents / 1200)) is True

    assert run.finished
    assert run.verdict is not None
    assert not run.verdict.recordable
    assert run.verdict.offset_cents is None
    assert run.verdict.n_used == mic_cal.ROUNDS


def test_a_finished_run_ignores_later_pitches():
    run = mic_cal.CalibrationRun()
    run.start()
    for target in run.targets:
        run.feed(target)

    heard = list(run.heard)
    assert run.feed(run.targets[0] * 2) is True
    assert run.heard == heard
    assert run.round == mic_cal.ROUNDS

"""The guided parcours' policy, asserted without a window or a player."""

from __future__ import annotations

from types import SimpleNamespace

from v2m.gui.results_guide import GuideIntent, GuideStage, ResultsGuide


def _notes():
    return [
        SimpleNamespace(start=0.0, end=1.0),
        SimpleNamespace(start=1.0, end=2.0),
        SimpleNamespace(start=2.0, end=3.0),
    ]


def _suspect(start_s: float, duration_s: float = 0.5):
    return {"start_s": start_s, "duration_s": duration_s}


def test_targets_are_ordered_and_duplicate_passages_collapse():
    guide = ResultsGuide.for_take(
        _notes(),
        [_suspect(1.1), _suspect(0.1), _suspect(1.2)],
        has_audio=True,
    )

    assert guide.targets == ((0,), (1,))
    assert guide.target == (0,)
    assert guide.stage is GuideStage.LISTEN
    assert guide.has_audio is True
    assert guide.listening is False
    assert guide.adjusting is False


def test_a_take_without_audio_or_notes_starts_at_export():
    no_audio = ResultsGuide.for_take(_notes(), [_suspect(0.1)], has_audio=False)
    no_notes = ResultsGuide.for_take([], [_suspect(0.1)], has_audio=True)

    assert no_audio.stage is GuideStage.EXPORT
    assert no_notes.stage is GuideStage.EXPORT


def test_activate_listen_does_not_claim_an_audition_started():
    guide = ResultsGuide.for_take(_notes(), [_suspect(1.1)], has_audio=True)

    action = guide.activate()

    assert action.intent is GuideIntent.AUDITION
    assert action.state is guide
    assert action.state.listening is False
    assert action.state.stage is GuideStage.LISTEN

    started = guide.audition_started()
    assert started.listening is True
    assert started.stage is GuideStage.LISTEN
    assert guide.listening is False


def test_only_a_non_voice_playback_ends_a_started_audition():
    guide = ResultsGuide.for_take(_notes(), [_suspect(1.1)], has_audio=True).audition_started()

    assert guide.playback_mode("voice") == guide
    ended = guide.playback_mode(None)

    assert ended.listening is False
    assert ended.stage is GuideStage.REVIEW


def test_review_next_and_export_keep_the_adjust_panel_fact():
    guide = ResultsGuide.for_take(
        _notes(),
        [_suspect(0.1), _suspect(1.1)],
        has_audio=True,
    ).audition_started()

    reviewed = guide.playback_mode(None)
    assert reviewed.stage is GuideStage.REVIEW
    assert reviewed.adjusting is False

    action = reviewed.activate()
    assert action.intent is GuideIntent.REVIEW
    assert action.state.stage is GuideStage.NEXT
    assert action.state.adjusting is True

    next_action = action.state.activate()
    assert next_action.intent is GuideIntent.NEXT
    assert next_action.state.index == 1
    assert next_action.state.stage is GuideStage.LISTEN
    assert next_action.state.adjusting is False


def test_skip_offers_export_without_forcing_listening_and_keeps_adjusting():
    guide = ResultsGuide.for_take(_notes(), [_suspect(1.1)], has_audio=True)
    reviewed = guide.audition_started().playback_mode(None)
    reviewed = reviewed.activate().state
    assert reviewed.adjusting is True

    skipped = reviewed.skip()

    assert skipped.stage is GuideStage.EXPORT
    assert skipped.listening is False
    assert skipped.adjusting is True
    assert skipped.activate().intent is GuideIntent.EXPORT

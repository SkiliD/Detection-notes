"""COn/COnP/COnPOff: the published definitions, pinned on small cases.

These tests protect the MEASUREMENT, not the engine: a wrong tolerance,
a greedy match or a metric that accidentally requires pitch would move the
scores the corpus harness reports. The cases are deliberately tiny so the
expected count is readable by hand. They also pin the MetricNote
conversions and the provisional E1 cell/aggregation policy directly on the
core module.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from v2m.core.transcription_metrics import (
    E1_CELLS,
    E1CellScore,
    MatchScore,
    MetricNote,
    _maximum_matching,
    aggregate_e1,
    measure_transcription,
    metric_notes_from_prediction,
    metric_notes_from_reading,
    metric_notes_from_truth,
    score_e1_take,
)
from v2m.core.truth import SungNote, TruthTake


def _note(midi: int, start: float, dur: float) -> MetricNote:
    return MetricNote(midi=midi, start_s=start, dur_s=dur)


def _truth(*notes: SungNote) -> TruthTake:
    return TruthTake(audio="take.wav", checked_by="humain", notes=tuple(notes))


def _result(raw_midi: int, final_midi: int, *, raw: bool = True) -> SimpleNamespace:
    raw_notes = [SimpleNamespace(start=0.0, end=0.5, midi=raw_midi)] if raw else None
    return SimpleNamespace(
        raw_notes=raw_notes,
        notes=[SimpleNamespace(start=0.0, end=0.5, midi=final_midi)],
    )


def test_an_exact_reading_scores_one_on_all_three_metrics():
    truth = [_note(60, 0.0, 0.5), _note(64, 0.8, 0.7)]

    score = measure_transcription(truth, list(truth))

    for _, metric in score.rows():
        assert (metric.matched, metric.precision, metric.recall, metric.f1) == (
            2,
            1.0,
            1.0,
            1.0,
        )


def test_a_wrong_pitch_keeps_the_correct_onset_for_COn():
    truth = [_note(60, 0.0, 0.5)]
    estimate = [_note(61, 0.0, 0.5)]

    score = measure_transcription(truth, estimate)

    assert score.c_on.matched == 1
    assert score.c_on_p.matched == 0
    assert score.c_on_p_off.matched == 0


def test_a_wrong_offset_only_removes_COnPOff():
    truth = [_note(60, 0.0, 1.0)]
    estimate = [_note(60, 0.0, 1.3)]

    score = measure_transcription(truth, estimate)

    assert score.c_on.matched == 1
    assert score.c_on_p.matched == 1
    assert score.c_on_p_off.matched == 0


def test_the_offset_tolerance_is_twenty_percent_of_the_reference_duration():
    long_truth = [_note(60, 0.0, 2.0)]
    long_estimate = [_note(60, 0.0, 2.39)]
    short_truth = [_note(60, 0.0, 0.2)]
    short_estimate = [_note(60, 0.0, 0.29)]

    assert measure_transcription(long_truth, long_estimate).c_on_p_off.matched == 1
    assert measure_transcription(short_truth, short_estimate).c_on_p_off.matched == 0


def test_the_onset_tolerance_is_inclusive_and_forty_nine_milliseconds_is_not_the_edge():
    truth = [_note(60, 1.0, 0.5)]

    assert measure_transcription(truth, [_note(60, 1.05, 0.5)]).c_on.matched == 1
    assert measure_transcription(truth, [_note(60, 1.051, 0.5)]).c_on.matched == 0


def test_the_offset_tolerance_is_inclusive_at_its_rounded_boundary():
    truth = [_note(60, 0.0, 0.2)]
    estimate = [_note(60, 0.0, 0.25)]

    assert measure_transcription(truth, estimate).c_on_p_off.matched == 1


def test_matching_is_one_to_one_and_reports_precision_and_recall():
    truth = [_note(60, 0.0, 1.0), _note(60, 0.01, 1.0)]
    estimate = [_note(60, 0.0, 1.0)]

    score = measure_transcription(truth, estimate)

    assert score.c_on.matched == 1
    assert score.c_on.precision == 1.0
    assert score.c_on.recall == 0.5
    assert score.c_on.f1 == pytest.approx(2.0 / 3.0)


def test_an_empty_side_scores_zero_without_dividing_by_zero():
    truth = [_note(60, 0.0, 1.0)]

    empty_estimate = measure_transcription(truth, [])
    empty_truth = measure_transcription([], truth)

    for score in (empty_estimate, empty_truth):
        for _, metric in score.rows():
            assert (
                metric.matched,
                metric.precision,
                metric.recall,
                metric.f1,
            ) == (0, 0.0, 0.0, 0.0)


def test_the_three_metrics_do_not_share_a_matching():
    """A pitch-wrong note can pair for COn and block nothing for COnP."""
    truth = [_note(60, 0.0, 0.5), _note(64, 1.0, 0.5)]
    estimate = [_note(61, 0.0, 0.5), _note(64, 1.0, 0.5)]

    score = measure_transcription(truth, estimate)

    assert score.c_on.matched == 2
    assert score.c_on_p.matched == 1
    assert score.c_on_p_off.matched == 1


def test_the_matching_is_maximum_not_left_greedy():
    """A shared edge must not cost the graph its second pair."""
    # Left 0 greedily takes right 0, leaving left 1 (which only has right
    # 0) unmatched. The augmenting path must move left 0 to right 1.
    edges = [[0, 1], [0]]

    assert _maximum_matching(edges, 2) == 2


@pytest.mark.parametrize(
    "bad",
    [
        MetricNote(midi=60, start_s=-0.1, dur_s=0.5),
        MetricNote(midi=60, start_s=0.0, dur_s=0.0),
        MetricNote(midi=60, start_s=math.nan, dur_s=0.5),
        MetricNote(midi=60, start_s=0.0, dur_s=math.inf),
    ],
)
def test_invalid_reference_notes_are_refused(bad):
    with pytest.raises(ValueError):
        measure_transcription([bad], [])


def test_invalid_thresholds_are_refused():
    truth = [_note(60, 0.0, 0.5)]
    for kwargs in (
        {"onset_tol_s": -0.01},
        {"pitch_tol_cents": math.inf},
        {"offset_tol_s": math.nan},
        {"offset_ratio": -0.1},
    ):
        with pytest.raises(ValueError):
            measure_transcription(truth, truth, **kwargs)


def test_non_integer_pitch_is_refused():
    with pytest.raises(ValueError):
        measure_transcription(
            [MetricNote(midi=60.5, start_s=0.0, dur_s=0.5)],
            [],  # type: ignore[arg-type]
        )


def test_metric_notes_from_truth_and_prediction_use_the_metric_frame():
    truth = _truth(
        SungNote(midi=60, start_s=0.0, dur_s=0.5),
        SungNote(midi=62, start_s=0.6, dur_s=0.5),
    )
    prediction = [
        SimpleNamespace(start=0.0, end=0.5, midi=60),
        SimpleNamespace(start=0.75, end=1.25, midi=64),
    ]

    assert metric_notes_from_truth(truth) == [
        MetricNote(midi=60, start_s=0.0, dur_s=0.5),
        MetricNote(midi=62, start_s=0.6, dur_s=0.5),
    ]
    assert metric_notes_from_prediction(prediction) == [
        MetricNote(midi=60, start_s=0.0, dur_s=0.5),
        MetricNote(midi=64, start_s=0.75, dur_s=0.5),
    ]


def test_a_reading_accepts_the_take_spelling_and_the_score_report_spelling():
    take_style = metric_notes_from_reading({"notes": [{"midi": 60, "start_s": 0.0, "end_s": 0.5}]})
    report_style = metric_notes_from_reading([{"midi": 60, "start": 0.0, "duration": 0.5}])

    assert take_style == report_style
    assert take_style[0].dur_s == 0.5


@pytest.mark.parametrize("midi", [60.9, "60", True, 20, 109])
def test_a_reading_rejects_a_malformed_midi(midi):
    with pytest.raises(ValueError, match="midi"):
        metric_notes_from_reading({"notes": [{"midi": midi, "start": 0.0, "end": 1.0}]})


def test_a_reading_rejects_malformed_timing():
    for note in (
        {"midi": 60, "start": "0", "end": 1.0},
        {"midi": 60, "start": 0.0, "end": 0.0},
        {"midi": 60, "start": 1.0, "duration": -0.5},
    ):
        with pytest.raises(ValueError):
            metric_notes_from_reading({"notes": [note]})


def test_e1_cells_keep_the_provisional_2x2_order_and_axes():
    assert [(cell.key, cell.attacks, cell.snap) for cell in E1_CELLS] == [
        ("geometry", False, False),
        ("geometry_snap", False, True),
        ("attacks", True, False),
        ("attacks_snap", True, True),
    ]


def test_e1_cells_select_the_pre_snap_and_post_snap_readings():
    truth = _truth(SungNote(midi=60, start_s=0.0, dur_s=0.5))
    by_attacks = {
        False: _result(raw_midi=60, final_midi=62),
        True: _result(raw_midi=64, final_midi=65),
    }

    rows = score_e1_take(by_attacks, truth)
    by_cell = {row.cell.key: row.score for row in rows}

    # geometry alone keeps the correct raw pitch; the snap moves it away
    assert by_cell["geometry"].c_on_p.matched == 1
    assert by_cell["geometry_snap"].c_on_p.matched == 0
    # attack evidence changes the pre-snap pitch, so both are misses for COnP
    assert by_cell["attacks"].c_on_p.matched == 0
    assert by_cell["attacks_snap"].c_on_p.matched == 0
    # but every cell still sees the onset
    for score in by_cell.values():
        assert score.c_on.matched == 1


def test_e1_cells_fall_back_to_final_notes_when_raw_notes_are_absent():
    truth = _truth(SungNote(midi=60, start_s=0.0, dur_s=0.5))
    by_attacks = {
        False: _result(raw_midi=60, final_midi=60, raw=False),
        True: _result(raw_midi=64, final_midi=65, raw=False),
    }

    rows = score_e1_take(by_attacks, truth)
    by_cell = {row.cell.key: row.score for row in rows}

    assert by_cell["geometry"].c_on_p.matched == 1
    assert by_cell["geometry_snap"].c_on_p.matched == 1
    assert by_cell["attacks"].c_on_p.matched == 0
    assert by_cell["attacks_snap"].c_on_p.matched == 0


def test_aggregate_e1_reports_pooled_counts_and_mean_f1():
    reference = [_note(60, 0.0, 0.5), _note(64, 0.5, 0.5)]
    first = E1CellScore(
        cell=E1_CELLS[0],
        score=measure_transcription(reference, [_note(60, 0.0, 0.5)]),
    )
    second = E1CellScore(
        cell=E1_CELLS[0],
        score=measure_transcription(reference, list(reference)),
    )

    rows = aggregate_e1([first, second])

    assert len(rows) == 1
    row = rows[0]
    assert row.cell == E1_CELLS[0]
    assert row.takes == 2
    assert row.c_on == MatchScore(matched=3, reference_n=4, estimate_n=3)
    assert row.c_on_p == MatchScore(matched=3, reference_n=4, estimate_n=3)
    assert row.c_on_p_off == MatchScore(matched=3, reference_n=4, estimate_n=3)
    assert row.macro_c_on == pytest.approx(5.0 / 6.0)
    assert row.macro_c_on_p == pytest.approx(5.0 / 6.0)
    assert row.macro_c_on_p_off == pytest.approx(5.0 / 6.0)


def test_aggregate_e1_skips_cells_with_no_rows():
    assert aggregate_e1([]) == []

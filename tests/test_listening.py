"""The blind A/B/X plan, key and pre-registered analysis.

The cases are the protocol's, not a statistical score: the null pair is first,
codes are three digits, the key stays out of what the player sees, a
preference is read against the key (not against a fixed label), a null bias
invalidates the preference comparison, and a real trial without its two
ratings is refused rather than silently skipped.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import fields

import pytest

from v2m.core.correction import NoteTarget, plan_correction
from v2m.core.listening import (
    BlindSession,
    BlindTrial,
    ConfidenceInterval,
    DroppedTrial,
    Excerpt,
    KeyRow,
    Observation,
    Rating,
    Response,
    SessionPlan,
    StudyPlan,
    _artifacts_keep,
    _identification_is_above_chance,
    _naturalness_keeps,
    _preference_passes,
    _vibrato_keeps,
    analyze_sessions,
    cluster_bootstrap_mean,
    plan_session,
    plan_sessions,
)
from v2m.core.listening_material import ExcerptMaterial, excerpt_material
from v2m.core.notes import Note


def _material(
    *,
    target_distance: float = 30.0,
    drift: float = 12.0,
    planned_shift: float = 25.0,
    keep_offset: float = 35.0,
) -> ExcerptMaterial:
    return ExcerptMaterial(
        target_distance_cents=target_distance,
        drift_cents=drift,
        planned_shift_cents=planned_shift,
        keep_offset_cents=keep_offset,
    )


def _excerpts() -> list[Excerpt]:
    return [
        Excerpt(f"e{index}", _material(), has_vibrato=(index == 0))
        for index in range(4)
    ]


def _row(
    order: int,
    code: str,
    pair: str,
    version_1: str,
    version_2: str,
    version_x: str,
    excerpt: str = "e1",
    vibrato: bool = False,
    participant: str = "L01",
) -> KeyRow:
    return KeyRow(
        participant=participant,
        order=order,
        code=code,
        excerpt=excerpt,
        pair=pair,  # type: ignore[arg-type]
        version_1=version_1,  # type: ignore[arg-type]
        version_2=version_2,  # type: ignore[arg-type]
        version_x=version_x,  # type: ignore[arg-type]
        target_source="score",
        has_vibrato=vibrato,
    )


def _plan(participant: str, rows: list[KeyRow]) -> SessionPlan:
    key = tuple(rows)
    trials = tuple(
        BlindTrial(row.order, row.code, row.excerpt, row.pair == "A/A")
        for row in key
    )
    return SessionPlan(BlindSession(participant, 0, trials), key)


def _rating(
    naturalness: int = 5,
    same: bool = True,
    artifacts: frozenset[str] = frozenset(),
    intention: int = 5,
) -> Rating:
    return Rating(naturalness, same, artifacts, intention)


def _real(
    code: str,
    *,
    participant: str = "L01",
    x: int = 1,
    preference: int = 1,
    scale: int = -1,
    rating: Rating | None = None,
) -> Response:
    rating = rating or _rating()
    return Response(
        code,
        participant,
        x,  # type: ignore[arg-type]
        4,
        preference,  # type: ignore[arg-type]
        scale,
        rating,
        rating,
    )


def _null(code: str, *, participant: str = "L01", x: int = 1) -> Response:
    return Response(code, participant, x, 3)  # type: ignore[arg-type]


def test_a_session_plan_is_blind_and_binds_every_trial():
    plan = plan_session(
        _excerpts(), participant="L01", seed=7, pairs=("A/B", "B/C")
    )
    assert len(plan.trials) == 9  # 8 real + the null pair
    assert plan.trials[0].null and plan.trials[0].order == 1
    codes = [trial.code for trial in plan.trials]
    assert len(set(codes)) == 9
    assert all(len(code) == 3 and code.isdigit() for code in codes)
    assert Counter(row.pair for row in plan.key) == {
        "A/A": 1,
        "A/B": 4,
        "B/C": 4,
    }
    # the blind view has no version and no pair: the key owns both
    assert {field.name for field in fields(BlindTrial)} == {
        "order",
        "code",
        "excerpt",
        "null",
    }
    for trial, row in zip(plan.trials, plan.key, strict=True):
        assert trial.code == row.code
        assert trial.excerpt == row.excerpt
        assert row.version_x in (row.version_1, row.version_2)
        assert row.x_label == (1 if row.version_x == row.version_1 else 2)


def test_the_plan_is_deterministic_and_the_latin_square_rotates():
    first = plan_session(_excerpts(), participant="L01", seed=9)
    again = plan_session(_excerpts(), participant="L01", seed=9)
    assert [row.code for row in first.key] == [row.code for row in again.key]

    study = plan_sessions(
        _excerpts(), participants=("L01", "L02", "L03"), seed=5
    )
    orders = [
        tuple(
            (row.excerpt, row.pair)
            for row in study.key
            if row.participant == session.participant and row.pair != "A/A"
        )
        for session in study.sessions
    ]
    assert orders[0] != orders[1]
    assert orders[1] != orders[2]
    assert all(session.trials[0].null for session in study.sessions)


def test_codes_are_unique_across_the_study_and_the_player_view_has_no_key():
    study = plan_sessions(
        _excerpts(), participants=("L01", "L02", "L03"), seed=5
    )
    assert isinstance(study, StudyPlan)
    codes = [row.code for row in study.key]
    assert len(codes) == len(set(codes)) == 3 * 9
    blind = study.sessions[0]
    assert not hasattr(blind, "key")
    assert {field.name for field in fields(blind)} == {"participant", "seed", "trials"}
    assert blind.trials[0].null

    first = _row(1, "100", "A/B", "B", "A", "B", participant="L01")
    second = _row(1, "100", "A/B", "B", "A", "B", participant="L02")
    sessions = (
        BlindSession("L01", 1, (BlindTrial(1, "100", "e1", False),)),
        BlindSession("L02", 2, (BlindTrial(1, "100", "e1", False),)),
    )
    with pytest.raises(ValueError, match="unique across the study"):
        StudyPlan(sessions, (first, second))


def test_the_study_key_csv_covers_every_listener(tmp_path):
    study = plan_sessions(_excerpts(), participants=("L01", "L02"), seed=5)
    path = tmp_path / "key.csv"
    study.write_key_csv(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(study.key)
    assert {row["participant"] for row in rows} == {"L01", "L02"}
    assert len({row["code"] for row in rows}) == len(rows)


def test_the_key_is_written_as_its_own_csv(tmp_path):
    plan = plan_session(_excerpts(), participant="L01", seed=4)
    path = tmp_path / "key.csv"
    plan.write_key_csv(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(plan.trials)
    assert rows[0]["code"] == plan.trials[0].code
    assert rows[0]["pair"] == "A/A"
    assert rows[0]["version_x"] == "A"
    assert rows[0]["participant"] == "L01"
    assert rows[0]["seed"] == "4"


def test_a_preference_is_read_against_the_key():
    rows = [
        _row(1, "100", "A/A", "A", "A", "A"),
        _row(2, "101", "A/B", "B", "A", "B"),  # B is label 1
        _row(3, "102", "A/B", "A", "B", "B"),  # B is label 2
        _row(4, "103", "A/B", "A", "B", "B"),  # B is label 2
    ]
    plan = _plan("L01", rows)
    responses = [
        _null("100"),
        _real("101", x=1, preference=1),
        _real("102", x=2, preference=2, scale=2),
        _real("103", x=1, preference=1),  # chose A, and missed X (label 2)
    ]
    report = analyze_sessions([plan], responses, seed=1, replicates=200)
    ab = report.pairs[0]
    assert ab.pair == "A/B"
    assert ab.decided_preference == 3
    assert ab.design_preferred == 2
    assert ab.design_share == pytest.approx(2 / 3)
    # identification counts the same responses against X's label
    assert ab.decided_identification == 3
    assert ab.correct_identification == 2
    assert ab.identification == pytest.approx(2 / 3)


def test_all_design_choices_pass_the_preference_criterion():
    rows = [
        _row(1, "100", "A/B", "B", "A", "B"),
        _row(2, "101", "A/B", "A", "B", "B"),
        _row(3, "102", "A/B", "B", "A", "B"),
        _row(4, "103", "A/B", "A", "B", "B"),
    ]
    plan = _plan("L01", rows)
    responses = [
        _real("100", preference=1, scale=-2),
        _real("101", preference=2, scale=2),
        _real("102", preference=1, scale=-2),
        _real("103", preference=2, scale=2),
    ]
    report = analyze_sessions([plan], responses, seed=3, replicates=200)
    criterion = report.criterion("A/B preference")
    assert criterion is not None
    assert criterion.status == "passed"
    assert criterion.value == 1.0


def test_the_null_pair_bias_is_flagged():
    rows = [_row(index, f"{200 + index}", "A/A", "A", "A", "A") for index in range(1, 11)]
    plan = _plan("L01", rows)
    responses = [_null(f"{200 + index}") for index in range(1, 11)]
    report = analyze_sessions([plan], responses, seed=2, replicates=200)
    assert report.null_share == 1.0
    assert report.null_biased
    assert report.criterion("null pair").status == "failed"
    assert report.verdict == "not_tested"
    assert report.pairs == ()


def test_a_real_trial_without_its_ratings_is_refused():
    plan = _plan("L01", [_row(1, "100", "A/B", "B", "A", "B")])
    response = Response("100", "L01", 1, 3)
    with pytest.raises(ValueError, match="needs a preference"):
        analyze_sessions([plan], [response], replicates=10)


def test_a_null_trial_cannot_carry_a_preference():
    plan = _plan("L01", [_row(1, "100", "A/A", "A", "A", "A")])
    response = Response(
        "100",
        "L01",
        1,
        3,
        preference="equal",
        preference_scale=0,
        rating_1=_rating(),
        rating_2=_rating(),
    )
    with pytest.raises(ValueError, match="carries a preference"):
        analyze_sessions([plan], [response], replicates=10)


def test_unknown_duplicate_and_mismatched_responses_are_refused():
    plan = _plan("L01", [_row(1, "100", "A/B", "B", "A", "B")])
    with pytest.raises(ValueError, match="has no key"):
        analyze_sessions([plan], [_real("999")], replicates=10)
    with pytest.raises(ValueError, match="has no key"):
        analyze_sessions([plan], [_real("100", participant="L02")], replicates=10)
    with pytest.raises(ValueError, match="duplicate"):
        analyze_sessions(
            [plan], [_real("100"), _real("100")], replicates=10
        )


def test_a_study_without_its_primary_pairs_is_not_tested():
    plan = _plan("L01", [_row(1, "100", "B/C", "B", "C", "B")])
    report = analyze_sessions([plan], [_real("100")], seed=1, replicates=100)
    assert report.criterion("A/B preference").status == "not_measured"
    assert report.criterion("null pair").status == "not_measured"
    assert report.verdict == "not_tested"


def test_an_optional_pair_without_a_decision_is_not_tested():
    rows = [
        _row(1, "100", "A/B", "B", "A", "B"),
        _row(2, "101", "B/D", "B", "D", "B"),
    ]
    plan = _plan("L01", rows)
    responses = [
        _real("100", preference=1),
        _real("101", preference="equal", scale=0),  # type: ignore[arg-type]
    ]
    report = analyze_sessions([plan], responses, seed=1, replicates=100)
    assert report.criterion("B/D preference").status == "not_tested"
    assert report.verdict == "not_tested"


def test_the_decision_boundaries_are_exact():
    above = ConfidenceInterval(0.501, 0.8)
    at_floor = ConfidenceInterval(0.5, 0.8)
    assert _preference_passes(0.60, above)
    assert not _preference_passes(0.599, above)
    assert not _preference_passes(0.60, at_floor)
    assert _identification_is_above_chance(0.55, above)
    assert not _identification_is_above_chance(0.55, at_floor)
    assert _naturalness_keeps(-0.5, ConfidenceInterval(-0.999, 0.0))
    assert not _naturalness_keeps(-0.501, ConfidenceInterval(-0.999, 0.0))
    assert not _naturalness_keeps(-0.5, ConfidenceInterval(-1.0, 0.0))
    assert _vibrato_keeps(0.80)
    assert not _vibrato_keeps(0.799)
    assert _artifacts_keep(0.05)
    assert not _artifacts_keep(0.051)


def test_the_bootstrap_is_deterministic_and_bounded():
    observations = [
        Observation("L1", "e1", 0.0),
        Observation("L1", "e2", 1.0),
        Observation("L2", "e1", 1.0),
        Observation("L2", "e2", 0.0),
    ]
    first = cluster_bootstrap_mean(observations, seed=4, replicates=300)
    second = cluster_bootstrap_mean(observations, seed=4, replicates=300)
    assert first == second
    assert first is not None
    assert 0.0 <= first.low <= first.high <= 1.0
    assert cluster_bootstrap_mean(observations[:1], seed=4, replicates=10) is None


def test_an_empty_study_has_an_empty_verdict():
    report = analyze_sessions([], [])
    assert report.verdict == "empty"
    assert report.participant_count == 0
    assert report.criteria == ()


def test_planning_refuses_a_null_pair_and_a_cut_below_the_pairs():
    with pytest.raises(ValueError, match="pair must be"):
        plan_session(_excerpts(), participant="L01", seed=1, pairs=("A/A",))
    with pytest.raises(ValueError, match="cover every pair"):
        plan_session(
            _excerpts(),
            participant="L01",
            seed=1,
            pairs=("A/B", "B/C"),
            max_trials=1,
        )


def test_the_descriptive_block_reads_both_pairs():
    rows = [
        _row(1, "100", "A/A", "A", "A", "A"),
        _row(2, "101", "A/B", "B", "A", "B", vibrato=True),
        _row(3, "102", "B/C", "C", "B", "C", vibrato=True),
    ]
    plan = _plan("L01", rows)
    b_rating = _rating(naturalness=6, same=True, intention=6)
    a_rating = _rating(
        naturalness=4, same=False, artifacts=frozenset({"click"}), intention=4
    )
    c_rating = _rating(
        naturalness=3, same=False, artifacts=frozenset({"click"}), intention=3
    )
    responses = [
        _null("100"),
        Response("101", "L01", 1, 4, 1, -2, b_rating, a_rating),
        Response("102", "L01", 2, 4, 2, 2, c_rating, b_rating),
    ]
    report = analyze_sessions([plan], responses, seed=5, replicates=200)
    descriptive = report.descriptive
    # one listener and one excerpt cannot support the mixed model
    assert descriptive.models == ()
    scales = {
        (reading.pair, reading.measure): reading.scale
        for reading in descriptive.scales
    }
    assert scales[("A/B", "naturalness")].mean == 2.0
    assert scales[("A/B", "intention")].mean == 2.0
    assert scales[("A/B", "preference scale")].mean == 2.0
    assert scales[("B/C", "preference scale")].mean == 2.0
    vibrato = {reading.pair: reading for reading in descriptive.vibrato}
    assert (vibrato["A/B"].design_same, vibrato["A/B"].control_same) == (1, 0)
    assert (vibrato["B/C"].design_same, vibrato["B/C"].control_same) == (1, 0)
    artifacts = {reading.pair: reading for reading in descriptive.artifacts}
    assert (artifacts["A/B"].design_with, artifacts["A/B"].control_with) == (0, 1)
    assert artifacts["B/C"].fisher_p == 1.0
    excerpt = descriptive.per_excerpt[0]
    assert (excerpt.pair, excerpt.excerpt, excerpt.trials, excerpt.answered) == (
        "A/B",
        "e1",
        1,
        1,
    )
    assert excerpt.identification == 1.0
    assert excerpt.design_share == 1.0


def test_excerpt_material_reads_the_planned_shifts():
    # four 2 s windows, so the smoothed drift has a range to measure: the
    # residuals -10/-20/-30/-40 read -15/-20/-30/-35 after the 3-group median
    notes = [
        Note(start=0.1, end=0.5, midi=60, confidence=0.9, deviation=-0.10),
        Note(start=0.6, end=1.0, midi=62, confidence=0.9, deviation=0.45),
        Note(start=2.1, end=2.5, midi=60, confidence=0.9, deviation=-0.20),
        Note(start=4.1, end=4.5, midi=60, confidence=0.9, deviation=-0.30),
        Note(start=6.1, end=6.5, midi=60, confidence=0.9, deviation=-0.40),
    ]
    targets = {
        0: NoteTarget(0, 0.0),
        1: NoteTarget(1, 25.0, "keep"),
        2: NoteTarget(2, 0.0),
        3: NoteTarget(3, 0.0),
        4: NoteTarget(4, 0.0),
    }
    plan = plan_correction(notes, targets)
    material = excerpt_material(plan.shifts)
    assert material.target_distance_cents == pytest.approx(40.0)
    assert material.drift_cents == pytest.approx(35.0)
    assert material.planned_shift_cents == pytest.approx(40.0)
    assert material.keep_offset_cents == pytest.approx(45.0)
    assert excerpt_material(()) == ExcerptMaterial(0.0, 0.0, 0.0, 0.0)


def test_a_constant_drift_passes_the_ten_cent_rule():
    """A take 25 cents sharp everywhere has a 25-cent drift, not a flat one."""
    notes = [
        Note(
            start=0.1 + 2.0 * index,
            end=0.5 + 2.0 * index,
            midi=60,
            confidence=0.9,
            deviation=-0.25,
        )
        for index in range(3)
    ]
    targets = {index: NoteTarget(index, 0.0) for index in range(3)}
    material = excerpt_material(plan_correction(notes, targets).shifts)
    assert material.drift_cents == pytest.approx(25.0)
    study = plan_sessions(
        [Excerpt("e0", material)], participants=("L01",), seed=3, pairs=("A/B",)
    )
    assert study.dropped == ()


def test_the_selection_boundaries_are_exact():
    exact = Excerpt(
        "e0",
        _material(
            target_distance=20.0, drift=10.0, planned_shift=5.0, keep_offset=30.0
        ),
    )
    study = plan_sessions(
        [exact], participants=("L01",), seed=3, pairs=("A/B", "B/C")
    )
    assert {row.pair for row in study.key} == {"A/A", "A/B", "B/C"}
    assert study.dropped == ()
    with pytest.raises(ValueError, match="20 cents"):
        plan_sessions(
            [Excerpt("e0", _material(target_distance=19.99))],
            participants=("L01",),
            seed=3,
        )
    with pytest.raises(ValueError, match="10 cents"):
        plan_sessions(
            [Excerpt("e0", _material(drift=9.99))], participants=("L01",), seed=3
        )
    with pytest.raises(ValueError, match="30 cents"):
        plan_sessions(
            [Excerpt("e0", _material(keep_offset=29.99))],
            participants=("L01",),
            seed=3,
            pairs=("B/C",),
        )
    with pytest.raises(ValueError, match="5 cents"):
        plan_session(
            [Excerpt("e0", _material(planned_shift=4.99))],
            participant="L01",
            seed=1,
            pairs=("A/B",),
        )


def test_a_freeze_note_excerpt_is_dropped_from_a_b():
    """A real plan: the take drifts, but the freeze-only excerpt shifts 0."""
    notes = [
        Note(start=0.1, end=0.5, midi=60, confidence=0.9, deviation=-0.25),
        Note(start=4.1, end=4.5, midi=62, confidence=0.9, deviation=0.45),
    ]
    targets = {0: NoteTarget(0, 0.0), 1: NoteTarget(1, 0.0, "freeze")}
    plan = plan_correction(notes, targets)
    frozen = excerpt_material(plan.shifts[1:])
    assert frozen.drift_cents == pytest.approx(25.0)
    assert frozen.planned_shift_cents == 0.0
    study = plan_sessions(
        [Excerpt("e0", excerpt_material(plan.shifts[:1])), Excerpt("e1", frozen)],
        participants=("L01",),
        seed=5,
        pairs=("A/B",),
    )
    assert {row.excerpt for row in study.key if row.pair == "A/B"} == {"e0"}
    assert study.dropped == (DroppedTrial("e1", "A/B", "empty_a_b", 0.0),)


def test_excerpt_material_values_are_validated():
    with pytest.raises(ValueError, match="finite non-negative"):
        ExcerptMaterial(-1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        ExcerptMaterial(20.0, float("nan"), 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ExcerptMaterial"):
        Excerpt("e0", None)  # type: ignore[arg-type]


def test_the_plan_refuses_an_excerpt_below_the_twenty_cent_rule():
    with pytest.raises(ValueError, match="20 cents"):
        plan_sessions(
            [Excerpt("e0", _material(target_distance=19.0))],
            participants=("L01",),
            seed=3,
        )


def test_the_plan_refuses_an_excerpt_below_the_ten_cent_drift():
    with pytest.raises(ValueError, match="10 cents"):
        plan_sessions(
            [Excerpt("e0", _material(drift=9.0))],
            participants=("L01",),
            seed=3,
        )


def test_b_c_uses_only_excerpts_with_a_thirty_cent_keep_note():
    excerpts = [
        Excerpt("e0", _material(keep_offset=35.0)),
        Excerpt("e1", _material(keep_offset=12.0)),
    ]
    study = plan_sessions(
        excerpts, participants=("L01",), seed=3, pairs=("A/B", "B/C")
    )
    assert {row.excerpt for row in study.key if row.pair == "B/C"} == {"e0"}
    assert {row.excerpt for row in study.key if row.pair == "A/B"} == {"e0", "e1"}
    assert study.dropped == (DroppedTrial("e1", "B/C", "b_c_target", 12.0),)


def test_b_c_without_a_thirty_cent_keep_note_is_refused():
    with pytest.raises(ValueError, match="30 cents"):
        plan_sessions(
            [Excerpt("e0", _material(keep_offset=12.0))],
            participants=("L01",),
            seed=3,
            pairs=("B/C",),
        )


def test_an_empty_a_b_trial_is_dropped_and_logged():
    excerpts = [
        Excerpt("e0", _material(planned_shift=25.0)),
        Excerpt("e1", _material(planned_shift=3.0)),
    ]
    study = plan_sessions(excerpts, participants=("L01", "L02"), seed=7, pairs=("A/B",))
    assert {row.excerpt for row in study.key if row.pair == "A/B"} == {"e0"}
    assert study.dropped == (DroppedTrial("e1", "A/B", "empty_a_b", 3.0),)
    session = plan_session(excerpts, participant="L01", seed=7, pairs=("A/B",))
    assert session.dropped == (DroppedTrial("e1", "A/B", "empty_a_b", 3.0),)
    assert {trial.excerpt for trial in session.trials} == {"e0"}


def test_a_b_without_a_five_cent_shift_is_refused():
    with pytest.raises(ValueError, match="5 cents"):
        plan_session(
            [Excerpt("e0", _material(planned_shift=3.0))],
            participant="L01",
            seed=1,
            pairs=("A/B",),
        )


def test_response_and_rating_values_are_validated():
    with pytest.raises(ValueError, match="x_answer"):
        Response("100", "L01", True, 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confidence"):
        Response("100", "L01", 1, 0)
    with pytest.raises(ValueError, match="naturalness"):
        Rating(True, True, frozenset(), 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frozenset"):
        Rating(5, True, {"click"}, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="preferring 1"):
        Response(
            "100",
            "L01",
            1,
            3,
            preference=1,
            preference_scale=2,
            rating_1=_rating(),
            rating_2=_rating(),
        )

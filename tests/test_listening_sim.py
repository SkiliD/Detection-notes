"""The listening study simulated: the decision rule on known effects.

Each scenario sets one probability and reads the verdict. A strong design
validates; no preference effect refuses; a biased null pair or a chance B/C
identification leaves the target untested; a naturalness drop refuses.
"""

from __future__ import annotations

import math

import pytest

from v2m.core.listening import (
    Excerpt,
    ExcerptMaterial,
    StudyPlan,
    plan_session,
    plan_sessions,
)
from v2m.core.listening_sim import (
    ListenerEffect,
    simulate_session,
    simulate_study,
)


def _material() -> ExcerptMaterial:
    """Excerpt evidence that passes the 20/10/30/5 cent rules."""
    return ExcerptMaterial(
        target_distance_cents=30.0,
        drift_cents=12.0,
        planned_shift_cents=25.0,
        keep_offset_cents=35.0,
    )


def _plans() -> StudyPlan:
    excerpts = [
        Excerpt(f"e{index}", _material(), has_vibrato=(index < 2))
        for index in range(4)
    ]
    return plan_sessions(
        excerpts,
        participants=[f"L{index:02d}" for index in range(20)],
        seed=11,
        pairs=("A/B", "B/C"),
    )


def test_a_strong_effect_validates_the_design():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=2,
        replicates=300,
    )
    assert report.verdict == "validated", [
        (criterion.name, criterion.status, criterion.value, criterion.ci)
        for criterion in report.criteria
    ]
    assert report.criterion("A/B preference").status == "passed"
    assert report.criterion("B/C preference").status == "passed"
    assert report.null_biased is False


def test_no_preference_effect_is_refused():
    report = simulate_study(
        _plans(), ListenerEffect(prefer_design=0.5), seed=3, replicates=300
    )
    assert report.criterion("A/B preference").status == "failed"
    assert report.verdict == "refused"


def test_a_biased_null_pair_leaves_the_study_untested():
    report = simulate_study(
        _plans(), ListenerEffect(prefer_design=0.75, null_one=0.95), seed=4, replicates=300
    )
    assert report.null_biased
    assert report.criterion("null pair").status == "failed"
    assert report.verdict == "not_tested"


def test_chance_identification_leaves_the_target_untested():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=1.0,
            identify=0.5,
            vibrato_same_design=1.0,
            vibrato_same_control=1.0,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=5,
        replicates=300,
    )
    assert report.criterion("B/C identification").status == "failed"
    assert report.criterion("B/C preference").status == "not_tested"
    assert report.criterion("B artifacts").status == "passed"
    assert report.verdict == "not_tested"


def test_a_naturalness_drop_refuses_the_design():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            naturalness_design=3.5,
            naturalness_control=5.0,
        ),
        seed=6,
        replicates=300,
    )
    assert report.criterion("B naturalness").status == "failed"
    assert report.verdict == "refused"


def test_a_risen_artifact_rate_refuses_the_design():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            artifact_design=0.2,
            artifact_control=0.0,
        ),
        seed=7,
        replicates=300,
    )
    assert report.criterion("B artifacts").status == "failed"
    assert report.verdict == "refused"


def test_the_simulation_is_deterministic():
    plan = plan_session(
        [
            Excerpt("e0", _material(), has_vibrato=True),
            Excerpt("e1", _material()),
        ],
        participant="L01",
        seed=9,
    )
    effect = ListenerEffect()
    first = simulate_session(plan, effect, seed=9)
    second = simulate_session(plan, effect, seed=9)
    assert first == second


def test_the_effect_values_are_validated():
    with pytest.raises(ValueError, match="probability"):
        ListenerEffect(prefer_design=1.5)
    with pytest.raises(ValueError, match="mean"):
        ListenerEffect(naturalness_design=8.0)
    with pytest.raises(ValueError, match="naturalness_sd"):
        ListenerEffect(naturalness_sd=0.0)
    with pytest.raises(ValueError, match="order_bias"):
        ListenerEffect(order_bias=7.0)
    with pytest.raises(ValueError, match="order_bias"):
        ListenerEffect(order_bias=float("nan"))  # type: ignore[arg-type]


def _model_plans() -> StudyPlan:
    """More excerpts and trials, so the mixed model sees a stable sample."""
    excerpts = [
        Excerpt(f"m{index}", _material(), has_vibrato=(index < 2))
        for index in range(8)
    ]
    return plan_sessions(
        excerpts,
        participants=[f"L{index:02d}" for index in range(20)],
        seed=21,
        pairs=("A/B", "B/C"),
    )


def test_the_mixed_model_reads_the_design_effect():
    report = simulate_study(
        _model_plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=2,
        replicates=300,
    )
    model = next(item for item in report.descriptive.models if item.pair == "A/B")
    assert model.fit.converged
    assert model.fit.separated is False
    assert model.fit.observations == 160
    assert model.fit.log_odds == pytest.approx(math.log(3.0), abs=0.45)
    interval = model.fit.log_odds_ci
    assert interval is not None and interval.low > 0.5
    assert abs(model.fit.order_log_odds) < 0.5


def test_the_mixed_model_reads_a_presentation_bias():
    report = simulate_study(
        _model_plans(),
        ListenerEffect(
            prefer_design=0.5,
            identify=0.85,
            order_bias=1.0,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=12,
        replicates=300,
    )
    model = next(item for item in report.descriptive.models if item.pair == "A/B")
    # the simulator shifts +1 toward the version heard first, so the
    # baseline (design second) reads -1 and the 0/1 coefficient reads +2
    assert model.fit.log_odds == pytest.approx(-1.0, abs=0.5)
    assert model.fit.order_log_odds == pytest.approx(2.0, abs=0.6)
    interval = model.fit.order_ci
    assert interval is not None and interval.low > 1.0


def test_the_intention_and_the_preference_scale_follow_the_effect():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            intention_design=3.5,
            naturalness_design=5.0,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=6,
        replicates=300,
    )
    readings = {
        (reading.pair, reading.measure): reading.scale
        for reading in report.descriptive.scales
    }
    intention = readings[("A/B", "intention")]
    assert intention.mean == pytest.approx(-1.5, abs=0.4)
    assert intention.wilcoxon_p is not None and intention.wilcoxon_p < 0.001
    assert intention.rank_biserial is not None and intention.rank_biserial < -0.6
    scale = readings[("A/B", "preference scale")]
    assert scale.mean is not None and scale.mean > 0.5
    assert scale.rank_biserial is not None and scale.rank_biserial > 0.5
    assert scale.wilcoxon_p is not None and scale.wilcoxon_p < 0.001
    assert scale.zero == 0


def test_the_vibrato_reading_names_both_versions():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            vibrato_same_design=0.95,
            vibrato_same_control=0.5,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=13,
        replicates=300,
    )
    reading = next(item for item in report.descriptive.vibrato if item.pair == "B/C")
    assert reading.design_total == 2 * 20  # two excerpts carry a vibrato
    assert reading.control_total == 2 * 20
    assert reading.design_share is not None and reading.design_share > 0.85
    assert reading.control_share is not None and reading.control_share < 0.7
    assert reading.design_ci is not None and reading.control_ci is not None
    assert report.criterion("B vibrato").status == "passed"


def test_the_fisher_test_flags_the_artifact_rise():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            artifact_design=0.3,
            artifact_control=0.0,
        ),
        seed=7,
        replicates=300,
    )
    reading = next(item for item in report.descriptive.artifacts if item.pair == "A/B")
    assert reading.design_with > reading.control_with
    assert reading.fisher_p is not None and reading.fisher_p < 0.01
    assert report.criterion("B artifacts").status == "failed"


def test_ties_leave_the_model_and_stay_on_the_scale():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            tie=0.5,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=14,
        replicates=100,
    )
    ab = next(item for item in report.pairs if item.pair == "A/B")
    model = next(item for item in report.descriptive.models if item.pair == "A/B")
    assert ab.ties > 0
    assert ab.decided_preference < ab.answered
    # the forced choice drops the ties; the 7-point scale keeps them at 0
    assert model.fit.observations == ab.decided_preference
    scale = next(
        reading
        for reading in report.descriptive.scales
        if reading.pair == "A/B" and reading.measure == "preference scale"
    )
    assert scale.scale.zero == ab.ties
    assert scale.scale.count == ab.answered


def test_the_per_excerpt_table_covers_every_pair_and_excerpt():
    report = simulate_study(
        _plans(),
        ListenerEffect(
            prefer_design=0.75,
            identify=0.85,
            artifact_design=0.0,
            artifact_control=0.0,
        ),
        seed=2,
        replicates=100,
    )
    rows = report.descriptive.per_excerpt
    assert len(rows) == 8
    assert {(row.pair, row.excerpt) for row in rows} == {
        (pair, f"e{index}") for pair in ("A/B", "B/C") for index in range(4)
    }
    assert all(row.trials == 20 and row.answered == 20 for row in rows)
    # the table is the same responses as the pair report, cut by excerpt
    for pair in ("A/B", "B/C"):
        pair_rows = [row for row in rows if row.pair == pair]
        summary = next(item for item in report.pairs if item.pair == pair)
        assert sum(row.trials for row in pair_rows) == summary.trials
        assert sum(row.answered for row in pair_rows) == summary.answered
        assert (
            sum(row.decided_identification for row in pair_rows)
            == summary.decided_identification
        )
        assert (
            sum(row.decided_preference for row in pair_rows)
            == summary.decided_preference
        )
        assert all(row.identification is not None for row in pair_rows)
        assert all(
            row.design_share is not None and 0.0 <= row.design_share <= 1.0
            for row in pair_rows
        )

"""The study's statistics on data with a known answer.

The cases are the model's and the tests': a stated design preference must
come back on the log-odds scale, a stated presentation bias must land in the
order coefficient, the Wilcoxon test must find a shift and size it, and the
Fisher test must read one artifact table.
"""

from __future__ import annotations

import math

import pytest

from v2m.core.listening_stats import (
    ChoiceObservation,
    Observation,
    fisher_exact_p,
    fit_mixed_choice,
    summarize_paired_scale,
)


def _choices(
    seed: int,
    *,
    preference: float = 0.75,
    order_bias: float = 0.0,
    listeners: int = 24,
    excerpts: int = 8,
) -> list[ChoiceObservation]:
    import numpy as np

    rng = np.random.default_rng(seed)
    base = math.log(preference / (1.0 - preference))
    items: list[ChoiceObservation] = []
    for listener in range(listeners):
        for excerpt in range(excerpts):
            design_first = bool(rng.random() < 0.5)
            shift = order_bias if design_first else -order_bias
            probability = 1.0 / (1.0 + math.exp(-(base + shift)))
            items.append(
                ChoiceObservation(
                    f"L{listener:02d}",
                    f"e{excerpt}",
                    bool(rng.random() < probability),
                    design_first,
                )
            )
    return items


def _scale(values: list[float], participants: int = 1) -> list[Observation]:
    return [
        Observation(f"L{index % participants:02d}", "e1", value)
        for index, value in enumerate(values)
    ]


def test_the_mixed_model_recovers_the_design_preference():
    model = fit_mixed_choice(_choices(1))
    assert model is not None
    assert model.converged
    assert model.separated is False
    assert model.observations == 24 * 8
    assert model.log_odds == pytest.approx(math.log(0.75 / 0.25), abs=0.35)
    assert model.log_odds_ci.low > 0.4
    assert abs(model.order_log_odds) < 0.4
    assert model.order_ci.low < 0.0 < model.order_ci.high
    assert 0.05 <= model.listener_sd <= 4.0
    assert 0.05 <= model.excerpt_sd <= 4.0


def test_the_mixed_model_reads_the_presentation_side():
    model = fit_mixed_choice(_choices(2, preference=0.5, order_bias=1.0))
    assert model is not None
    # the shift is +1 on the side that came first, so the baseline (design
    # second) reads -1 and the 0/1 coefficient reads the difference, +2
    assert model.log_odds == pytest.approx(-1.0, abs=0.4)
    assert model.order_log_odds == pytest.approx(2.0, abs=0.6)
    assert model.order_ci.low > 1.0
    assert model.order_ci.high < 3.0


def test_the_mixed_model_refuses_a_sample_without_the_two_clusters():
    single_excerpt = [
        ChoiceObservation("L01", "e1", True, True),
        ChoiceObservation("L02", "e1", False, False),
        ChoiceObservation("L01", "e1", True, False),
        ChoiceObservation("L02", "e1", True, True),
    ]
    assert fit_mixed_choice(single_excerpt) is None
    single_listener = [
        ChoiceObservation("L01", f"e{index}", index % 2 == 0, index % 2 == 1)
        for index in range(6)
    ]
    assert fit_mixed_choice(single_listener) is None
    assert fit_mixed_choice([]) is None


def test_the_mixed_model_keeps_a_separated_pair_finite():
    choices = [
        ChoiceObservation(f"L{index:02d}", f"e{excerpt}", True, index % 2 == 0)
        for index in range(20)
        for excerpt in range(4)
    ]
    model = fit_mixed_choice(choices)
    assert model is not None
    assert model.separated is True
    assert model.log_odds > 0.0
    assert math.isfinite(model.log_odds)
    # a Wald interval around the bound would be an artefact, not a reading
    assert model.log_odds_ci is None
    assert model.order_ci is None


def test_the_mixed_model_recovers_listener_heterogeneity():
    import numpy as np

    rng = np.random.default_rng(7)
    items: list[ChoiceObservation] = []
    for listener in range(80):
        offset = float(rng.normal(0.0, 1.0))
        for excerpt in range(6):
            probability = 1.0 / (1.0 + math.exp(-(1.1 + offset)))
            items.append(
                ChoiceObservation(
                    f"L{listener:02d}",
                    f"e{excerpt}",
                    bool(rng.random() < probability),
                    bool(rng.random() < 0.5),
                )
            )
    model = fit_mixed_choice(items)
    assert model is not None
    assert model.listener_sd > 0.3
    assert model.log_odds == pytest.approx(1.1, abs=0.3)
    assert model.log_odds_ci is not None
    assert model.log_odds_ci.low < 1.1 < model.log_odds_ci.high


def test_the_wilcoxon_finds_a_shift_and_sizes_it():
    shifted = summarize_paired_scale(_scale([1.0, 2.0, 1.5, 1.0, 2.5, 1.2, 1.8, 2.2]))
    assert shifted is not None
    assert shifted.mean == pytest.approx(1.65)
    assert shifted.wilcoxon_p is not None and shifted.wilcoxon_p < 0.01
    assert shifted.rank_biserial == pytest.approx(1.0)
    assert shifted.positive == 8 and shifted.negative == 0 and shifted.zero == 0
    assert shifted.ci is not None

    ties = summarize_paired_scale(_scale([0.0, 0.0, 0.0]))
    assert ties is not None
    assert ties.wilcoxon_p is None
    assert ties.rank_biserial == 0.0
    assert ties.zero == 3
    assert ties.median == 0.0

    mixed = summarize_paired_scale(_scale([2.0, -2.0, 0.0]))
    assert mixed is not None
    assert mixed.rank_biserial == pytest.approx(0.0)
    assert mixed.wilcoxon_p == pytest.approx(1.0)
    assert summarize_paired_scale([]) is None


def test_fisher_reads_an_artifact_table():
    raised = fisher_exact_p(20, 80, 0, 80)
    assert raised is not None and raised < 1e-5
    assert fisher_exact_p(10, 80, 10, 80) == 1.0
    assert fisher_exact_p(0, 0, 0, 0) is None
    with pytest.raises(ValueError, match="cannot exceed"):
        fisher_exact_p(3, 2, 0, 5)
    with pytest.raises(ValueError, match="non-negative"):
        fisher_exact_p(-1, 5, 0, 5)

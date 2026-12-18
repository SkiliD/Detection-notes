"""A listening study simulated from a stated effect, with no audio.

The simulator answers a different question from the engine: not "is the
correction good?" but "does this protocol and its decision rule tell a good
correction from a bad one?". It builds a listener with fixed probabilities,
answers every planned trial, and runs the same pre-registered analysis the
real sessions use.

The model is deliberately simple and explicit:

- with probability `decide`, the listener commits to an identification;
  among those, `identify` is the chance of naming X's reference correctly;
- a committed preference names B with the probability a logistic draw
  gives: `prefer_design` sets the baseline log-odds and `order_bias` shifts
  it by that many log-odds toward whichever version came first, so the
  analysis can be tested against a known presentation-side effect;
  `tie` makes the answer "equal";
- naturalness and intention are normal draws around a version's mean,
  rounded and clipped to 1..7;
- vibrato and artifacts are independent Bernoulli answers per reference.

A validated verdict from this module proves the machinery, not the musical
design: the probabilities are assumed, not measured.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np

from .listening import (
    BOOTSTRAP_REPLICATES,
    BlindSession,
    KeyRow,
    ListeningReport,
    Preference,
    Rating,
    Response,
    SessionPlan,
    StudyPlan,
    XAnswer,
    analyze_sessions,
)

PROBABILITY_FIELDS = (
    "decide",
    "identify",
    "prefer_design",
    "tie",
    "vibrato_same_design",
    "vibrato_same_control",
    "artifact_design",
    "artifact_control",
    "null_one",
)
MEAN_FIELDS = (
    "naturalness_design",
    "naturalness_control",
    "intention_design",
    "intention_control",
)


@dataclass(frozen=True)
class ListenerEffect:
    """The listener the simulation assumes: one stated probability per answer."""

    decide: float = 0.85
    identify: float = 0.75
    prefer_design: float = 0.65
    # A log-odds shift toward whichever version came first: the mixed model
    # reads it back as `order_log_odds`, twice this value, because its
    # covariate is 0/1 and the shift is symmetric around 0.
    order_bias: float = 0.0
    tie: float = 0.0
    naturalness_design: float = 5.0
    naturalness_control: float = 5.0
    naturalness_sd: float = 0.8
    vibrato_same_design: float = 0.9
    vibrato_same_control: float = 0.9
    artifact_design: float = 0.05
    artifact_control: float = 0.05
    intention_design: float = 5.0
    intention_control: float = 5.0
    null_one: float = 0.5

    def __post_init__(self) -> None:
        for field in PROBABILITY_FIELDS:
            value = getattr(self, field)
            if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{field} must be a probability from 0 to 1")
        if not isinstance(self.naturalness_sd, (int, float)) or self.naturalness_sd <= 0.0:
            raise ValueError("naturalness_sd must be positive")
        if (
            isinstance(self.order_bias, bool)
            or not isinstance(self.order_bias, (int, float))
            or not math.isfinite(float(self.order_bias))
            or abs(float(self.order_bias)) > 6.0
        ):
            raise ValueError("order_bias must be a log-odds shift from -6 to 6")
        for field in MEAN_FIELDS:
            value = getattr(self, field)
            if not isinstance(value, (int, float)) or not 1.0 <= float(value) <= 7.0:
                raise ValueError(f"{field} must be a mean from 1 to 7")


def simulate_session(
    plan: SessionPlan, effect: ListenerEffect, *, seed: int = 0
) -> tuple[Response, ...]:
    """Answer every trial of one plan from the stated effect."""
    return _simulate(plan.blind, {row.code: row for row in plan.key}, effect, seed)


def simulate_study(
    study: StudyPlan,
    effect: ListenerEffect,
    *,
    seed: int = 0,
    replicates: int = BOOTSTRAP_REPLICATES,
    analysis_seed: int = 0,
) -> ListeningReport:
    """Simulate every listener of one study, then run the real analysis."""
    responses: list[Response] = []
    for index, session in enumerate(study.sessions):
        rows = {
            row.code: row
            for row in study.key
            if row.participant == session.participant
        }
        responses.extend(_simulate(session, rows, effect, seed + index))
    return analyze_sessions(
        study, responses, seed=analysis_seed, replicates=replicates
    )


def _simulate(
    session: BlindSession,
    key: Mapping[str, KeyRow],
    effect: ListenerEffect,
    seed: int,
) -> tuple[Response, ...]:
    rng = np.random.default_rng(seed)
    responses: list[Response] = []
    for trial in session.trials:
        row = key[trial.code]
        if row.pair == "A/A":
            if rng.random() >= effect.decide:
                answer: XAnswer = "undecided"
            else:
                answer = 1 if rng.random() < effect.null_one else 2
            responses.append(
                Response(
                    code=trial.code,
                    participant=session.participant,
                    x_answer=answer,
                    confidence=int(rng.integers(1, 6)),
                )
            )
            continue

        if rng.random() < effect.decide:
            correct = rng.random() < effect.identify
            x_value = row.x_label if correct else 3 - row.x_label
            x_answer = cast(XAnswer, x_value)
        else:
            x_answer = "undecided"

        if effect.tie > 0.0 and rng.random() < effect.tie:
            preference: Preference = "equal"
            scale = 0
        else:
            design = row.design_label
            assert design is not None
            shift = effect.order_bias if design == 1 else -effect.order_bias
            probability = _sigmoid(_logit(effect.prefer_design) + shift)
            chosen = design if rng.random() < probability else 3 - design
            preference = cast(Preference, chosen)
            magnitude = int(rng.integers(1, 4))
            scale = magnitude if chosen == 2 else -magnitude

        responses.append(
            Response(
                code=trial.code,
                participant=session.participant,
                x_answer=x_answer,
                confidence=int(rng.integers(1, 6)),
                preference=preference,
                preference_scale=scale,
                rating_1=_rating(row.version(1), effect, rng),
                rating_2=_rating(row.version(2), effect, rng),
            )
        )
    return tuple(responses)


def _rating(
    version: str, effect: ListenerEffect, rng: np.random.Generator
) -> Rating:
    design = version == "B"
    naturalness_mean = (
        effect.naturalness_design if design else effect.naturalness_control
    )
    intention_mean = effect.intention_design if design else effect.intention_control
    same_probability = (
        effect.vibrato_same_design if design else effect.vibrato_same_control
    )
    artifact_probability = effect.artifact_design if design else effect.artifact_control
    artifacts = (
        frozenset({"click"}) if rng.random() < artifact_probability else frozenset()
    )
    return Rating(
        naturalness=_bounded(naturalness_mean, effect.naturalness_sd, rng),
        vibrato_same=bool(rng.random() < same_probability),
        artifacts=artifacts,
        intention=_bounded(intention_mean, 1.0, rng),
    )


def _bounded(mean: float, sd: float, rng: np.random.Generator) -> int:
    return int(min(7, max(1, round(float(rng.normal(mean, sd))))))


def _logit(probability: float) -> float:
    """The log-odds of a probability, kept finite at 0 and 1."""
    clamped = min(max(float(probability), 1e-9), 1.0 - 1e-9)
    return math.log(clamped / (1.0 - clamped))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))


__all__ = ["ListenerEffect", "simulate_session", "simulate_study"]

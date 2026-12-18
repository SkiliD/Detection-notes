"""The statistics the pre-registered listening analysis asks for.

The thresholds and the verdict stay in `listening`; this module only
estimates. It knows nothing about pairs, codes or files:

- `cluster_bootstrap_mean` resamples listeners AND excerpts, the two-way
  cluster bootstrap the protocol fixes, so one listener who answered all the
  excerpts twice cannot pass for two independent ears;
- `fit_mixed_choice` fits the mixed logistic model of a forced choice:
  listener and excerpt as random intercepts, the side the design version was
  presented on as a fixed effect, by a Laplace approximation of the marginal
  likelihood;
- `summarize_paired_scale` gives a paired scale its mean, its cluster
  interval, a Wilcoxon signed-rank p-value and a rank-biserial size;
- `fisher_exact_p` reads a 2x2 artifact table.

The protocol calls these readings descriptive: the decision is conjunctive on
the fixed proportions and their intervals, never on one of these p-values.
The model is an approximation, and its docstring says where.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import stats
from scipy.optimize import minimize

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_ALPHA = 0.05
Z_95 = 1.959963984540054
# The Laplace fit refuses to leave this box. A coefficient that reaches the
# edge is a separated pair (every listener chose the same side), and the
# report says so instead of printing a meaningless huge number.
VARIANCE_FLOOR = 0.05
VARIANCE_CEILING = 4.0
COEFFICIENT_BOUND = 12.0


@dataclass(frozen=True)
class ConfidenceInterval:
    low: float
    high: float


@dataclass(frozen=True)
class Observation:
    """One analysis value, clustered by listener and excerpt."""

    participant: str
    excerpt: str
    value: float


def cluster_bootstrap_mean(
    observations: Sequence[Observation],
    *,
    seed: int = 0,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> ConfidenceInterval | None:
    """A 95 % percentile interval, resampling listeners AND excerpts.

    Each replicate draws listener multiplicities and excerpt multiplicities
    independently; an observation's weight is the product. This is the
    two-way cluster bootstrap the protocol asks for, not a resampling of
    individual trials, which would understate both dependencies. Fewer than
    two observations cannot support an interval: None.
    """
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if len(observations) < 2:
        return None
    listeners = sorted({o.participant for o in observations})
    excerpts = sorted({o.excerpt for o in observations})
    listener_index = {name: index for index, name in enumerate(listeners)}
    excerpt_index = {name: index for index, name in enumerate(excerpts)}
    left = np.array([listener_index[o.participant] for o in observations], dtype=int)
    right = np.array([excerpt_index[o.excerpt] for o in observations], dtype=int)
    values = np.array([o.value for o in observations], dtype=float)
    rng = np.random.default_rng(seed)
    left_uniform = np.full(len(listeners), 1.0 / len(listeners))
    right_uniform = np.full(len(excerpts), 1.0 / len(excerpts))
    samples: list[float] = []
    for _ in range(replicates):
        left_weight = rng.multinomial(len(listeners), left_uniform)[left]
        right_weight = rng.multinomial(len(excerpts), right_uniform)[right]
        weight = left_weight * right_weight
        total = float(weight.sum())
        if total > 0.0:
            samples.append(float(np.dot(values, weight) / total))
    if not samples:
        return None
    low, high = np.percentile(
        samples,
        [100 * BOOTSTRAP_ALPHA / 2, 100 * (1 - BOOTSTRAP_ALPHA / 2)],
    )
    return ConfidenceInterval(float(low), float(high))


@dataclass(frozen=True)
class ChoiceObservation:
    """One forced choice, read toward the design version.

    `design_first` is the presentation side: True when the design version was
    reference 1. It is the protocol's fixed order effect, and the model
    estimates how much a listener favours whichever side came first.
    """

    participant: str
    excerpt: str
    chosen_design: bool
    design_first: bool

    def __post_init__(self) -> None:
        if not isinstance(self.participant, str) or not self.participant.strip():
            raise ValueError("participant must be a non-empty string")
        if not isinstance(self.excerpt, str) or not self.excerpt.strip():
            raise ValueError("excerpt must be a non-empty string")
        if not isinstance(self.chosen_design, bool):
            raise ValueError("chosen_design must be a bool")
        if not isinstance(self.design_first, bool):
            raise ValueError("design_first must be a bool")


@dataclass(frozen=True)
class MixedChoiceModel:
    """A forced-choice mixed logistic fit, on the log-odds scale.

    `log_odds` is B's preference at the baseline side (design presented
    second); `order_log_odds` is the change when the design comes first, so
    it is twice the log-odds shift of one side against the other. Both
    intervals are None when the pair is separated: a Wald interval around a
    bound is an artefact, not a reading.
    """

    observations: int
    log_odds: float
    log_odds_ci: ConfidenceInterval | None
    order_log_odds: float
    order_ci: ConfidenceInterval | None
    listener_sd: float
    excerpt_sd: float
    separated: bool
    converged: bool


def fit_mixed_choice(
    observations: Sequence[ChoiceObservation],
    *,
    max_evaluations: int = 400,
    variance_floor: float = VARIANCE_FLOOR,
    variance_ceiling: float = VARIANCE_CEILING,
    coefficient_bound: float = COEFFICIENT_BOUND,
) -> MixedChoiceModel | None:
    """The protocol's mixed logistic model of the forced choice.

    The marginal likelihood is approximated by Laplace: the random effects
    are integrated out at their mode, with the log-determinant of the
    conditional Hessian as the correction. The random effects are crossed
    intercepts (one per listener, one per excerpt), so the two-way
    clustering of the bootstrap is the same dependence the model carries.
    Fixed effects are the intercept and the presentation side.

    The intervals are Wald intervals from the fixed-effect block of the
    joint information, which is the profile information at the mode; the
    variance components add their own uncertainty only at second order, so
    the interval is a little too narrow when the study has few excerpts.
    That is why the protocol keeps this model descriptive.

    None means the sample cannot support the fit: fewer than four answered
    choices, fewer than two listeners or two excerpts, or a singular
    fixed-effect design (for example every trial presents the design on the
    same side, so the order column has one value). A sample where every
    choice lands on one side is fitted, flagged `separated`, kept inside
    `coefficient_bound`, and reported with no interval.
    """
    items = tuple(observations)
    listeners = sorted({item.participant for item in items})
    excerpts = sorted({item.excerpt for item in items})
    if len(items) < 4 or len(listeners) < 2 or len(excerpts) < 2:
        return None
    if not 0.0 < variance_floor <= variance_ceiling:
        raise ValueError("the variance box must be positive and ordered")
    design = _choice_design(items, listeners, excerpts)
    log_floor = math.log(variance_floor)
    log_ceiling = math.log(variance_ceiling)
    warm: dict[str, np.ndarray | None] = {"u": None}

    def objective(theta: np.ndarray) -> float:
        beta = np.asarray(theta[:2], dtype=float)
        penalties = _effect_penalties(design, theta)
        mode = _mode(beta, design, penalties, warm["u"])
        warm["u"] = mode
        hessian = _u_hessian(design, beta, mode, penalties)
        sign, logdet = np.linalg.slogdet(hessian)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e10
        value = _penalized(design, beta, mode, penalties) + 0.5 * float(logdet)
        value += design.n_listeners * float(theta[2]) + design.n_excerpts * float(theta[3])
        return value if np.isfinite(value) else 1e10

    share = float(np.mean(design.y))
    clipped = min(max(share, 0.02), 0.98)
    start = np.array(
        [math.log(clipped / (1.0 - clipped)), 0.0, math.log(0.5), math.log(0.5)]
    )
    bounds = [
        (-coefficient_bound, coefficient_bound),
        (-coefficient_bound, coefficient_bound),
        (log_floor, log_ceiling),
        (log_floor, log_ceiling),
    ]
    result = minimize(
        objective,
        start,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 200, "maxfun": max_evaluations, "ftol": 1e-12, "gtol": 1e-6},
    )
    if not np.all(np.isfinite(result.x)):
        return None
    theta = np.asarray(result.x, dtype=float)
    beta = theta[:2]
    penalties = _effect_penalties(design, theta)
    mode = _mode(beta, design, penalties, warm["u"])
    joint = _joint_hessian(design, beta, mode, penalties)
    try:
        covariance = np.linalg.inv(joint)
    except np.linalg.LinAlgError:
        return None
    variance = np.diag(covariance)[:2]
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
        return None
    error = np.sqrt(variance)
    estimate = float(beta[0])
    order = float(beta[1])
    separated = (
        abs(estimate) >= coefficient_bound - 1e-6
        or abs(order) >= coefficient_bound - 1e-6
    )
    return MixedChoiceModel(
        observations=len(items),
        log_odds=estimate,
        log_odds_ci=None
        if separated
        else ConfidenceInterval(
            estimate - Z_95 * float(error[0]), estimate + Z_95 * float(error[0])
        ),
        order_log_odds=order,
        order_ci=None
        if separated
        else ConfidenceInterval(
            order - Z_95 * float(error[1]), order + Z_95 * float(error[1])
        ),
        listener_sd=float(math.exp(float(theta[2]))),
        excerpt_sd=float(math.exp(float(theta[3]))),
        separated=separated,
        converged=bool(result.success),
    )


@dataclass(frozen=True)
class _ChoiceDesign:
    """The arrays the Laplace fit reads, built once per pair."""

    y: np.ndarray
    order: np.ndarray
    left: np.ndarray
    right: np.ndarray
    n_listeners: int
    n_excerpts: int
    x: np.ndarray
    z: np.ndarray
    dimension: int

    def eta(self, beta: np.ndarray, mode: np.ndarray) -> np.ndarray:
        return (
            beta[0]
            + beta[1] * self.order
            + mode[self.left]
            + mode[self.n_listeners + self.right]
        )


def _choice_design(
    items: Sequence[ChoiceObservation],
    listeners: Sequence[str],
    excerpts: Sequence[str],
) -> _ChoiceDesign:
    listener_index = {name: index for index, name in enumerate(listeners)}
    excerpt_index = {name: index for index, name in enumerate(excerpts)}
    count = len(items)
    y = np.array([1.0 if item.chosen_design else 0.0 for item in items])
    order = np.array([1.0 if item.design_first else 0.0 for item in items])
    left = np.array([listener_index[item.participant] for item in items])
    right = np.array([excerpt_index[item.excerpt] for item in items])
    dimension = len(listeners) + len(excerpts)
    z = np.zeros((count, dimension))
    rows = np.arange(count)
    z[rows, left] = 1.0
    z[rows, len(listeners) + right] = 1.0
    x = np.column_stack([np.ones(count), order])
    return _ChoiceDesign(
        y=y,
        order=order,
        left=left,
        right=right,
        n_listeners=len(listeners),
        n_excerpts=len(excerpts),
        x=x,
        z=z,
        dimension=dimension,
    )


def _effect_penalties(design: _ChoiceDesign, theta: np.ndarray) -> np.ndarray:
    """One precision per random effect, from the two log standard deviations."""
    listener = 1.0 / math.exp(2.0 * float(theta[2]))
    excerpt = 1.0 / math.exp(2.0 * float(theta[3]))
    return np.concatenate(
        [np.full(design.n_listeners, listener), np.full(design.n_excerpts, excerpt)]
    )


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -60.0, 60.0)))


def _penalized(
    design: _ChoiceDesign,
    beta: np.ndarray,
    mode: np.ndarray,
    penalties: np.ndarray,
) -> float:
    eta = design.eta(beta, mode)
    likelihood = float(np.sum(np.logaddexp(0.0, eta) - design.y * eta))
    penalty = 0.5 * float(penalties @ (mode * mode))
    return likelihood + penalty


def _u_hessian(
    design: _ChoiceDesign,
    beta: np.ndarray,
    mode: np.ndarray,
    penalties: np.ndarray,
) -> np.ndarray:
    probability = _sigmoid(design.eta(beta, mode))
    weight = probability * (1.0 - probability)
    hessian = (design.z * weight[:, None]).T @ design.z
    hessian[np.diag_indices(design.dimension)] += penalties
    return hessian


def _joint_hessian(
    design: _ChoiceDesign,
    beta: np.ndarray,
    mode: np.ndarray,
    penalties: np.ndarray,
) -> np.ndarray:
    probability = _sigmoid(design.eta(beta, mode))
    weight = probability * (1.0 - probability)
    joint = np.hstack([design.x, design.z])
    hessian = (joint * weight[:, None]).T @ joint
    hessian[np.diag_indices(design.dimension + 2)] += np.concatenate(
        [[0.0, 0.0], penalties]
    )
    return hessian


def _mode(
    beta: np.ndarray,
    design: _ChoiceDesign,
    penalties: np.ndarray,
    start: np.ndarray | None,
) -> np.ndarray:
    """The random effects at their conditional mode for one beta.

    Newton with backtracking: the penalized objective is strictly convex in
    the random effects, so the mode is unique and the warm start from the
    previous outer step only saves iterations.
    """
    mode = np.zeros(design.dimension) if start is None else np.array(start, dtype=float)
    for _ in range(60):
        probability = _sigmoid(design.eta(beta, mode))
        gradient = design.z.T @ (probability - design.y) + penalties * mode
        hessian = _u_hessian(design, beta, mode, penalties)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        current = _penalized(design, beta, mode, penalties)
        factor = 1.0
        while factor > 1e-8:
            candidate = mode - factor * step
            if _penalized(design, beta, candidate, penalties) <= current - 1e-4 * factor * float(
                gradient @ step
            ):
                mode = candidate
                break
            factor *= 0.5
        else:
            break
        if float(np.max(np.abs(factor * step))) < 1e-10:
            break
    return mode


@dataclass(frozen=True)
class PairedScale:
    """One paired scale read toward the design version.

    `positive` counts the trials where the design scored higher, `negative`
    the opposite, `zero` the declared ties. `wilcoxon_p` is the two-sided
    signed-rank p-value on the non-zero differences, and `rank_biserial` its
    matched-pairs size, from -1 to 1.
    """

    count: int
    mean: float | None
    ci: ConfidenceInterval | None
    median: float | None
    positive: int
    negative: int
    zero: int
    wilcoxon_p: float | None
    rank_biserial: float | None


def summarize_paired_scale(
    observations: Sequence[Observation],
    *,
    seed: int = 0,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> PairedScale | None:
    """The mean, cluster interval, Wilcoxon test and size of one scale.

    All-zero differences carry no rank, so the p-value is None and the size
    is 0.0: the protocol asks for the size of the effect beside the p-value,
    and a page of ties is a real answer, not a missing one.
    """
    values = [float(item.value) for item in observations]
    if not values:
        return None
    nonzero = [value for value in values if value != 0.0]
    p_value: float | None = None
    size = 0.0
    if nonzero:
        # scipy's stubs leave its result object untyped, so the p-value is
        # read through a cast rather than an ignore: a wrong field name still
        # fails at runtime here.
        test = cast(Any, stats.wilcoxon(nonzero, alternative="two-sided"))
        p_value = float(test.pvalue)
        ranks = stats.rankdata([abs(value) for value in nonzero])
        signs = np.array([value > 0.0 for value in nonzero])
        total = float(np.sum(ranks))
        if total > 0.0:
            size = (2.0 * float(np.sum(ranks[signs])) - total) / total
    return PairedScale(
        count=len(values),
        mean=float(np.mean(values)),
        ci=cluster_bootstrap_mean(observations, seed=seed, replicates=replicates),
        median=float(np.median(values)),
        positive=sum(1 for value in values if value > 0),
        negative=sum(1 for value in values if value < 0),
        zero=sum(1 for value in values if value == 0),
        wilcoxon_p=p_value,
        rank_biserial=size,
    )


def fisher_exact_p(
    design_with: int,
    design_total: int,
    control_with: int,
    control_total: int,
) -> float | None:
    """The two-sided Fisher exact p of an artifact table, or None.

    The table is version by artifact: how many design renders carry at
    least one artifact against how many do not, and the same for the
    control. An empty version cannot make a table: None.
    """
    for value in (design_with, design_total, control_with, control_total):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("artifact counts must be non-negative integers")
    if design_with > design_total or control_with > control_total:
        raise ValueError("an artifact count cannot exceed its total")
    if design_total == 0 or control_total == 0:
        return None
    table = [
        [design_with, design_total - design_with],
        [control_with, control_total - control_with],
    ]
    result = cast(Any, stats.fisher_exact(table))
    return float(result[1])


__all__ = [
    "BOOTSTRAP_ALPHA",
    "BOOTSTRAP_REPLICATES",
    "ChoiceObservation",
    "ConfidenceInterval",
    "MixedChoiceModel",
    "Observation",
    "PairedScale",
    "cluster_bootstrap_mean",
    "fisher_exact_p",
    "fit_mixed_choice",
    "summarize_paired_scale",
]

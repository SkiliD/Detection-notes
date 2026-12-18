"""The blind A/B/X session: trial plan, key, responses, pre-registered analysis.

The protocol is `docs/project/correction-justesse-ecoute-abx.md`. This module
owns the part that can be built before any audio engine exists: it pairs the
versions, draws the blind codes and the presentation order, keeps the key away
from what the player shows, joins the responses to the key, and computes the
criteria that were fixed before the first listener.

Three separations make the blindness testable:

- `BlindTrial` carries a code, an excerpt and whether the trial is the null
  pair. It never names a version or the pair.
- `BlindSession` bundles one listener's blind trials and seed. The player is
  handed this view, never the key.
- `StudyPlan` draws one three-digit code pool for the whole study, so a code
  names the same render for every listener.
- `KeyRow` carries the pair, the two versions and which reference X copies.
  The player must not read it; the analysis cannot work without it.
- `Response` carries only what a listener said. The analysis checks it
  against the key, so a null trial cannot smuggle a preference and a real
  trial cannot omit its two ratings.

The statistics are the protocol's: proportions with a two-way cluster
bootstrap (listeners and excerpts are resampled), and the eight criteria with
their fixed thresholds. The verdict is conjunctive. A biased null pair makes
the preference comparisons uninterpretable, so it yields `not_tested`, not
`refused`; a failed measured criterion yields `refused`.

The plan applies the protocol's material rules before it draws a trial: the
20-cent target gap and the 10-cent drift refuse an excerpt, the 30-cent
keep/freeze offset gates B/C, and an A/B trial below a 5-cent planned shift
is dropped and recorded. The measurements come from a correction plan
(`excerpt_material`), never from a guess.

The descriptive block runs beside the criteria and answers the protocol's
other questions: the forced choice fitted by a mixed logistic model (listener
and excerpt as random intercepts, presentation side as a fixed effect), the
naturalness, intention and preference scale as paired readings with a
Wilcoxon test and a size, the vibrato share for B and for its control (C on
the B/C pair), a Fisher test on the artifact counts, and one row per excerpt
so a single excerpt cannot carry the whole effect. None of those readings
changes the verdict; the thresholds above decide.

No audio, no file naming and no GUI live here. The simulator in
`listening_sim` builds responses from a stated effect, so the whole chain is
exercised before a single take is rendered.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .listening_material import ExcerptMaterial, excerpt_material
from .listening_stats import (
    BOOTSTRAP_REPLICATES,
    ChoiceObservation,
    ConfidenceInterval,
    MixedChoiceModel,
    Observation,
    PairedScale,
    cluster_bootstrap_mean,
    fisher_exact_p,
    fit_mixed_choice,
    summarize_paired_scale,
)

Pair = Literal["A/B", "B/C", "B/D", "B/E", "A/A"]
Version = Literal["A", "B", "C", "D", "E"]
XAnswer = Literal[1, 2, "undecided"]
Preference = Literal[1, 2, "equal"]
CriterionStatus = Literal["passed", "failed", "not_tested", "not_measured"]
Verdict = Literal["validated", "refused", "not_tested", "empty"]

REAL_PAIRS: tuple[Pair, ...] = ("A/B", "B/C", "B/D", "B/E")
DEFAULT_PAIRS: tuple[Pair, ...] = ("A/B", "B/C")
DESIGN_VERSION: Version = "B"
CONTROL_VERSION: Mapping[Pair, Version] = {
    "A/B": "A",
    "B/C": "C",
    "B/D": "D",
    "B/E": "E",
    "A/A": "A",
}
PAIR_VERSIONS: Mapping[Pair, frozenset[Version]] = {
    "A/B": frozenset({"A", "B"}),
    "B/C": frozenset({"B", "C"}),
    "B/D": frozenset({"B", "D"}),
    "B/E": frozenset({"B", "E"}),
    "A/A": frozenset({"A"}),
}
ARTIFACTS = frozenset(
    {"click", "roughness", "metallic", "formants", "level_jump", "other"}
)
# The protocol's fixed thresholds, in one place: nobody edits a decision rule
# after seeing the responses.
PREFERENCE_MIN = 0.60
PREFERENCE_CI_FLOOR = 0.50
NATURALNESS_MAX_DROP = 0.5
NATURALNESS_CI_FLOOR = -1.0
VIBRATO_SAME_MIN = 0.80
ARTIFACT_MAX_RISE = 0.05
REAL_TRIAL_MAX = 24
CODE_MIN = 100
CODE_MAX = 999
# The protocol's material rules, in one place. The 20-cent and 10-cent rules
# are stated for the take; the plan applies them to the excerpt, because an
# excerpt that cannot show the effect measures nothing. The 30-cent rule
# protects the B/C control, and the last is the "B is identical to A" cut.
SELECT_MIN_TARGET_CENTS = 20.0
SELECT_MIN_DRIFT_CENTS = 10.0
SELECT_MIN_B_C_OFFSET_CENTS = 30.0
AB_EMPTY_SHIFT_CENTS = 5.0


@dataclass(frozen=True)
class Excerpt:
    """One excerpt of the study: what the player queues, never a version.

    `material` is the planning evidence the selection rules read; the player
    never shows it. `has_vibrato` comes from the target annotation (the
    original take A). It is what the vibrato criterion counts;
    `render_sha256` and `plan_sha256` bind the excerpt to the renders the
    engine will write.
    """

    id: str
    material: ExcerptMaterial
    has_vibrato: bool = False
    target_source: str = "score"
    render_sha256: str | None = None
    plan_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("excerpt id must be a non-empty string")
        if not isinstance(self.material, ExcerptMaterial):
            raise ValueError("excerpt material must be an ExcerptMaterial")
        if not isinstance(self.has_vibrato, bool):
            raise ValueError("has_vibrato must be a bool")
        if not isinstance(self.target_source, str) or not self.target_source.strip():
            raise ValueError("target_source must be a non-empty string")
        for field in ("render_sha256", "plan_sha256"):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{field} must be a non-empty string or None")


DropReason = Literal["empty_a_b", "b_c_target"]


@dataclass(frozen=True)
class DroppedTrial:
    """A trial the material rules left out, kept for the study's record.

    `empty_a_b` is the protocol's "B identical to A" trial: the planned
    shift is below 5 cents, so it cannot show a preference and it is not
    presented. `b_c_target` is an excerpt with no keep/freeze note 30 cents
    from its semitone: C would barely differ from B, so the excerpt gets no
    B/C trial but stays in the study for the other pairs.
    """

    excerpt: str
    pair: Pair
    reason: DropReason
    value_cents: float


@dataclass(frozen=True)
class BlindTrial:
    """What the player may show: a code, an excerpt, and the task type."""

    order: int
    code: str
    excerpt: str
    null: bool

    def __post_init__(self) -> None:
        if not isinstance(self.order, int) or isinstance(self.order, bool) or self.order < 1:
            raise ValueError("trial order must be a positive integer")
        _check_code(self.code)
        if not isinstance(self.excerpt, str) or not self.excerpt.strip():
            raise ValueError("trial excerpt must be a non-empty string")
        if not isinstance(self.null, bool):
            raise ValueError("trial null must be a bool")


@dataclass(frozen=True)
class KeyRow:
    """One trial's secret: the listener, the pair, both versions, X's version."""

    participant: str
    order: int
    code: str
    excerpt: str
    pair: Pair
    version_1: Version
    version_2: Version
    version_x: Version
    target_source: str
    has_vibrato: bool
    render_sha256: str | None = None
    plan_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.participant, str) or not self.participant.strip():
            raise ValueError("key participant must be a non-empty string")
        if not isinstance(self.order, int) or isinstance(self.order, bool) or self.order < 1:
            raise ValueError("key order must be a positive integer")
        _check_code(self.code)
        if not isinstance(self.excerpt, str) or not self.excerpt.strip():
            raise ValueError("key excerpt must be a non-empty string")
        if self.pair not in PAIR_VERSIONS:
            raise ValueError(f"unknown pair: {self.pair!r}")
        if not isinstance(self.target_source, str) or not self.target_source.strip():
            raise ValueError("target_source must be a non-empty string")
        if not isinstance(self.has_vibrato, bool):
            raise ValueError("has_vibrato must be a bool")
        expected = PAIR_VERSIONS[self.pair]
        if {self.version_1, self.version_2} != expected:
            raise ValueError(
                f"pair {self.pair} needs versions {sorted(expected)}, "
                f"got {self.version_1}/{self.version_2}"
            )
        if self.version_x not in (self.version_1, self.version_2):
            raise ValueError("version_x must copy one of the two references")
        if self.pair == "A/A" and self.version_x != "A":
            raise ValueError("the null pair always presents A and copies A")

    @property
    def x_label(self) -> int:
        """The reference number X copies: 1 or 2."""
        return 1 if self.version_x == self.version_1 else 2

    @property
    def design_label(self) -> int | None:
        """The reference number holding B, or None on the null pair."""
        if self.pair == "A/A":
            return None
        return 1 if self.version_1 == DESIGN_VERSION else 2

    def version(self, label: int) -> Version:
        """The version under reference 1 or 2."""
        if label == 1:
            return self.version_1
        if label == 2:
            return self.version_2
        raise ValueError("label must be 1 or 2")


@dataclass(frozen=True)
class BlindSession:
    """What the player gets: the listener, the seed, and the blind trials.

    This object has no key and no version. The blindness is structural: the
    player is handed a `BlindSession`, while the operator keeps the
    `SessionPlan` or `StudyPlan` that owns the key.
    """

    participant: str
    seed: int
    trials: tuple[BlindTrial, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.participant, str) or not self.participant.strip():
            raise ValueError("participant must be a non-empty string")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if not self.trials:
            raise ValueError("a session needs at least one trial")
        codes: set[str] = set()
        for expected, trial in enumerate(self.trials, start=1):
            if trial.order != expected:
                raise ValueError("trial orders must be 1..n in presentation order")
            if trial.code in codes:
                raise ValueError(f"duplicate trial code: {trial.code}")
            codes.add(trial.code)


@dataclass(frozen=True)
class SessionPlan:
    """One listener's blind session plus the separate key.

    The player must be handed `blind`; the key lives here for the operator
    and the analysis. `StudyPlan` does the same for the whole study.
    """

    blind: BlindSession
    key: tuple[KeyRow, ...]
    dropped: tuple[DroppedTrial, ...] = ()

    def __post_init__(self) -> None:
        _check_session(self.blind, self.key)

    @property
    def participant(self) -> str:
        return self.blind.participant

    @property
    def seed(self) -> int:
        return self.blind.seed

    @property
    def trials(self) -> tuple[BlindTrial, ...]:
        return self.blind.trials

    def key_row(self, code: str) -> KeyRow:
        """The secret of one code; only the analysis and the operator read it."""
        for row in self.key:
            if row.code == code:
                return row
        raise KeyError(f"no key for code {code}")

    def key_rows(self) -> tuple[dict[str, object], ...]:
        """The key as plain rows, ready for `key.csv`."""
        return tuple(
            {
                "participant": row.participant,
                "seed": self.seed,
                "order": row.order,
                "code": row.code,
                "excerpt": row.excerpt,
                "pair": row.pair,
                "version_1": row.version_1,
                "version_2": row.version_2,
                "version_x": row.version_x,
                "target_source": row.target_source,
                "has_vibrato": row.has_vibrato,
                "render_sha256": row.render_sha256,
                "plan_sha256": row.plan_sha256,
            }
            for row in self.key
        )

    def write_key_csv(self, path: Path | str) -> None:
        """Write the key in its own file, never beside a file a listener hears."""
        _write_key_rows(path, self.key_rows())


@dataclass(frozen=True)
class StudyPlan:
    """All blind sessions and one key for the whole study."""

    sessions: tuple[BlindSession, ...]
    key: tuple[KeyRow, ...]
    dropped: tuple[DroppedTrial, ...] = ()

    def __post_init__(self) -> None:
        if not self.sessions:
            raise ValueError("a study needs at least one session")
        names = [session.participant for session in self.sessions]
        if len(set(names)) != len(names):
            raise ValueError("each session must belong to a distinct participant")
        grouped: dict[str, list[KeyRow]] = {name: [] for name in names}
        for row in self.key:
            if row.participant not in grouped:
                raise ValueError(f"key row for unknown participant: {row.participant}")
            grouped[row.participant].append(row)
        for session in self.sessions:
            _check_session(session, grouped[session.participant])
        codes = [row.code for row in self.key]
        if len(set(codes)) != len(codes):
            raise ValueError("trial codes must be unique across the study")

    def session(self, participant: str) -> BlindSession:
        """The blind session of one listener."""
        for session in self.sessions:
            if session.participant == participant:
                return session
        raise KeyError(f"no session for participant {participant}")

    def key_row(self, participant: str, code: str) -> KeyRow:
        """The secret of one listener's code."""
        for row in self.key:
            if row.participant == participant and row.code == code:
                return row
        raise KeyError(f"no key for {participant} / {code}")

    def key_rows(self) -> tuple[dict[str, object], ...]:
        """The whole key as plain rows, seeded per listener."""
        seeds = {session.participant: session.seed for session in self.sessions}
        return tuple(
            {
                "participant": row.participant,
                "seed": seeds[row.participant],
                "order": row.order,
                "code": row.code,
                "excerpt": row.excerpt,
                "pair": row.pair,
                "version_1": row.version_1,
                "version_2": row.version_2,
                "version_x": row.version_x,
                "target_source": row.target_source,
                "has_vibrato": row.has_vibrato,
                "render_sha256": row.render_sha256,
                "plan_sha256": row.plan_sha256,
            }
            for row in self.key
        )

    def write_key_csv(self, path: Path | str) -> None:
        """Write the study key in its own file, apart from every render."""
        _write_key_rows(path, self.key_rows())


def _check_session(session: BlindSession, rows: Sequence[KeyRow]) -> None:
    if len(rows) != len(session.trials):
        raise ValueError("trials and key must have the same non-zero length")
    codes: set[str] = set()
    for expected, trial, row in zip(
        range(1, len(session.trials) + 1), session.trials, rows, strict=True
    ):
        if trial.order != expected or row.order != expected:
            raise ValueError("trial orders must be 1..n in presentation order")
        if row.participant != session.participant:
            raise ValueError("key and session participants differ")
        if trial.code != row.code:
            raise ValueError("trial and key codes differ")
        if trial.excerpt != row.excerpt:
            raise ValueError("trial and key excerpts differ")
        if trial.null != (row.pair == "A/A"):
            raise ValueError("only the null pair is a null trial")
        if trial.code in codes:
            raise ValueError(f"duplicate trial code: {trial.code}")
        codes.add(trial.code)


def _write_key_rows(path: Path | str, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty key")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Rating:
    """One reference's ratings after a real trial."""

    naturalness: int
    vibrato_same: bool
    artifacts: frozenset[str]
    intention: int

    def __post_init__(self) -> None:
        for field in ("naturalness", "intention"):
            value = getattr(self, field)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= 7
            ):
                raise ValueError(f"{field} must be an integer from 1 to 7")
        if not isinstance(self.vibrato_same, bool):
            raise ValueError("vibrato_same must be a bool")
        if not isinstance(self.artifacts, frozenset):
            raise ValueError("artifacts must be a frozenset")
        if not self.artifacts <= ARTIFACTS:
            raise ValueError(f"unknown artifact: {sorted(self.artifacts - ARTIFACTS)}")


@dataclass(frozen=True)
class Response:
    """One trial's answers, as the listener gave them.

    A null trial answers identification and confidence only. A real trial
    also forces a preference and rates both references; `equal` is the
    allowed no-preference answer and is analysed apart.
    """

    code: str
    participant: str
    x_answer: XAnswer
    confidence: int
    preference: Preference | None = None
    preference_scale: int | None = None
    rating_1: Rating | None = None
    rating_2: Rating | None = None

    def __post_init__(self) -> None:
        _check_code(self.code)
        if not isinstance(self.participant, str) or not self.participant.strip():
            raise ValueError("response participant must be a non-empty string")
        if isinstance(self.x_answer, bool) or self.x_answer not in (1, 2, "undecided"):
            raise ValueError("x_answer must be 1, 2 or 'undecided'")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, int)
            or not 1 <= self.confidence <= 5
        ):
            raise ValueError("confidence must be an integer from 1 to 5")
        if isinstance(self.preference, bool) or self.preference not in (
            1,
            2,
            "equal",
            None,
        ):
            raise ValueError("preference must be 1, 2, 'equal' or None")
        if self.preference_scale is not None:
            if (
                not isinstance(self.preference_scale, int)
                or isinstance(self.preference_scale, bool)
                or not -3 <= self.preference_scale <= 3
            ):
                raise ValueError("preference_scale must be an integer from -3 to 3")
        has_rating = self.rating_1 is not None or self.rating_2 is not None
        if self.preference is None:
            if has_rating or self.preference_scale is not None:
                raise ValueError("a trial without preference carries no ratings")
        else:
            if self.rating_1 is None or self.rating_2 is None:
                raise ValueError("a preference needs both reference ratings")
            if self.preference_scale is None:
                raise ValueError("a preference needs its 7-point scale")
            if self.preference == "equal":
                if self.preference_scale != 0:
                    raise ValueError("an equal preference has scale 0")
            elif self.preference == 1 and self.preference_scale > 0:
                raise ValueError("preferring 1 needs a scale of -3..0")
            elif self.preference == 2 and self.preference_scale < 0:
                raise ValueError("preferring 2 needs a scale of 0..3")


@dataclass(frozen=True)
class PairReport:
    """One pair's identification, preference and quality readings."""

    pair: Pair
    trials: int
    answered: int
    decided_identification: int
    correct_identification: int
    identification: float | None
    identification_ci: ConfidenceInterval | None
    decided_preference: int
    design_preferred: int
    design_share: float | None
    design_ci: ConfidenceInterval | None
    ties: int
    naturalness_difference: float | None
    naturalness_ci: ConfidenceInterval | None
    vibrato_same_share: float | None
    vibrato_ci: ConfidenceInterval | None
    artifact_difference: float | None
    artifact_ci: ConfidenceInterval | None


@dataclass(frozen=True)
class PairModel:
    """One pair's forced choice, fitted by the mixed logistic model."""

    pair: Pair
    fit: MixedChoiceModel


@dataclass(frozen=True)
class ScaleReading:
    """One paired scale of one pair: naturalness, intention or the scale."""

    pair: Pair
    measure: str
    scale: PairedScale


@dataclass(frozen=True)
class VibratoReading:
    """The "vibrato unchanged" share of the design and of its control."""

    pair: Pair
    design_same: int
    design_total: int
    design_share: float | None
    design_ci: ConfidenceInterval | None
    control_same: int
    control_total: int
    control_share: float | None
    control_ci: ConfidenceInterval | None


@dataclass(frozen=True)
class ArtifactReading:
    """Artifact counts per version and the Fisher exact test on them."""

    pair: Pair
    design_with: int
    design_total: int
    control_with: int
    control_total: int
    difference: float | None
    ci: ConfidenceInterval | None
    fisher_p: float | None


@dataclass(frozen=True)
class ExcerptReading:
    """One excerpt of one pair, so a single excerpt cannot carry the effect."""

    pair: Pair
    excerpt: str
    trials: int
    answered: int
    decided_identification: int
    identification: float | None
    decided_preference: int
    design_share: float | None
    naturalness_difference: float | None
    intention_difference: float | None
    preference_scale_mean: float | None
    design_artifacts: int
    control_artifacts: int


@dataclass(frozen=True)
class DescriptiveReport:
    """The pre-registered descriptive readings, apart from the verdict."""

    models: tuple[PairModel, ...]
    scales: tuple[ScaleReading, ...]
    vibrato: tuple[VibratoReading, ...]
    artifacts: tuple[ArtifactReading, ...]
    per_excerpt: tuple[ExcerptReading, ...]


@dataclass(frozen=True)
class CriterionResult:
    """One pre-registered criterion, with its value and interval."""

    name: str
    status: CriterionStatus
    value: float | None
    ci: ConfidenceInterval | None


@dataclass(frozen=True)
class ListeningReport:
    """The whole session's readings, criteria and conjunctive verdict."""

    participant_count: int
    trial_count: int
    answered_count: int
    null_share: float | None
    null_ci: ConfidenceInterval | None
    null_biased: bool
    pairs: tuple[PairReport, ...]
    descriptive: DescriptiveReport
    criteria: tuple[CriterionResult, ...]
    verdict: Verdict

    def criterion(self, name: str) -> CriterionResult | None:
        for result in self.criteria:
            if result.name == name:
                return result
        return None


@dataclass(frozen=True)
class _Joined:
    participant: str
    excerpt: str
    row: KeyRow
    response: Response


def plan_session(
    excerpts: Sequence[Excerpt],
    *,
    participant: str,
    seed: int,
    pairs: Sequence[Pair] = DEFAULT_PAIRS,
    max_trials: int = REAL_TRIAL_MAX,
    rotation: int = 0,
    include_null: bool = True,
) -> SessionPlan:
    """One listener's plan: a shuffled bank, a rotation, and a null pair first.

    Every pair gets at least one trial; the rest of the bank is cut to
    `max_trials` in the shuffled order. `rotation` is the Latin-square step
    across participants: the same bank, rotated, so position does not favour
    one excerpt or pair.
    """
    pairs = _checked_pairs(pairs)
    excerpts = _checked_excerpts(excerpts)
    _check_limits(max_trials, pairs)
    pools, dropped = _planning_pools(excerpts, pairs)
    bank = _base_bank(pools, pairs, seed)
    plan = _plan_from_bank(
        bank,
        pairs=pairs,
        participant=participant,
        seed=seed,
        max_trials=max_trials,
        rotation=rotation,
        include_null=include_null,
    )
    return replace(plan, dropped=dropped)


def plan_sessions(
    excerpts: Sequence[Excerpt],
    *,
    participants: Sequence[str],
    seed: int,
    pairs: Sequence[Pair] = DEFAULT_PAIRS,
    max_trials: int = REAL_TRIAL_MAX,
    include_null: bool = True,
) -> StudyPlan:
    """All listeners share one base order and one three-digit code pool.

    This is the protocol's Latin square: the excerpt order is shuffled once,
    participant i starts at rotation i, and the reference/X coins are drawn
    from a distinct seed. The same draw never serves two participants. Codes
    are drawn once for the whole study, so a code names one render everywhere
    and one study-wide `key.csv` covers every listener.
    """
    participants = tuple(participants)
    if not participants:
        raise ValueError("at least one participant is required")
    if any(not isinstance(name, str) or not name.strip() for name in participants):
        raise ValueError("participant names must be non-empty strings")
    if len(set(participants)) != len(participants):
        raise ValueError("participant names must be unique")
    pairs = _checked_pairs(pairs)
    excerpts = _checked_excerpts(excerpts)
    _check_limits(max_trials, pairs)
    pools, dropped = _planning_pools(excerpts, pairs)
    bank = _base_bank(pools, pairs, seed)
    per_session = len(_select(bank, pairs, max_trials)) + (1 if include_null else 0)
    total = per_session * len(participants)
    if total > CODE_MAX - CODE_MIN + 1:
        raise ValueError("the study needs more codes than three digits allow")
    codes = [
        f"{int(code):03d}"
        for code in np.random.default_rng(seed).choice(
            np.arange(CODE_MIN, CODE_MAX + 1), size=total, replace=False
        )
    ]
    plans = tuple(
        _plan_from_bank(
            bank,
            pairs=pairs,
            participant=name,
            seed=seed + index + 1,
            max_trials=max_trials,
            rotation=index,
            include_null=include_null,
            codes=codes[index * per_session : (index + 1) * per_session],
        )
        for index, name in enumerate(participants)
    )
    return StudyPlan(
        sessions=tuple(plan.blind for plan in plans),
        key=tuple(row for plan in plans for row in plan.key),
        dropped=dropped,
    )


def analyze_sessions(
    source: Sequence[SessionPlan] | StudyPlan,
    responses: Sequence[Response],
    *,
    seed: int = 0,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> ListeningReport:
    """Join responses to keys and apply the pre-registered criteria.

    A `StudyPlan` or a list of `SessionPlan` is accepted. Unknown, duplicate
    and mismatched responses are refused, not ignored: a silently dropped row
    would change a proportion. Missing trials are allowed (the protocol
    excludes a listener below 80 % completion before analysis), and are
    reported as `answered` against `trials`.
    """
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if isinstance(source, StudyPlan):
        sessions = source.sessions
        key_rows = source.key
    else:
        plans = tuple(source)
        sessions = tuple(plan.blind for plan in plans)
        key_rows = tuple(row for plan in plans for row in plan.key)
    participants = [session.participant for session in sessions]
    if len(set(participants)) != len(participants):
        raise ValueError("each plan must belong to a distinct participant")
    keys: dict[tuple[str, str], KeyRow] = {
        (row.participant, row.code): row for row in key_rows
    }
    if not keys:
        return _empty_report()

    by_code: dict[tuple[str, str], Response] = {}
    for response in responses:
        key = (response.participant, response.code)
        if key in by_code:
            raise ValueError(f"duplicate response for {key[0]} / {key[1]}")
        if key not in keys:
            raise ValueError(f"response {key[0]} / {key[1]} has no key")
        by_code[key] = response

    joined: list[_Joined] = []
    for (participant, code), row in keys.items():
        response = by_code.get((participant, code))
        if response is None:
            continue
        _validate_against_key(row, response)
        joined.append(_Joined(participant, row.excerpt, row, response))
    if not joined:
        return _empty_report()

    present: set[Pair] = {row.pair for row in keys.values() if row.pair != "A/A"}
    by_pair: dict[Pair, list[_AnsweredTrial]] = {pair: [] for pair in present}
    null: list[Observation] = []
    for item in joined:
        if item.row.pair == "A/A":
            if item.response.x_answer in (1, 2):
                null.append(
                    Observation(
                        item.participant,
                        item.excerpt,
                        1.0 if item.response.x_answer == 1 else 0.0,
                    )
                )
            continue
        by_pair[item.row.pair].append(_answered_trial(item))

    reports = tuple(
        _pair_report(pair, by_pair[pair], keys, seed=seed, replicates=replicates)
        for pair in REAL_PAIRS
        if pair in present
    )
    by_report: dict[Pair, PairReport] = {report.pair: report for report in reports}
    criteria = _criteria(present, by_report, null, seed=seed, replicates=replicates)
    null_ci = cluster_bootstrap_mean(null, seed=seed, replicates=replicates)
    null_share = _mean([o.value for o in null])
    null_biased = next(c for c in criteria if c.name == "null pair").status == "failed"
    return ListeningReport(
        participant_count=len({item.participant for item in joined}),
        trial_count=len(keys),
        answered_count=len(joined),
        null_share=null_share,
        null_ci=null_ci,
        null_biased=null_biased,
        pairs=reports,
        descriptive=_descriptive(
            present, by_pair, keys, seed=seed, replicates=replicates
        ),
        criteria=criteria,
        verdict=_verdict(criteria),
    )


@dataclass(frozen=True)
class _AnsweredTrial:
    """One real trial reduced to the paired readings every analysis shares."""

    participant: str
    excerpt: str
    design_first: bool
    identification: float | None
    chosen_design: bool | None
    preference_scale: float
    naturalness_difference: float
    intention_difference: float
    design_vibrato_same: bool | None
    control_vibrato_same: bool | None
    design_artifact: bool
    control_artifact: bool


def _answered_trial(item: _Joined) -> _AnsweredTrial:
    """Read one validated response toward B and toward the control version."""
    row = item.row
    response = item.response
    assert response.rating_1 is not None and response.rating_2 is not None
    design_first = row.version_1 == DESIGN_VERSION
    rating_design = response.rating_1 if design_first else response.rating_2
    rating_control = response.rating_2 if design_first else response.rating_1
    design_label = 1 if design_first else 2
    if response.preference in (1, 2):
        assert response.preference_scale is not None
        chosen_design: bool | None = response.preference == design_label
        sign = 1.0 if design_label == 2 else -1.0
        scale = float(response.preference_scale) * sign
    else:
        chosen_design = None
        scale = 0.0
    if response.x_answer == "undecided":
        identification: float | None = None
    else:
        identification = 1.0 if response.x_answer == row.x_label else 0.0
    return _AnsweredTrial(
        participant=item.participant,
        excerpt=item.excerpt,
        design_first=design_first,
        identification=identification,
        chosen_design=chosen_design,
        preference_scale=scale,
        naturalness_difference=float(
            rating_design.naturalness - rating_control.naturalness
        ),
        intention_difference=float(rating_design.intention - rating_control.intention),
        design_vibrato_same=rating_design.vibrato_same if row.has_vibrato else None,
        control_vibrato_same=rating_control.vibrato_same if row.has_vibrato else None,
        design_artifact=bool(rating_design.artifacts),
        control_artifact=bool(rating_control.artifacts),
    )


def _pair_report(
    pair: Pair,
    trials: Sequence[_AnsweredTrial],
    keys: Mapping[tuple[str, str], KeyRow],
    *,
    seed: int,
    replicates: int,
) -> PairReport:
    """The proportions and the A/B quality readings of one pair."""
    identification: list[Observation] = []
    preference: list[Observation] = []
    naturalness: list[Observation] = []
    vibrato: list[Observation] = []
    ties = 0
    for trial in trials:
        if trial.identification is not None:
            identification.append(
                Observation(trial.participant, trial.excerpt, trial.identification)
            )
        if trial.chosen_design is None:
            ties += 1
        else:
            preference.append(
                Observation(
                    trial.participant,
                    trial.excerpt,
                    1.0 if trial.chosen_design else 0.0,
                )
            )
        naturalness.append(
            Observation(trial.participant, trial.excerpt, trial.naturalness_difference)
        )
        if trial.design_vibrato_same is not None:
            vibrato.append(
                Observation(
                    trial.participant,
                    trial.excerpt,
                    1.0 if trial.design_vibrato_same else 0.0,
                )
            )
    artifacts = _artifact_differences(trials)
    return PairReport(
        pair=pair,
        trials=sum(1 for row in keys.values() if row.pair == pair),
        answered=len(trials),
        decided_identification=len(identification),
        correct_identification=int(sum(o.value for o in identification)),
        identification=_mean([o.value for o in identification]),
        identification_ci=cluster_bootstrap_mean(
            identification, seed=seed, replicates=replicates
        ),
        decided_preference=len(preference),
        design_preferred=int(sum(o.value for o in preference)),
        design_share=_mean([o.value for o in preference]),
        design_ci=cluster_bootstrap_mean(preference, seed=seed, replicates=replicates),
        ties=ties,
        naturalness_difference=_mean([o.value for o in naturalness])
        if pair == "A/B" and naturalness
        else None,
        naturalness_ci=cluster_bootstrap_mean(
            naturalness, seed=seed, replicates=replicates
        )
        if pair == "A/B"
        else None,
        vibrato_same_share=_mean([o.value for o in vibrato])
        if pair == "A/B" and vibrato
        else None,
        vibrato_ci=cluster_bootstrap_mean(vibrato, seed=seed, replicates=replicates)
        if pair == "A/B"
        else None,
        artifact_difference=_mean([o.value for o in artifacts])
        if pair == "A/B" and artifacts
        else None,
        artifact_ci=cluster_bootstrap_mean(
            artifacts, seed=seed, replicates=replicates
        )
        if pair == "A/B"
        else None,
    )


def _artifact_differences(trials: Sequence[_AnsweredTrial]) -> list[Observation]:
    """Artifact presence per version, as design minus control (1, 0 or -1)."""
    return [
        Observation(
            trial.participant,
            trial.excerpt,
            float(trial.design_artifact) - float(trial.control_artifact),
        )
        for trial in trials
    ]


def _model_reading(pair: Pair, trials: Sequence[_AnsweredTrial]) -> PairModel | None:
    """The forced choice fitted by the mixed logistic model; ties are dropped."""
    choices = [
        ChoiceObservation(
            trial.participant, trial.excerpt, trial.chosen_design, trial.design_first
        )
        for trial in trials
        if trial.chosen_design is not None
    ]
    fit = fit_mixed_choice(choices)
    return PairModel(pair=pair, fit=fit) if fit is not None else None


def _scale_readings(
    pair: Pair,
    trials: Sequence[_AnsweredTrial],
    *,
    seed: int,
    replicates: int,
) -> tuple[ScaleReading, ...]:
    """Naturalness, intention and the preference scale, all toward design."""
    readings: list[ScaleReading] = []
    for measure, values in (
        ("naturalness", [trial.naturalness_difference for trial in trials]),
        ("intention", [trial.intention_difference for trial in trials]),
        ("preference scale", [trial.preference_scale for trial in trials]),
    ):
        summary = summarize_paired_scale(
            [
                Observation(trial.participant, trial.excerpt, value)
                for trial, value in zip(trials, values, strict=True)
            ],
            seed=seed,
            replicates=replicates,
        )
        if summary is not None:
            readings.append(ScaleReading(pair, measure, summary))
    return tuple(readings)


def _vibrato_reading(
    pair: Pair,
    trials: Sequence[_AnsweredTrial],
    *,
    seed: int,
    replicates: int,
) -> VibratoReading | None:
    """The "unchanged" share of both versions, on excerpts that carry a vibrato.

    On the B/C pair the control is C, so the reading answers the protocol's
    "same for B and for C". No vibrato excerpt means no row: a 0/0 share
    would read as a failure.
    """
    same_design = [
        Observation(
            trial.participant,
            trial.excerpt,
            1.0 if bool(trial.design_vibrato_same) else 0.0,
        )
        for trial in trials
        if trial.design_vibrato_same is not None
    ]
    same_control = [
        Observation(
            trial.participant,
            trial.excerpt,
            1.0 if bool(trial.control_vibrato_same) else 0.0,
        )
        for trial in trials
        if trial.control_vibrato_same is not None
    ]
    if not same_design and not same_control:
        return None
    return VibratoReading(
        pair=pair,
        design_same=int(sum(o.value for o in same_design)),
        design_total=len(same_design),
        design_share=_mean([o.value for o in same_design]),
        design_ci=cluster_bootstrap_mean(same_design, seed=seed, replicates=replicates),
        control_same=int(sum(o.value for o in same_control)),
        control_total=len(same_control),
        control_share=_mean([o.value for o in same_control]),
        control_ci=cluster_bootstrap_mean(
            same_control, seed=seed, replicates=replicates
        ),
    )


def _artifact_reading(
    pair: Pair,
    trials: Sequence[_AnsweredTrial],
    *,
    seed: int,
    replicates: int,
) -> ArtifactReading:
    """Artifact presence per version, its paired difference, and Fisher's test."""
    difference = _artifact_differences(trials)
    design_with = sum(1 for trial in trials if trial.design_artifact)
    control_with = sum(1 for trial in trials if trial.control_artifact)
    return ArtifactReading(
        pair=pair,
        design_with=design_with,
        design_total=len(trials),
        control_with=control_with,
        control_total=len(trials),
        difference=_mean([o.value for o in difference]),
        ci=cluster_bootstrap_mean(difference, seed=seed, replicates=replicates),
        fisher_p=fisher_exact_p(design_with, len(trials), control_with, len(trials)),
    )


def _excerpt_readings(
    pair: Pair,
    trials: Sequence[_AnsweredTrial],
    keys: Mapping[tuple[str, str], KeyRow],
) -> tuple[ExcerptReading, ...]:
    """The same responses cut by excerpt, with the planned and decided counts."""
    readings: list[ExcerptReading] = []
    for excerpt in sorted({row.excerpt for row in keys.values() if row.pair == pair}):
        group = [trial for trial in trials if trial.excerpt == excerpt]
        keyed = sum(
            1 for row in keys.values() if row.pair == pair and row.excerpt == excerpt
        )
        readings.append(
            ExcerptReading(
                pair=pair,
                excerpt=excerpt,
                trials=keyed,
                answered=len(group),
                decided_identification=sum(
                    1 for trial in group if trial.identification is not None
                ),
                identification=_mean(
                    [
                        float(trial.identification)
                        for trial in group
                        if trial.identification is not None
                    ]
                ),
                decided_preference=sum(
                    1 for trial in group if trial.chosen_design is not None
                ),
                design_share=_mean(
                    [
                        1.0 if trial.chosen_design else 0.0
                        for trial in group
                        if trial.chosen_design is not None
                    ]
                ),
                naturalness_difference=_mean(
                    [trial.naturalness_difference for trial in group]
                ),
                intention_difference=_mean(
                    [trial.intention_difference for trial in group]
                ),
                preference_scale_mean=_mean(
                    [trial.preference_scale for trial in group]
                ),
                design_artifacts=sum(1 for trial in group if trial.design_artifact),
                control_artifacts=sum(
                    1 for trial in group if trial.control_artifact
                ),
            )
        )
    return tuple(readings)


def _descriptive(
    present: set[Pair],
    by_pair: Mapping[Pair, Sequence[_AnsweredTrial]],
    keys: Mapping[tuple[str, str], KeyRow],
    *,
    seed: int,
    replicates: int,
) -> DescriptiveReport:
    """The protocol's descriptive readings, in the protocol's order."""
    models: list[PairModel] = []
    scales: list[ScaleReading] = []
    vibrato: list[VibratoReading] = []
    artifacts: list[ArtifactReading] = []
    per_excerpt: list[ExcerptReading] = []
    for pair in REAL_PAIRS:
        if pair not in present:
            continue
        trials = list(by_pair[pair])
        model = _model_reading(pair, trials)
        if model is not None:
            models.append(model)
        scales.extend(_scale_readings(pair, trials, seed=seed, replicates=replicates))
        reading = _vibrato_reading(pair, trials, seed=seed, replicates=replicates)
        if reading is not None:
            vibrato.append(reading)
        artifacts.append(
            _artifact_reading(pair, trials, seed=seed, replicates=replicates)
        )
        per_excerpt.extend(_excerpt_readings(pair, trials, keys))
    return DescriptiveReport(
        models=tuple(models),
        scales=tuple(scales),
        vibrato=tuple(vibrato),
        artifacts=tuple(artifacts),
        per_excerpt=tuple(per_excerpt),
    )


def _criteria(
    present: set[Pair],
    by_pair: Mapping[Pair, PairReport],
    null: Sequence[Observation],
    *,
    seed: int,
    replicates: int,
) -> tuple[CriterionResult, ...]:
    ab = by_pair.get("A/B")
    bc = by_pair.get("B/C")
    bd = by_pair.get("B/D")
    be = by_pair.get("B/E")
    preference_criteria = {
        "A/B": _preference_criterion("A/B preference", ab, "A/B" in present),
        "B/C": _preference_criterion("B/C preference", bc, "B/C" in present),
        "B/D": _preference_criterion("B/D preference", bd, "B/D" in present),
        "B/E": _preference_criterion("B/E preference", be, "B/E" in present),
    }
    identification_bc = _identification_criterion(bc, "B/C" in present)
    if (
        preference_criteria["B/C"].status != "not_measured"
        and identification_bc.status != "passed"
    ):
        preference_criteria["B/C"] = replace(
            preference_criteria["B/C"], status="not_tested"
        )
    naturalness = _naturalness_criterion(ab, "A/B" in present)
    vibrato = _vibrato_criterion(ab, "A/B" in present)
    artifacts = _artifact_criterion(ab, "A/B" in present)
    null_ci = cluster_bootstrap_mean(null, seed=seed, replicates=replicates)
    null_share = _mean([o.value for o in null])
    if not null:
        null_result = CriterionResult("null pair", "not_measured", None, None)
    elif null_share is None or null_ci is None:
        null_result = CriterionResult("null pair", "not_tested", null_share, null_ci)
    else:
        biased = null_ci.low > 0.5 or null_ci.high < 0.5
        null_result = CriterionResult(
            "null pair",
            "failed" if biased else "passed",
            null_share,
            null_ci,
        )
    return (
        preference_criteria["A/B"],
        preference_criteria["B/C"],
        preference_criteria["B/D"],
        preference_criteria["B/E"],
        naturalness,
        vibrato,
        artifacts,
        identification_bc,
        null_result,
    )


def _preference_passes(share: float, ci: ConfidenceInterval) -> bool:
    return share >= PREFERENCE_MIN and ci.low > PREFERENCE_CI_FLOOR


def _identification_is_above_chance(share: float, ci: ConfidenceInterval) -> bool:
    """The protocol's "above chance", read strictly: the interval clears 0.5."""
    return share > 0.5 and ci.low > 0.5


def _naturalness_keeps(difference: float, ci: ConfidenceInterval) -> bool:
    return difference >= -NATURALNESS_MAX_DROP and ci.low > NATURALNESS_CI_FLOOR


def _vibrato_keeps(share: float) -> bool:
    return share >= VIBRATO_SAME_MIN


def _artifacts_keep(difference: float) -> bool:
    return difference <= ARTIFACT_MAX_RISE


def _preference_criterion(
    name: str, report: PairReport | None, present: bool
) -> CriterionResult:
    if not present or report is None:
        return CriterionResult(name, "not_measured", None, None)
    if report.design_share is None or report.design_ci is None:
        return CriterionResult(name, "not_tested", report.design_share, report.design_ci)
    passed = _preference_passes(report.design_share, report.design_ci)
    return CriterionResult(
        name,
        "passed" if passed else "failed",
        report.design_share,
        report.design_ci,
    )


def _identification_criterion(
    report: PairReport | None, present: bool
) -> CriterionResult:
    name = "B/C identification"
    if not present or report is None:
        return CriterionResult(name, "not_measured", None, None)
    if report.identification is None or report.identification_ci is None:
        return CriterionResult(name, "not_tested", report.identification, report.identification_ci)
    passed = _identification_is_above_chance(
        report.identification, report.identification_ci
    )
    return CriterionResult(
        name,
        "passed" if passed else "failed",
        report.identification,
        report.identification_ci,
    )


def _naturalness_criterion(
    report: PairReport | None, present: bool
) -> CriterionResult:
    name = "B naturalness"
    if not present or report is None:
        return CriterionResult(name, "not_measured", None, None)
    if report.naturalness_difference is None or report.naturalness_ci is None:
        return CriterionResult(
            name, "not_tested", report.naturalness_difference, report.naturalness_ci
        )
    passed = _naturalness_keeps(report.naturalness_difference, report.naturalness_ci)
    return CriterionResult(
        name,
        "passed" if passed else "failed",
        report.naturalness_difference,
        report.naturalness_ci,
    )


def _vibrato_criterion(report: PairReport | None, present: bool) -> CriterionResult:
    name = "B vibrato"
    if not present or report is None:
        return CriterionResult(name, "not_measured", None, None)
    if report.vibrato_same_share is None:
        return CriterionResult(name, "not_tested", None, report.vibrato_ci)
    passed = _vibrato_keeps(report.vibrato_same_share)
    return CriterionResult(
        name,
        "passed" if passed else "failed",
        report.vibrato_same_share,
        report.vibrato_ci,
    )


def _artifact_criterion(report: PairReport | None, present: bool) -> CriterionResult:
    name = "B artifacts"
    if not present or report is None:
        return CriterionResult(name, "not_measured", None, None)
    if report.artifact_difference is None:
        return CriterionResult(name, "not_tested", None, report.artifact_ci)
    passed = _artifacts_keep(report.artifact_difference)
    return CriterionResult(
        name,
        "passed" if passed else "failed",
        report.artifact_difference,
        report.artifact_ci,
    )


def _verdict(criteria: Sequence[CriterionResult]) -> Verdict:
    required = {
        "A/B preference",
        "B/C preference",
        "B naturalness",
        "B vibrato",
        "B artifacts",
        "B/C identification",
    }
    null = next((c for c in criteria if c.name == "null pair"), None)
    if null is not None and null.status == "failed":
        return "not_tested"  # a biased null makes preferences uninterpretable
    # A B/C identification failure is a control result, not a design failure:
    # it makes the target criterion untested instead of refusing the design.
    if any(
        c.status == "failed" and c.name != "B/C identification" for c in criteria
    ):
        return "refused"
    if any(c.status == "not_tested" for c in criteria):
        return "not_tested"
    if any(c.status == "not_measured" and c.name in required for c in criteria):
        return "not_tested"
    if null is None or null.status != "passed":
        return "not_tested"
    return "validated"


def _validate_against_key(row: KeyRow, response: Response) -> None:
    if row.pair == "A/A":
        if response.preference is not None:
            raise ValueError(f"null trial {row.code} carries a preference")
        return
    if response.preference is None or response.rating_1 is None or response.rating_2 is None:
        raise ValueError(f"real trial {row.code} needs a preference and two ratings")


def _empty_report() -> ListeningReport:
    return ListeningReport(
        participant_count=0,
        trial_count=0,
        answered_count=0,
        null_share=None,
        null_ci=None,
        null_biased=False,
        pairs=(),
        descriptive=DescriptiveReport((), (), (), (), ()),
        criteria=(),
        verdict="empty",
    )


def _planning_pools(
    excerpts: Sequence[Excerpt], pairs: Sequence[Pair]
) -> tuple[dict[Pair, tuple[Excerpt, ...]], tuple[DroppedTrial, ...]]:
    """The excerpt pool of each pair, after the material rules.

    A 20-cent note or a 10-cent drift below the threshold refuses the WHOLE
    study: a plan on an excerpt that cannot show the effect measures
    nothing. The 30-cent B/C rule and the 5-cent empty A/B rule remove only
    that pair's trials, and each removal is recorded on the plan.
    """
    for excerpt in excerpts:
        material = excerpt.material
        if material.target_distance_cents < SELECT_MIN_TARGET_CENTS:
            raise ValueError(
                f"excerpt {excerpt.id}: no note at "
                f"{SELECT_MIN_TARGET_CENTS:.0f} cents or more from its target"
            )
        if material.drift_cents < SELECT_MIN_DRIFT_CENTS:
            raise ValueError(
                f"excerpt {excerpt.id}: the drift is below "
                f"{SELECT_MIN_DRIFT_CENTS:.0f} cents"
            )
    dropped: list[DroppedTrial] = []
    pools: dict[Pair, tuple[Excerpt, ...]] = {}
    for pair in pairs:
        pool: list[Excerpt] = []
        for excerpt in excerpts:
            material = excerpt.material
            if pair == "A/B" and material.planned_shift_cents < AB_EMPTY_SHIFT_CENTS:
                dropped.append(
                    DroppedTrial(excerpt.id, pair, "empty_a_b", material.planned_shift_cents)
                )
                continue
            if pair == "B/C" and material.keep_offset_cents < SELECT_MIN_B_C_OFFSET_CENTS:
                dropped.append(
                    DroppedTrial(excerpt.id, pair, "b_c_target", material.keep_offset_cents)
                )
                continue
            pool.append(excerpt)
        if not pool:
            raise ValueError(_empty_pool_message(pair))
        pools[pair] = tuple(pool)
    return pools, tuple(dropped)


def _empty_pool_message(pair: Pair) -> str:
    if pair == "A/B":
        return (
            "no excerpt qualifies for A/B: every planned shift is below "
            f"{AB_EMPTY_SHIFT_CENTS:.0f} cents"
        )
    if pair == "B/C":
        return (
            "no excerpt qualifies for B/C: a keep or freeze note at "
            f"{SELECT_MIN_B_C_OFFSET_CENTS:.0f} cents or more from its semitone "
            "is required"
        )
    return f"no excerpt qualifies for {pair}"


def _base_bank(
    pools: Mapping[Pair, Sequence[Excerpt]],
    pairs: Sequence[Pair],
    seed: int,
) -> list[tuple[Excerpt, Pair]]:
    bank: list[tuple[Excerpt, Pair]] = [
        (excerpt, pair) for pair in pairs for excerpt in pools[pair]
    ]
    order = np.random.default_rng(seed).permutation(len(bank))
    return [bank[int(index)] for index in order]


def _select(
    bank: Sequence[tuple[Excerpt, Pair]],
    pairs: Sequence[Pair],
    max_trials: int,
) -> list[tuple[Excerpt, Pair]]:
    mandatory = {
        next(index for index, (_, pair) in enumerate(bank) if pair == wanted)
        for wanted in pairs
    }
    chosen = set(mandatory)
    for index in range(len(bank)):
        if len(chosen) >= max_trials:
            break
        chosen.add(index)
    return [bank[index] for index in sorted(chosen)]


def _plan_from_bank(
    bank: Sequence[tuple[Excerpt, Pair]],
    *,
    pairs: Sequence[Pair],
    participant: str,
    seed: int,
    max_trials: int,
    rotation: int,
    include_null: bool,
    codes: Sequence[str] | None = None,
) -> SessionPlan:
    selected = _select(bank, pairs, max_trials)
    if rotation:
        step = rotation % len(selected)
        selected = selected[step:] + selected[:step]
    rng = np.random.default_rng(seed)
    total = len(selected) + (1 if include_null else 0)
    pool: Sequence[str]
    if codes is None:
        pool = [
            f"{int(code):03d}"
            for code in rng.choice(
                np.arange(CODE_MIN, CODE_MAX + 1), size=total, replace=False
            )
        ]
    elif len(codes) == total:
        pool = tuple(str(code) for code in codes)
    else:
        raise ValueError("the code pool does not cover this session")
    rows: list[KeyRow] = []
    trials: list[BlindTrial] = []
    if include_null:
        excerpt = selected[0][0]
        rows.append(
            KeyRow(
                participant=participant,
                order=1,
                code=pool[0],
                excerpt=excerpt.id,
                pair="A/A",
                version_1="A",
                version_2="A",
                version_x="A",
                target_source=excerpt.target_source,
                has_vibrato=excerpt.has_vibrato,
                render_sha256=excerpt.render_sha256,
                plan_sha256=excerpt.plan_sha256,
            )
        )
        trials.append(BlindTrial(1, pool[0], excerpt.id, True))
    offset = 1 if include_null else 0
    for position, (excerpt, pair) in enumerate(selected, start=1):
        design_first = bool(rng.random() < 0.5)
        control = CONTROL_VERSION[pair]
        version_1, version_2 = (
            (DESIGN_VERSION, control) if design_first else (control, DESIGN_VERSION)
        )
        x_label = int(rng.integers(1, 3))
        version_x = version_1 if x_label == 1 else version_2
        order = position + offset
        code = pool[position - 1 + offset]
        rows.append(
            KeyRow(
                participant=participant,
                order=order,
                code=code,
                excerpt=excerpt.id,
                pair=pair,
                version_1=version_1,
                version_2=version_2,
                version_x=version_x,
                target_source=excerpt.target_source,
                has_vibrato=excerpt.has_vibrato,
                render_sha256=excerpt.render_sha256,
                plan_sha256=excerpt.plan_sha256,
            )
        )
        trials.append(BlindTrial(order, code, excerpt.id, False))
    return SessionPlan(
        blind=BlindSession(participant=participant, seed=seed, trials=tuple(trials)),
        key=tuple(rows),
    )


def _checked_pairs(pairs: Sequence[Pair]) -> tuple[Pair, ...]:
    checked = tuple(pairs)
    if not checked:
        raise ValueError("at least one pair is required")
    if len(set(checked)) != len(checked):
        raise ValueError("pairs must be unique")
    for pair in checked:
        if pair not in REAL_PAIRS:
            raise ValueError(f"pair must be one of {REAL_PAIRS}, got {pair!r}")
    return checked


def _checked_excerpts(excerpts: Sequence[Excerpt]) -> tuple[Excerpt, ...]:
    checked = tuple(excerpts)
    if not checked:
        raise ValueError("at least one excerpt is required")
    ids = [excerpt.id for excerpt in checked]
    if len(set(ids)) != len(ids):
        raise ValueError("excerpt ids must be unique")
    return checked


def _check_limits(max_trials: int, pairs: Sequence[Pair]) -> None:
    if not isinstance(max_trials, int) or isinstance(max_trials, bool):
        raise ValueError("max_trials must be an integer")
    if not 1 <= max_trials <= REAL_TRIAL_MAX:
        raise ValueError(f"max_trials must be 1..{REAL_TRIAL_MAX}")
    if max_trials < len(pairs):
        raise ValueError("max_trials must cover every pair at least once")


def _check_code(code: object) -> None:
    if not isinstance(code, str) or len(code) != 3 or not code.isdigit():
        raise ValueError("a code must be three digits")


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


__all__ = [
    "ARTIFACTS",
    "BOOTSTRAP_REPLICATES",
    "ArtifactReading",
    "BlindTrial",
    "CODE_MAX",
    "CODE_MIN",
    "ConfidenceInterval",
    "CriterionResult",
    "DEFAULT_PAIRS",
    "DescriptiveReport",
    "DroppedTrial",
    "Excerpt",
    "ExcerptMaterial",
    "ExcerptReading",
    "KeyRow",
    "ListeningReport",
    "Observation",
    "PairModel",
    "PairReport",
    "REAL_PAIRS",
    "Rating",
    "Response",
    "ScaleReading",
    "SessionPlan",
    "VibratoReading",
    "analyze_sessions",
    "cluster_bootstrap_mean",
    "excerpt_material",
    "plan_session",
    "plan_sessions",
]

"""Mic calibration: five held notes, one device offset.

A run records an offset only when the intonation report's gates hold it
— scattered runs record nothing. The offset is a DISPLAY fact: the
recognition path never reads it (ADR 0032).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from .intonation import MIN_CENTS, MIN_NOTES

CAL_FILE = Path.home() / ".v2m_mic_cal"
# Five rounds is the smallest set the report's gates back (MIN_NOTES 4),
# with one wasted round to spare.
ROUNDS = 5
# A round counts only on its target (±0.5 st): an octave off measures the
# singer, not the mic. Tight enough that an alternating voice is refused
# at the MEAN (MIN_CENTS), not graded as five consistent misses.
TARGET_ST = 0.5
# A round counts a pitch only this fresh: the pitch route reports about every
# 50 ms while a note sounds, so an older value means the singer stopped.
CALIBRATION_FRESH_S = 0.25
# ...and only after it has held this long. The analysis window is wide enough
# to straddle two tones, and one frame of that blend is not a note.
CALIBRATION_HOLD_S = 0.10
# The frame-to-frame step under which a pitch is the SAME held note: vibrato
# moves a few cents per frame, a note change moves about a hundred.
CALIBRATION_STABLE_CENTS = 25.0


def target_of(round_index: int) -> float:
    """The round's target: middle C rising by semitones (C4..E4).

    The target is NAMED to the singer: five rounds of one held note would all
    pass the ±TARGET_ST gate without ever proving the microphone tracks a
    change.
    """
    return 440.0 * (2.0 ** ((round_index - 9) / 12.0))


@dataclass(frozen=True)
class CalibrationVerdict:
    """One run's end state: a recordable offset, or the honest refusal."""

    offset_cents: float | None  # signed: heard minus target
    n_used: int
    n_skipped: int
    tendency: dict | None  # the intonation gate's own shape (or None)

    @property
    def recordable(self) -> bool:
        """Gates passed; the run may write the file."""
        return self.offset_cents is not None


@dataclass
class CalibrationHold:
    """One calibration round's hold rule, with the caller's clock.

    The analysis window can straddle two tones, so one frame is not a note:
    a pitch becomes evidence only after it has stayed within
    `CALIBRATION_STABLE_CENTS` of itself for `CALIBRATION_HOLD_S`, and only
    while it is fresher than `CALIBRATION_FRESH_S`. A jump starts a new run,
    so the seam frame of a note change cannot inherit the previous note's
    hold. `heard` is the display fact (fresh, held or not); `held` is the
    evidence fact. `rearm` forgets the run between rounds.
    """

    _hz: float | None = field(default=None, init=False)
    _at: float = field(default=0.0, init=False)
    _stable_since: float = field(default=0.0, init=False)

    def observe(self, hz: float, at: float) -> None:
        """Record one heard pitch and the instant it arrived."""
        previous = self._hz
        valid = math.isfinite(hz) and hz > 0
        self._at = at
        if not valid:
            self._hz = None
            return
        self._hz = hz
        jumped = previous is None or (
            abs(1200.0 * math.log2(hz / previous)) > CALIBRATION_STABLE_CENTS
        )
        if jumped:
            self._stable_since = at

    def heard(self, now: float) -> float | None:
        """The pitch the capture reads now, or None once it is stale."""
        if self._hz is None or now - self._at > CALIBRATION_FRESH_S:
            return None
        return self._hz

    def held(self, now: float) -> float | None:
        """The pitch if it is fresh AND has held long enough to count."""
        hz = self.heard(now)
        if hz is None or now - self._stable_since < CALIBRATION_HOLD_S:
            return None
        return hz

    def rearm(self) -> None:
        """Forget the run: the next round starts from its own first frame."""
        self._hz = None
        self._at = 0.0
        self._stable_since = 0.0


def collect(
    heard: list[float],
    targets: list[float],
) -> CalibrationVerdict:
    """The device offset from the run's rounds, via the report's gates.

    A round counts only on its target; the lean is named only when the
    gates back it (enough rounds AND a big enough mean), else None.

    The jump is read in CENTS (1200·log2), not Hz: a fixed Hz window
    would calibrate an octave at the top and refuse it at the bottom.
    """
    used = [
        (1200.0 * math.log2(heard_i / target))
        for target, heard_i in zip(targets, heard, strict=True)
        if target > 0
        and heard_i > 0
        and abs(1200.0 * math.log2(heard_i / target)) <= TARGET_ST * 100.0
    ]
    skipped = len(heard) - len(used)
    if len(used) < MIN_NOTES or abs(sum(used) / len(used)) < MIN_CENTS:
        return CalibrationVerdict(
            offset_cents=None, n_used=len(used), n_skipped=skipped, tendency=None
        )
    mean = sum(used) / len(used)
    return CalibrationVerdict(
        offset_cents=round(mean, 1),
        n_used=len(used),
        n_skipped=skipped,
        tendency={"n": len(used), "mean_cents": round(mean, 1)},
    )


@dataclass
class CalibrationRun:
    """The five-round sequence: targets, heard pitches, advance, verdict.

    It is the one place that knows the round's target, the ±TARGET_ST gate,
    when a round advances, and when the run has a verdict; the card only
    renders it. No Qt, no locale, so the sequence is testable without a
    QApplication.

    `feed` refuses an off-target pitch and answers False so the caller keeps
    the round armed: a previous note still sounding must never be graded
    against the next target.
    """

    targets: list[float] = field(default_factory=list)
    heard: list[float] = field(default_factory=list)
    round: int = 0
    verdict: CalibrationVerdict | None = None

    def start(self) -> None:
        """A fresh run: every target known up front, nothing heard yet."""
        self.targets = [target_of(index) for index in range(ROUNDS)]
        self.heard = []
        self.round = 0
        self.verdict = None

    @property
    def target(self) -> float | None:
        """The current round's target (None once the run is over)."""
        if 0 <= self.round < len(self.targets):
            return self.targets[self.round]
        return None

    @property
    def finished(self) -> bool:
        """True once every round advanced and the verdict was computed."""
        return self.round >= ROUNDS

    def feed(self, hz: float | None) -> bool:
        """One heard pitch; False while it is not the round's target.

        A round waits until the singer reaches the asked note. The final
        pitch advances the last round and computes the verdict through the
        same `collect` the tests pin, so the gate and the report's gates
        cannot diverge.
        """
        if self.finished:
            return True
        if hz is None or not math.isfinite(hz) or hz <= 0:
            return False
        target = self.target
        if target is None:
            return False
        if abs(1200.0 * math.log2(hz / target)) > TARGET_ST * 100.0:
            return False
        self.heard.append(hz)
        self.round += 1
        if self.finished:
            self.verdict = collect(self.heard, self.targets)
        return True


def read() -> dict | None:
    """The persisted calibration, or None."""
    try:
        import json

        data = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("offset_cents"), (int, float)):
        return None
    return data


def write(verdict: CalibrationVerdict, targets: list[float]) -> bool:
    """Persist a recordable verdict (best-effort, never blocks)."""
    if not verdict.recordable:
        return False
    import json

    try:
        CAL_FILE.write_text(
            json.dumps(
                {
                    "offset_cents": verdict.offset_cents,
                    "n_used": verdict.n_used,
                    "targets_hz": [round(t, 1) for t in targets],
                    "date_s": time.time(),
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        return False
    return True


def clear() -> bool:
    """Drop the calibration (the opt-out); True when gone."""
    try:
        CAL_FILE.unlink()
    except OSError:
        return not CAL_FILE.exists()
    return True

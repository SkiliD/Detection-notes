"""Key detection: Krumhansl-Schmuckler on the pitch-class histogram."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .music import NOTE_NAMES  # the one pitch-class name table (the music seam)
from .notes import AMBIGUOUS_DEV_ST  # the ambiguity threshold lives with its producer

KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# The closed set of key modes, each with its Krumhansl profile. One writer,
# one vocabulary: detect_key iterates this mapping, and the i18n guard tests
# pin tr_key_label's display table against the same keys.
KEY_PROFILES: dict[str, np.ndarray] = {
    "major": KS_MAJ,
    "minor": KS_MIN,
}


@dataclass
class KeyCandidate:
    tonic: str  # "C", "F#", ...
    mode: str  # "major" | "minor"
    score: float  # Pearson correlation with the profile

    @property
    def label(self) -> str:
        return f"{self.tonic} {self.mode}"


@dataclass
class KeyResult:
    best: KeyCandidate
    alternatives: list[KeyCandidate]  # up to 2 other candidates
    # Distinct pitch classes the histogram filled: the evidence behind the
    # call. None when a caller built the result without measuring it, which
    # the display must not read as thin.
    n_pitch_classes: int | None = None


# A key call whose runner-up sits within this Pearson gap is CLOSE: the display
# names the runner-up and the gap instead of asserting the winner alone.
# Measured on the 114 exported reports (2026-12-03): 10 sit at or under 0.05
# (the closest 0.010), 4 at or under 0.02 — and the contested F major/F minor
# take sits at 0.020, so a 0.02 line would miss the case that named the
# problem. Re-read with a 300 ms note floor, 10 of 120 takes change key; the
# exposure makes those ties visible rather than pretending to break them.
CLOSE_KEY_MARGIN = 0.05


# A key call resting on fewer than this many distinct pitch classes is THIN:
# the Krumhansl profiles are 12-value curves, so a histogram that fills only 4
# bins says which profile fits those 4 numbers, not which key the take is in.
# Measured 2026-12-03 on the 120 cached takes: 96 have 4 classes — 95 are the
# A-C-D-E cell read A minor (margins 0.063-0.209), the 96th is C-E-G#-B read E
# major — and no key label flips at a 300 ms note floor; a wide margin over
# four bins is still not evidence of a key. No ground-truth keys exist, so the
# display qualifies such a call as limited evidence instead of suppressing a
# stable, plausible reading. Five is one above the measured cell: a display
# trigger, not an accuracy claim.
KEY_MIN_PITCH_CLASSES = 5


def runner_up(key):
    """The strongest alternative, or None when the reading had no rival.

    `detect_key` sorts `alternatives`, but the display must not depend on
    that: the runner-up is the best score, wherever it sits in the list.
    """
    alts = getattr(key, "alternatives", None) or []
    if not alts:
        return None
    return max(alts, key=lambda candidate: candidate.score)


def key_margin(key) -> float:
    """Gap between the chosen key and its runner-up (0.0 without one)."""
    rival = runner_up(key)
    return 0.0 if rival is None else float(key.best.score) - float(rival.score)


def key_is_close(key) -> bool:
    """True when the runner-up is within `CLOSE_KEY_MARGIN` of the winner."""
    return runner_up(key) is not None and key_margin(key) < CLOSE_KEY_MARGIN


def key_is_thin(key) -> bool:
    """True when the call rests on fewer than `KEY_MIN_PITCH_CLASSES` classes."""
    n_classes = getattr(key, "n_pitch_classes", None)
    return n_classes is not None and n_classes < KEY_MIN_PITCH_CLASSES


def pitch_class_histogram(notes, weights: str = "duration") -> np.ndarray:
    """Histogram of the 12 pitch classes weighted by duration (or confidence)."""
    hist = np.zeros(12)
    for n in notes:
        w = (n.end - n.start) if weights == "duration" else n.confidence
        hist[n.midi % 12] += float(w)
    return hist


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def detect_key(notes, top_k: int = 3) -> KeyResult:
    """Krumhansl-Schmuckler: histogram correlation against 24 maj/min profiles.

    Returns the best candidate plus the runner-ups (up to top_k).
    """
    hist = pitch_class_histogram(notes)
    if hist.sum() <= 0:
        return KeyResult(
            best=KeyCandidate(tonic="C", mode="major", score=0.0),
            alternatives=[],
            n_pitch_classes=0,
        )

    cands: list[KeyCandidate] = []
    for shift in range(12):
        # tonic = NOTE_NAMES[shift]: profile degree j maps to pitch class
        # (shift + j) % 12 -> roll by -shift
        rolled = np.roll(hist, -shift)
        for mode, profile in KEY_PROFILES.items():
            cands.append(
                KeyCandidate(
                    tonic=NOTE_NAMES[shift],
                    mode=mode,
                    score=_pearson(rolled, profile),
                )
            )
    cands.sort(key=lambda c: c.score, reverse=True)
    best = cands[0]
    alts = cands[1:top_k]
    return KeyResult(
        best=best,
        alternatives=alts,
        n_pitch_classes=int(np.count_nonzero(hist)),
    )


def scale_pitch_classes(key: KeyCandidate) -> set[int]:
    """The key's 7 diatonic pitch classes (major or natural minor)."""
    steps = (0, 2, 4, 5, 7, 9, 11) if key.mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    tonic = NOTE_NAMES.index(key.tonic)
    return {(tonic + s) % 12 for s in steps}


def snap_to_key(
    notes,
    key: KeyCandidate,
    dev_attr: str = "deviation",
    moved_attr: str = "snap_st",
    fine_attr: str = "fine_deviation",
) -> int:
    """Pull the ambiguous notes toward the detected key's scale degrees.

    Musical context, not a blind chromatic round. Two facts live on a note
    and this pass separates them: the LABEL the key decides, and the
    measured MISTUNE (`deviation`, the singer's own error once the take's
    global offset was applied when unambiguous; a withheld near-cut offset
    leaves the full mistune visible). Deciding the label never erases the
    measurement — the residual is re-expressed against the label it now
    carries; the label is a reading, the mistune is evidence, and
    `intonation.summarize` names a singer's habit from the second one. The
    reporting fine measurement, when the note carries one, is shifted by the
    SAME `-lean` so it stays residual against the label it now carries too.

    - a note OUTSIDE the scale sung ambiguously (|deviation| >= threshold)
      resolves to the NEIGHBOUR THE PITCH LEANS TOWARD, which for a 7-note
      scale is always diatonic (every chromatic pitch class sits between
      two scale degrees — a property, not a luck). A flat F# in C major
      becomes F; a sharp one stays itself: the lean, not the label, names
      the intent. The label moves ONE semitone, the residual is re-measured
      against the new label (still clipped to the ±0.5 st bound) and the
      move is recorded on `moved_attr` — a reader can then tell a relabelled
      note from a singer who simply missed the degree.
    - a note whose pitch class IS in the scale is already the degree the key
      names: nothing to decide, and its mistune is reported as measured.
      Below the threshold nothing moves either (a chromatic shade is
      expression, not a mistake).

    Why the mistune is not absorbed (measured on a real take): 6 of 21 notes
    of `prises_live/live_20261013_132711` sat 35-45 cents off their label,
    the report printed `deviation_cents: 0.0` for each of them and the
    intonation summary announced "median 0.0 cents, even" — every error past
    ±`AMBIGUOUS_DEV_ST` was structurally invisible, because this pass erased
    exactly the notes the intonation report exists to name.

    One pass, ascending time. `dev_attr` names the deviation attribute
    (`deviation` on `Note`, `dev` on `LiveNote`) and `moved_attr` the
    relabel record (`snap_st` on both); notes without it are skipped.
    Returns the number of notes whose LABEL moved (tests assert the pull,
    not just the absence of crash).
    """
    if key is None or not notes:
        return 0
    scale = scale_pitch_classes(key)
    moved = 0
    for n in notes:
        dev = getattr(n, dev_attr, None)
        if dev is None or dev != dev:
            continue  # no deviation info, or NaN: leave it
        if -AMBIGUOUS_DEV_ST < dev < AMBIGUOUS_DEV_ST:
            continue  # not ambiguous: a chromatic shade keeps its semitone
        if n.midi % 12 in scale:
            continue  # already the degree the key names: the mistune stays
        lean = 1 if dev > 0 else -1
        target = n.midi + lean
        if target % 12 in scale:
            n.midi = target
            # the delta applied to the label (-1 = it moved down a semitone),
            # and BOTH residuals re-measured against the label it now
            # carries: the coarse input to this pass and the fine report
            # reading must never disagree about which label they are on.
            setattr(n, moved_attr, float(lean))
            setattr(n, dev_attr, max(-0.5, min(0.5, dev - lean)))
            fine = getattr(n, fine_attr, None)
            if fine is not None and fine == fine:
                setattr(n, fine_attr, max(-0.5, min(0.5, float(fine) - lean)))
            moved += 1
    return moved

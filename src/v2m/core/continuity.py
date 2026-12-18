"""Per-note coherence: is the pitch INSIDE each written note the note itself?

A long note whose curve holds a DIFFERENT plateau for 120 ms or more is a
swallowed phrase (re-sung notes glued into one continuity), not a held
note. The detectors already split most of them; this
module is the SAFETY NET that makes what slipped through VISIBLE instead of
silent: `report.export_result` publishes one coherence block per take, each
suspect note carrying the plateau it hides (where it sits, how long, at which
pitch). A report that shows the doubt lets the singer judge — the machine
does not silently rewrite what it is unsure of.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .music import hz_to_midi

# The contract, in one place: a note shorter than twice the plateau minimum
# cannot hide one; a plateau shorter than this is a transition, not a note
# (the live segmenter's own SPLIT_FRAMES ceiling lives at the same scale);
# a plateau within this band of the label is the note's own vibrato/drift.
MIN_NOTE_S = 0.30
PLATEAU_MIN_S = 0.12
PLATEAU_ST = 1.0

# Per-take CSV columns in the exact order `Suspect.csv_row` writes them. The
# JSON form also carries `secondary_plateau_frames`; the CSV keeps the row
# readable in a spreadsheet and stays backward-compatible with older files
# that lack the note index or optional plateau cells.
CSV_HEADER = (
    "start_s",
    "duration_s",
    "midi",
    "inner_range_st",
    "secondary_plateau_s",
    "secondary_plateau_start_s",
    "secondary_plateau_midi",
    "secondary_plateau_offset_st",
    "note_index",
)


def _required_float(value: object) -> float:
    if value is None or value == "":
        raise ValueError("missing suspect value")
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ValueError(f"suspect value is not a number: {value!r}")


def _required_int(value: object) -> int:
    if value is None or value == "":
        raise ValueError("missing suspect value")
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ValueError(f"suspect value is not an integer: {value!r}")


def _float_or(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ValueError(f"suspect value is not a number: {value!r}")


def _int_or(value: object, default: int = 0) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ValueError(f"suspect value is not an integer: {value!r}")


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ValueError(f"suspect value is not a number: {value!r}")


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ValueError(f"suspect value is not an integer: {value!r}")


@dataclass(frozen=True)
class Suspect:
    """One published coherence doubt, with its JSON and CSV row forms.

    A fresh detection fills every field. A row loaded from an older CSV or
    report may lack optional plateau facts or the note index; absent facts
    stay None, never guessed. `report_form()` keeps the published JSON keys
    and order; `csv_row()` keeps `CSV_HEADER` order and writes absent cells
    as blanks.
    """

    note_index: int | None
    start_s: float
    duration_s: float
    midi: int
    inner_range_st: float
    secondary_plateau_frames: int | None
    secondary_plateau_s: float
    secondary_plateau_start_s: float | None
    secondary_plateau_midi: int | None
    secondary_plateau_offset_st: float | None

    def report_form(self) -> dict[str, object]:
        """The published JSON row, in the schema's key order."""
        return {
            "note_index": self.note_index,
            "start_s": self.start_s,
            "duration_s": self.duration_s,
            "midi": self.midi,
            "inner_range_st": self.inner_range_st,
            "secondary_plateau_frames": self.secondary_plateau_frames,
            "secondary_plateau_s": self.secondary_plateau_s,
            "secondary_plateau_start_s": self.secondary_plateau_start_s,
            "secondary_plateau_midi": self.secondary_plateau_midi,
            "secondary_plateau_offset_st": self.secondary_plateau_offset_st,
        }

    @classmethod
    def from_report(cls, row: Mapping[str, object]) -> Suspect:
        """Read one JSON row; an older row without optional facts stays valid."""
        return cls(
            note_index=_optional_int(row.get("note_index")),
            start_s=_float_or(row.get("start_s")),
            duration_s=_float_or(row.get("duration_s")),
            midi=_int_or(row.get("midi")),
            inner_range_st=_float_or(row.get("inner_range_st")),
            secondary_plateau_frames=_optional_int(row.get("secondary_plateau_frames")),
            secondary_plateau_s=_float_or(row.get("secondary_plateau_s")),
            secondary_plateau_start_s=_optional_float(row.get("secondary_plateau_start_s")),
            secondary_plateau_midi=_optional_int(row.get("secondary_plateau_midi")),
            secondary_plateau_offset_st=_optional_float(row.get("secondary_plateau_offset_st")),
        )

    def csv_row(self) -> list[object]:
        """The CSV cells in `CSV_HEADER` order; absent facts are blank cells."""
        return [
            self.start_s,
            self.duration_s,
            self.midi,
            self.inner_range_st,
            self.secondary_plateau_s,
            "" if self.secondary_plateau_start_s is None else self.secondary_plateau_start_s,
            "" if self.secondary_plateau_midi is None else self.secondary_plateau_midi,
            "" if self.secondary_plateau_offset_st is None else self.secondary_plateau_offset_st,
            "" if self.note_index is None else self.note_index,
        ]

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str | None]) -> Suspect:
        """Read one CSV row; absent/blank optional cells become None."""
        return cls(
            note_index=_optional_int(row.get("note_index")),
            start_s=_required_float(row["start_s"]),
            duration_s=_required_float(row["duration_s"]),
            midi=_required_int(row["midi"]),
            inner_range_st=_required_float(row["inner_range_st"]),
            secondary_plateau_frames=None,
            secondary_plateau_s=_required_float(row["secondary_plateau_s"]),
            secondary_plateau_start_s=_optional_float(row.get("secondary_plateau_start_s")),
            secondary_plateau_midi=_optional_int(row.get("secondary_plateau_midi")),
            secondary_plateau_offset_st=_optional_float(row.get("secondary_plateau_offset_st")),
        )


@dataclass(frozen=True)
class CoherenceAudit:
    """One take's audited count and typed suspects, before either wire form."""

    checked: int
    suspects: tuple[Suspect, ...]

    def report_form(self) -> dict[str, object]:
        return {
            "checked": self.checked,
            "suspects": [suspect.report_form() for suspect in self.suspects],
        }


def suspect_spans(observation, notes: list) -> list[Suspect]:
    """The notes that hide a SECONDARY plateau (>= PLATEAU_MIN_S away).

    One Suspect per doubt: the note's INDEX in the list this row was computed
    from (so a consumer never re-derives it by rounding), the pitch range
    really sung inside it, and the hidden plateau (length in frames + its own
    pitch).
    Everything is read on the observation's cleaned curve — the same evidence
    the notes were interpreted from, so a suspect is always a decision the
    interpreter made (or a residual glide), never a reading artifact.
    """
    track = getattr(observation, "pitch", None)
    if track is None or not notes:
        return []
    midi_curve = hz_to_midi(track.hz)
    times = track.times
    frame_dt = getattr(observation, "frame_dt", 0.0) or 0.01
    min_frames = max(3, int(round(PLATEAU_MIN_S / frame_dt)))
    suspects: list[Suspect] = []
    for i, n in enumerate(notes):
        if n.duration < max(MIN_NOTE_S, 2 * PLATEAU_MIN_S):
            continue
        inside = (times >= n.start) & (times <= n.end)
        seg = midi_curve[inside]
        seg_times = times[inside]
        voiced = seg[~np.isnan(seg)]
        if len(voiced) < 2 * min_frames:
            continue
        label = float(n.midi)
        best_len = 0
        best_start = 0
        run = 0
        run_start = 0
        # Keep the original frame positions: a missing pitch breaks a run,
        # but never shifts the clock of a later plateau.
        for k, v in enumerate(seg):
            if abs(v - label) > PLATEAU_ST:
                if run == 0:
                    run_start = k
                run += 1
                if run > best_len:
                    best_len, best_start = run, run_start
            else:
                run = 0
        if best_len < min_frames:
            continue
        plateau = seg[best_start : best_start + best_len]
        # the plateau is PUBLISHED, not just counted: when it sits, at which
        # pitch, and the SIGNED interval to the label — a +2 st plateau is a
        # note sung too high and glued in, a -2 st one a low approach; the
        # sign is what the singer can act on
        plateau_midi = float(np.median(plateau))
        suspects.append(
            Suspect(
                note_index=i,
                start_s=round(float(n.start), 3),
                duration_s=round(float(n.duration), 3),
                midi=int(n.midi),
                inner_range_st=round(float(voiced.max() - voiced.min()), 2),
                secondary_plateau_frames=int(best_len),
                secondary_plateau_s=round(best_len * frame_dt, 2),
                secondary_plateau_start_s=round(float(seg_times[best_start]), 3),
                secondary_plateau_midi=int(round(plateau_midi)),
                secondary_plateau_offset_st=round(plateau_midi - label, 2),
            )
        )
    return suspects


def audit_take(observation, notes: list) -> CoherenceAudit:
    """Audit one take once, keeping its typed suspects for every writer."""
    checked = sum(1 for n in notes if n.duration >= max(MIN_NOTE_S, 2 * PLATEAU_MIN_S))
    return CoherenceAudit(checked=checked, suspects=tuple(suspect_spans(observation, notes)))


def coherence_report(observation, notes: list) -> dict:
    """The JSON block: how many notes were audited + the suspects, if any."""
    return audit_take(observation, notes).report_form()

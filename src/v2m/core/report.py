"""Report and export: one interface to all artifacts.

`export_result(res, stem, ...)` writes the artifact set (`ARTIFACT_EXTENSIONS`:
.mid / .musicxml / .json / .csv / .coherence.csv) from an `AnalysisResult` and
returns the report dict (one schema shared by the three contexts: CLI, GUI,
live). The optional .pdf is a separate step (`engrave_pdf`), and the live .wav
depends on the take's own checkbox — hence they are appended by their callers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

from .compare import breakdown as live_final_breakdown
from .continuity import CSV_HEADER, CoherenceAudit, Suspect, audit_take
from .figures import figures_summary
from .grid import BeatGrid, Meter
from .i18n import tr
from .intonation import deviation_cents as note_deviation_cents
from .intonation import reported_tuning_offset_st
from .intonation import summarize as summarize_intonation
from .midi_export import build_midi
from .music import midi_to_name, midi_to_name_fr
from .musicxml import save_musicxml
from .pdf_export import export_pdf
from .takes import ARTIFACTS, report_path, stem_path

# What ONE export writes, in announcement order: the three data files, the
# notes CSV and the swallowed-phrase audit. The live .wav (a user choice) and
# the .pdf (an external tool) are absent on purpose — the callers append them
# once they know. `core.takes` owns the artifact set; this name is the one
# existing readers already import, so a new artifact reaches the writer, the
# CLI announcements, the GUI status line and the coherence tools at once.
ARTIFACT_EXTENSIONS = ARTIFACTS


class IncompleteAnalysis(ValueError):
    """The analysis has no tempo or no key.

    The frozen JSON schema has a place for neither null, so there is nothing to
    write and nothing to answer: the caller decides how loud that is (the CLI
    prints it, the companion answers 422). A subclass of `ValueError` keeps the
    existing `except ValueError` callers working.
    """


def _grid_and_positions(res, meter):
    """The metric decisions the JSON payload and the artifacts both read.

    An explicit `meter` is an intentional export override; otherwise the
    pipeline's immutable grid remains the single metric decision. Positions
    are only reused when the meter was not overridden — a moved bar number
    describes a grid the take does not have.
    """
    grid = getattr(res, "grid", None)
    if grid is None or meter is not None:
        # An explicit meter is an intentional export override; otherwise the
        # pipeline's immutable grid remains the single metric decision.
        selected_meter = meter or getattr(res, "meter", None)
        if selected_meter is None:
            raise ValueError(tr("err export needs meter"))
        grid = BeatGrid(res.tempo.bpm, cast(Meter, selected_meter))
    meter = grid.meter
    positions = res.note_positions if meter == getattr(res, "meter", None) else None
    if positions is None:
        positions = grid.positions(res.notes)
    pos_by_idx = {i: p for i, p in enumerate(positions)} if positions else {}
    return grid, meter, pos_by_idx


def _report_payload(
    res,
    grid,
    meter,
    pos_by_idx,
    *,
    quantize_s,
    transpose,
    with_pitch_curve,
    live_notes,
) -> tuple[dict, tuple[Suspect, ...]]:
    """The JSON report's payload plus its typed suspects for the CSV writer."""
    observation = getattr(res, "observation", None)
    audit = audit_take(observation, res.notes) if observation is not None else CoherenceAudit(0, ())
    rep = {
        "source": res.source,
        "duration_s": round(res.duration_s, 3),
        "tempo": {"bpm": res.tempo.bpm},
        "meter": meter.label if meter else None,
        "num_measures": grid.measures(res.notes),
        "key": {
            "best": res.key.best.label,
            "score": round(res.key.best.score, 4),
            "alternatives": [
                {"label": a.label, "score": round(a.score, 4)} for a in res.key.alternatives
            ],
        },
        "n_notes": len(res.notes),
        "tuning_offset_cents": round(100.0 * reported_tuning_offset_st(res), 1),
        # only a take whose offset was withheld needs the flag: an absent key
        # keeps every unambiguous export byte-identical
        **(
            {"tuning_offset_ambiguous": True}
            if getattr(res, "tuning_offset_ambiguous", False)
            else {}
        ),
        # the singer's intonation: per-note deviation (signed cents, on each
        # note below) and the systematic tendencies read from them. A habit is
        # only announced when the evidence supports it (see intonation.py).
        "intonation": summarize_intonation(res.notes),
        # the swallowed-phrase safety net (see continuity.py): for every
        # long note, what the curve actually held INSIDE it — a secondary
        # plateau away from the label is a re-sung phrase glued into one
        # continuity, made visible here instead of silently written
        "coherence": audit.report_form(),
        **(
            {"manual_pitch_corrections": True}
            if getattr(res, "manual_pitch_corrections", False)
            else {}
        ),
        "rests": [
            {
                "start_s": round(r.start, 4),
                "end_s": round(r.end, 4),
                "duration_s": round(r.duration, 4),
                "figure": r.figure,
                "breath": bool(getattr(r, "breath", False)),
            }
            for r in (getattr(res, "rests", None) or [])
        ],
        # a reading that lost a derived fact instead of failing (a failed
        # rest detection): published only when degraded, so a clean export
        # keeps every byte it had
        **(
            {"degraded": list(getattr(res, "degraded", ()) or ())}
            if getattr(res, "degraded", ())
            else {}
        ),
        "figures_summary": figures_summary(res.notes),
        # the live/final gap, DECOMPOSED (core.compare): what the singer
        # watched in real time vs what the final pass wrote — the ±1
        # semitone rounding family, the real moves and the absorbed glides.
        # The take's OWN attached breakdown (LiveTake.finalize computes it
        # from the segmenter) wins — the result is the ONE source the JSON,
        # the panel explainer and the archive read; `live_notes` (the
        # export-time hand-over) recomputes it when the result carries none.
        # A file analysis has no live reading and carries none.
        **(
            {
                "live_vs_final": (
                    res.live_vs_final
                    if getattr(res, "live_vs_final", None)
                    else live_final_breakdown(live_notes, res.notes, grid)
                )
            }
            if getattr(res, "live_vs_final", None) or live_notes
            else {}
        ),
        "chord": (
            {
                "label": res.chord.best.label,
                "score": res.chord.best.score,
                # `alternatives` stays the label list existing readers parse;
                # this parallel list is aligned with it and makes the chord
                # margin (`score - max(alternative_scores)`) reconstructible
                # from an export alone. Left unrounded like `score`: both
                # sides keep the detector's precision, so the subtraction is
                # exact rather than off by a rounding step.
                "alternatives": [c.label for c in res.chord.alternatives],
                "alternative_scores": [c.score for c in res.chord.alternatives],
            }
            if res.chord
            else None
        ),
        "chord_segments": [
            {
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "label": c.label,
                "score": c.score,
            }
            for t0, t1, c in (res.chord_segments or [])
        ],
        # A progression span may MERGE several measures (C | C | F becomes
        # one C span), whose candidates can score differently. Publish labels
        # only rather than a score that describes one measure as if it covered
        # the whole span; the `chord_segments` entries above carry their own
        # real candidate score.
        "chord_progression": [
            {"measures": [m0, m1], "label": c.label}
            for m0, m1, c in (getattr(res, "chord_progression", None) or [])
        ],
        "notes": [
            {
                "start_s": round(n.start, 4),
                "end_s": round(n.end, 4),
                "duration_s": round(n.duration, 4),
                "midi": n.midi,
                "name": midi_to_name(n.midi),
                "name_fr": midi_to_name_fr(n.midi),
                "confidence": round(n.confidence, 3),
                # thin voicing under this plateau: a PUBLISHED doubt, never
                # a filter (ADR 0005) — the note is still the note
                "voice_doubt": bool(getattr(n, "voice_doubt", False)),
                "strength": round(getattr(n, "strength", 0.0), 2),
                # signed residual mistune in cents, after the global tuning
                # offset was applied when unambiguous (a near-cut offset is
                # withheld, so this keeps the full mistune): how far THIS
                # note sat from its semitone. The fine YIN measurement wins
                # when it covered the plateau; the pYIN-grid deviation is
                # the fallback, never a second note.
                "deviation_cents": round(float(note_deviation_cents(n) or 0.0), 1),
                # semitones the key-aware snap moved this label (0 = none):
                # the audit trail that separates a relabelled note from a miss
                "snap_st": round(float(getattr(n, "snap_st", 0.0)), 2),
                "figure": n.figure,
                "position": list(pos_by_idx[i]) if i in pos_by_idx else None,
            }
            for i, n in enumerate(res.notes)
        ],
        "quantized": bool(quantize_s),
        "transpose_semitones": transpose,
    }
    if with_pitch_curve and res.pitch is not None:
        rep["pitch_curve_hz"] = [
            round(float(v), 2) if v == v else None  # NaN -> null
            for v in res.pitch.hz[::2]
        ]
        rep["pitch_times_s"] = [round(float(t), 4) for t in res.pitch.times[::2]]
    return rep, audit.suspects


def report_dict(
    res,
    *,
    meter=None,
    quantize_s=None,
    transpose=0,
    with_pitch_curve=False,
    live_notes=None,
) -> dict:
    """The JSON report WITHOUT writing an artifact (the companion route's answer).

    Same schema as the `.json` artifact, from the same builder, so a caller that
    only wants the reading never has to write files and read them back. Raises
    `ValueError` for an incomplete analysis exactly as the export does: a report
    with no tempo or key would carry nulls the frozen schema does not have.
    """
    if res.tempo is None or res.key is None:
        raise IncompleteAnalysis(tr("err export incomplete"))
    grid, meter, pos_by_idx = _grid_and_positions(res, meter)
    return _report_payload(
        res,
        grid,
        meter,
        pos_by_idx,
        quantize_s=quantize_s,
        transpose=transpose,
        with_pitch_curve=with_pitch_curve,
        live_notes=live_notes,
    )[0]


def export_result(
    res,
    stem: str | Path,
    quantize_s: float | None = None,
    transpose: int = 0,
    with_pitch_curve: bool = False,
    meter=None,
    live_notes=None,
) -> dict:
    """Write the artifacts under the `stem` prefix and return the JSON dict.

    `meter`: detected Meter for the score (default: res.meter).
    `with_pitch_curve`: adds the pitch curve to the JSON (CLI usage).
    `live_notes`: the take's confirmed live notes (a live export) — the
    report then also carries `live_vs_final`, the breakdown of the gap
    between what the singer watched and what the final pass wrote
    (`core.compare`). A file analysis has no live reading and carries none.

    The PDF is a separate step (`engrave_pdf`): it needs an external tool
    and must never cost the data artifacts, nor the report returned here.
    """
    if res.tempo is None or res.key is None:
        # a French user reads this through `err analyze failed`/`err ui export
        # failed`: the message itself must follow the UI language too
        raise IncompleteAnalysis(tr("err export incomplete"))
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)  # a nested stem (live take) needs its folder
    grid, meter, pos_by_idx = _grid_and_positions(res, meter)

    mid = build_midi(
        res.notes,
        grid=grid,
        key=res.key,
        quantize_s=quantize_s,
        transpose=transpose,
    )
    mid.save(str(stem_path(stem, ".mid")))
    save_musicxml(
        res.notes,
        grid,
        res.key,
        str(stem_path(stem, ".musicxml")),
        chord_progression=getattr(res, "chord_progression", None),
        rests=getattr(res, "rests", None),
    )

    rep, suspects = _report_payload(
        res,
        grid,
        meter,
        pos_by_idx,
        quantize_s=quantize_s,
        transpose=transpose,
        with_pitch_curve=with_pitch_curve,
        live_notes=live_notes,
    )
    # LF on every platform: the frozen reference hashes are the artifact
    # BYTES, and Windows' text mode writes CRLF into the same report — one
    # reference could then only ever match the OS it was frozen on.
    with open(report_path(stem), "w", newline="\n", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    with open(stem_path(stem, ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "index",
                "measure",
                "beat",
                "start_s",
                "end_s",
                "duration_s",
                "midi",
                "name",
                "name_fr",
                "confidence",
                "figure",
            ]
        )
        for i, n in enumerate(res.notes):
            pos = pos_by_idx.get(i)
            w.writerow(
                [
                    i,
                    pos[0] if pos else "",
                    pos[1] if pos else "",
                    round(n.start, 4),
                    round(n.end, 4),
                    round(n.duration, 4),
                    n.midi,
                    midi_to_name(n.midi),
                    midi_to_name_fr(n.midi),
                    round(n.confidence, 3),
                    n.figure or "",
                ]
            )
    # the swallowed-phrase audit as its own CSV (a spreadsheet reads it
    # directly, session over session): one line per suspect note, empty file
    # with the header when the take is clean
    with open(stem_path(stem, ".coherence.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for suspect in suspects:
            w.writerow(suspect.csv_row())
    return rep


def engrave_pdf(stem: str | Path) -> str:
    """Engrave `<stem>.musicxml` into `<stem>.pdf` (MuseScore or LilyPond).

    Raises `PdfToolMissing` when no tool is installed and `PdfExportError`
    when the conversion itself fails, so the caller can decide how loud that
    is; the artifacts written by `export_result` are already on disk either
    way. `export_pdf` names the absence itself: this adapter never probes the
    environment a second time.
    """
    stem = Path(stem)
    return export_pdf(
        str(stem_path(stem, ".musicxml")), str(stem_path(stem, ".pdf"))
    )

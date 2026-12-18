"""Measure COn/COnP/COnPOff, run the E1 ablation, and inspect corpus E0.

Usage:
    python scripts/measure_transcription.py --truth take.truth.json --audio take.wav
    python scripts/measure_transcription.py --truth take.truth.json --reading take.json
    python scripts/measure_transcription.py --truth take.truth.json --audio take.wav --ablation
    python scripts/measure_transcription.py --corpus prises_verite
    python scripts/measure_transcription.py --status
    python scripts/measure_transcription.py --status --json e0.json

`--truth` reads the same ear-verified `<take>.truth.json` as the corpus and
`score_accuracy.py`: `checked_by: "humain"`, then midi/start/end notes. A
machine draft is refused, never scored as truth.

`--audio` analyzes the take through the production pipeline without writing
artifacts. `--reading` scores an exported JSON instead, so an existing
reading can be compared without running pYIN again.

`--ablation` is the PROVISIONAL E1 2x2 over the two evidence decisions the
engine already exposes: attack evidence (on/off) and the key-context pitch
snap (on/off). The E1 journal that would fix the design is not in this
repository, so the harness labels these axes provisional instead of
claiming the journal's definition. `--corpus` runs the same four cells over
every verified take in a folder and reports the per-cell COn/COnP/COnPOff
scores. The pipeline is only read, never changed.

`--status` inventories `prises_verite/` against the six defect families
Skill 9 names. It reports what is present, what is still a machine draft,
what lacks a frozen fingerprint, and therefore whether the E0 files are
structurally complete. The real arm is the suite's replay of those
fingerprints, never this inventory alone.

The measurement policy and MetricNote conversions live in
`v2m.core.transcription_metrics`; the E0 gate lives in
`v2m.core.transcription_corpus`. This script is their display adapter:
argparse, printing, JSON reports and audio analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from v2m.core import audio_io
from v2m.core.pipeline import AnalysisResult, AnalyzeOptions, analyze_signal
from v2m.core.transcription_corpus import (
    E0_FAMILIES,
    E0Status,
    FamilyStatus,
    build_status,
)
from v2m.core.transcription_metrics import (
    E1_CELLS,
    E1Aggregate,
    E1Cell,
    E1CellScore,
    MatchScore,
    MetricNote,
    TranscriptionScore,
    aggregate_e1,
    measure_transcription,
    metric_notes_from_prediction,
    metric_notes_from_reading,
    metric_notes_from_truth,
    score_e1_take,
    score_pipeline_notes,
)
from v2m.core.truth import (
    TRUTH_SUFFIX,
    TruthError,
    TruthTake,
    load_truth,
)

DEFAULT_CORPUS = "prises_verite"
E1_LABELS = {
    "geometry": "géométrie seule",
    "geometry_snap": "géométrie + snap",
    "attacks": "attaques seules",
    "attacks_snap": "attaques + snap",
}

__all__ = [
    "E0_FAMILIES",
    "E0Status",
    "E1Aggregate",
    "E1Cell",
    "E1CellScore",
    "E1_CELLS",
    "FamilyStatus",
    "MatchScore",
    "MetricNote",
    "TranscriptionScore",
    "aggregate_e1",
    "build_status",
    "measure_transcription",
    "metric_notes_from_prediction",
    "metric_notes_from_reading",
    "metric_notes_from_truth",
    "score_e1_take",
    "score_pipeline_notes",
]


def _cell_label(cell: E1Cell) -> str:
    return E1_LABELS[cell.key]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure note transcription and the provisional E1 2x2")
    p.add_argument("--audio", help="audio take to analyze through the production pipeline")
    p.add_argument("--truth", help="ear-verified <take>.truth.json (checked_by=humain)")
    p.add_argument("--reading", help="exported notes JSON to score without re-analysis")
    p.add_argument(
        "--ablation",
        action="store_true",
        help="run the provisional E1 2x2 (attack evidence x key snap)",
    )
    p.add_argument(
        "--corpus",
        nargs="?",
        const=DEFAULT_CORPUS,
        help=f"run E1 over every verified take in this folder (default: {DEFAULT_CORPUS})",
    )
    p.add_argument(
        "--status",
        action="store_true",
        help="inventory the E0 corpus instead of measuring a take",
    )
    p.add_argument("--json", dest="json_out", help="write the report as JSON")
    return p.parse_args(argv)


def _load_truth(path: str, audio_name: str | None = None) -> TruthTake:
    return load_truth(path, audio_name=audio_name)


def _declared_audio_name(path: str) -> str | None:
    """The WAV named by a reading-only truth document.

    A truth may be saved under another stem (`<name>.truth.json`). Reading
    mode has no WAV to name, so the document's own `audio` field is the
    source; the normal validator still checks every note. Returns None when
    the field is absent, which keeps the stem convention and its error.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        audio = data.get("audio")
        if isinstance(audio, str):
            return audio
    return None


def _load_reading(path: str) -> list[MetricNote]:
    return metric_notes_from_reading(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #


def analyze_take(path: str | Path, *, use_attacks: bool) -> AnalysisResult:
    """Analyze one take without exporting anything; production stays untouched."""
    audio_path = Path(path)
    y = audio_io.load_file(str(audio_path))
    return analyze_signal(
        y,
        audio_io.SR,
        source=str(audio_path),
        opts=AnalyzeOptions(use_attacks=use_attacks),
    )


def measure_e1_take(wav: str | Path, truth: TruthTake) -> list[E1CellScore]:
    """Run the two analyses and score one take in all four E1 cells."""
    by_attacks = {attacks: analyze_take(wav, use_attacks=attacks) for attacks in (False, True)}
    return score_e1_take(by_attacks, truth)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def run_single(args: argparse.Namespace) -> int:
    truth = _load_truth(
        args.truth,
        audio_name=(Path(args.audio).name if args.audio else _declared_audio_name(args.truth)),
    )
    if args.audio:
        result = analyze_take(args.audio, use_attacks=True)
        score = score_pipeline_notes(truth, result.notes)
        source = args.audio
        reading_n = len(result.notes)
    else:
        if not args.reading:
            raise ValueError("--reading is required when --audio is absent")
        estimate = _load_reading(args.reading)
        score = measure_transcription(metric_notes_from_truth(truth), estimate)
        source = args.reading
        reading_n = len(estimate)

    print("Mesure COn/COnP/COnPOff")
    print("-----------------------")
    print(f"  vérité  : {args.truth} ({len(truth.notes)} notes)")
    print(f"  lecture : {source} ({reading_n} notes)")
    print("")
    for name, metric in score.rows():
        print(
            f"  {name:<8} P={metric.precision:.3f} R={metric.recall:.3f} "
            f"F1={metric.f1:.3f}  ({metric.matched}/{metric.estimate_n} estimées, "
            f"{metric.matched}/{metric.reference_n} référence)"
        )
    if args.json_out:
        _write_json(
            args.json_out,
            {
                "truth": args.truth,
                "source": source,
                "metrics": _score_payload(score),
            },
        )
    return 0


def run_ablation(args: argparse.Namespace) -> int:
    if args.reading:
        print("--ablation analyzes audio; use --audio, not --reading", file=sys.stderr)
        return 2
    if not args.audio:
        print("--ablation requires --audio", file=sys.stderr)
        return 2
    truth = _load_truth(args.truth, audio_name=Path(args.audio).name)
    rows = measure_e1_take(args.audio, truth)
    _print_e1_header(args.audio, 1)
    _print_e1_rows(aggregate_e1(rows), 1)
    if args.json_out:
        _write_json(
            args.json_out,
            {
                "experiment": "E1",
                "design": "provisional 2x2: attack evidence x key-context snap",
                "provisional": True,
                "source": args.audio,
                "truth": args.truth,
                "takes": [{"source": args.audio, "cells": [_cell_payload(row) for row in rows]}],
                "aggregate": [_aggregate_payload(row) for row in aggregate_e1(rows)],
            },
        )
    return 0


def run_corpus(args: argparse.Namespace) -> int:
    folder = Path(args.corpus or DEFAULT_CORPUS)
    if not folder.is_dir():
        print(f"corpus introuvable : {folder}", file=sys.stderr)
        return 2
    takes = sorted(folder.glob("*.wav"))
    verified: list[tuple[Path, TruthTake]] = []
    skipped: list[str] = []
    for wav in takes:
        truth_path = wav.with_name(wav.stem + TRUTH_SUFFIX)
        if not truth_path.exists():
            skipped.append(f"{wav.name}: vérité absente")
            continue
        try:
            verified.append((wav, _load_truth(str(truth_path), audio_name=wav.name)))
        except (OSError, ValueError, TruthError) as exc:
            skipped.append(f"{wav.name}: {exc}")
    if not verified:
        print(f"Aucune vérité humaine dans {folder} : E0 n'est pas armé.", file=sys.stderr)
        for reason in skipped:
            print(f"  - {reason}", file=sys.stderr)
        return 2

    all_rows: list[E1CellScore] = []
    per_take: list[dict[str, object]] = []
    for wav, truth in verified:
        rows = measure_e1_take(wav, truth)
        all_rows.extend(rows)
        per_take.append(
            {
                "source": str(wav),
                "truth": str(wav.with_name(wav.stem + TRUTH_SUFFIX)),
                "cells": [_cell_payload(row) for row in rows],
            }
        )
        print(
            f"{wav.name}: "
            + " | ".join(
                f"{_cell_label(row.cell)} COn={row.score.c_on.f1:.3f} "
                f"COnP={row.score.c_on_p.f1:.3f} "
                f"COnPOff={row.score.c_on_p_off.f1:.3f}"
                for row in rows
            )
        )
    if skipped:
        print("")
        print("Ignorées :")
        for reason in skipped:
            print(f"  - {reason}")
    print("")
    _print_e1_header(str(folder), len(verified))
    _print_e1_rows(aggregate_e1(all_rows), len(verified))
    if args.json_out:
        _write_json(
            args.json_out,
            {
                "experiment": "E1",
                "design": "provisional 2x2: attack evidence x key-context snap",
                "provisional": True,
                "corpus": str(folder),
                "takes": per_take,
                "aggregate": [_aggregate_payload(row) for row in aggregate_e1(all_rows)],
                "skipped": skipped,
            },
        )
    return 0


def run_status(args: argparse.Namespace) -> int:
    folder = Path(args.corpus or DEFAULT_CORPUS)
    status = build_status(folder)
    print(f"Corpus E0 — {folder}")
    print("-------------------")
    if not folder.is_dir():
        print("  dossier absent")
    print(
        f"  familles structurées  : {status['structurally_complete_families']}/"
        f"{status['required_families']}"
    )
    print(f"  vérités des 6 familles : {status['verified_families']}/{status['required_families']}")
    print(f"  prises hors familles  : {len(status['extra_takes'])}")
    for name in status["extra_takes"]:
        print(f"    - {name}")
    if status["drafts_out_of_place"]:
        print(f"  brouillons en attente : {len(status['drafts_out_of_place'])}")
        for name in status["drafts_out_of_place"]:
            print(f"    - {name}")
    print("")
    for family in status["families"]:
        mark = "OK " if family["structurally_complete"] else "-> "
        print(f"  {mark}{family['family']:<18} {family['detail']}")
        for reason in family["missing"]:
            print(f"      manque: {reason}")
    print("")
    print(
        "E0 structure complète ; l'armement réel demande le replay pytest."
        if status["structurally_complete"]
        else "E0 non armé."
    )
    if args.json_out:
        _write_json(args.json_out, status)
    return 0


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def _score_payload(score: TranscriptionScore) -> dict[str, object]:
    return {name: _match_payload(metric) for name, metric in score.rows()}


def _cell_payload(row: E1CellScore) -> dict[str, object]:
    return {
        "cell": row.cell.key,
        "label": _cell_label(row.cell),
        "attacks": row.cell.attacks,
        "snap": row.cell.snap,
        "metrics": _score_payload(row.score),
    }


def _aggregate_payload(row: E1Aggregate) -> dict[str, object]:
    return {
        "cell": row.cell.key,
        "label": _cell_label(row.cell),
        "takes": row.takes,
        "micro": {
            "COn": _match_payload(row.c_on),
            "COnP": _match_payload(row.c_on_p),
            "COnPOff": _match_payload(row.c_on_p_off),
        },
        "macro_f1": {
            "COn": round(row.macro_c_on, 6),
            "COnP": round(row.macro_c_on_p, 6),
            "COnPOff": round(row.macro_c_on_p_off, 6),
        },
    }


def _match_payload(metric: MatchScore) -> dict[str, object]:
    return {
        "matched": metric.matched,
        "reference_n": metric.reference_n,
        "estimate_n": metric.estimate_n,
        "precision": round(metric.precision, 6),
        "recall": round(metric.recall, 6),
        "f1": round(metric.f1, 6),
    }


def _print_e1_header(source: str, takes: int) -> None:
    print("E1 2x2 (axes provisoires) — évidence d'attaque × snap de tonalité")
    print(f"  source : {source} ({takes} prise(s))")
    print("")
    print(f"  {'cellule':<20} {'COn F1':>8} {'COnP F1':>9} {'COnPOff F1':>11}")
    print(f"  {'-' * 20} {'-' * 8} {'-' * 9} {'-' * 11}")


def _print_e1_rows(rows: Sequence[E1Aggregate], takes: int) -> None:
    for row in rows:
        print(
            f"  {_cell_label(row.cell):<20} {row.macro_c_on:>8.3f} "
            f"{row.macro_c_on_p:>9.3f} {row.macro_c_on_p_off:>11.3f}"
        )
    print("")
    print(f"  F1 moyen par prise ({takes} prise(s)); le JSON porte aussi les comptes poolés.")


def _write_json(path: str, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return _dispatch(args)
    except (OSError, ValueError, TruthError) as exc:
        print(f"mesure impossible : {exc}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.status:
        return run_status(args)
    if args.corpus:
        return run_corpus(args)
    if args.ablation:
        if not args.audio or not args.truth:
            print("--ablation requires --audio and --truth", file=sys.stderr)
            return 2
        return run_ablation(args)
    if not args.truth:
        print("--truth is required (or use --status / --corpus)", file=sys.stderr)
        return 2
    if bool(args.audio) == bool(args.reading):
        print("give exactly one of --audio or --reading", file=sys.stderr)
        return 2
    return run_single(args)


if __name__ == "__main__":
    raise SystemExit(main())

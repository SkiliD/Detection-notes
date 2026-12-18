"""The take's read-out panels: waveform, results side panel, error banner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg

from ..core.chords import chord_is_close, chord_runner_up
from ..core.continuity import coherence_report
from ..core.figures import figures_summary
from ..core.i18n import (
    agreed_count,
    chord_fact_text,
    format_number,
    key_fact_text,
    note_display_pair,
    tr,
    tr_chord_label,
    tr_figure,
    tr_key_label,
)
from ..core.intonation import reported_tuning_offset_st
from ..core.intonation import summarize as summarize_intonation
from . import widgets
from .qt_stubs import plot_item
from .roll import NotesTable, SecondAxis
from .widgets import (
    ERROR_BG,
    ERROR_BORDER,
    ERROR_TEXT,
    ink_plot,
    intonation_lines,
    reading_diff_rows,
    tuning_advice,
)


class WaveformView(pg.PlotWidget):
    """Waveform overview with a playback/analysis position marker."""

    MAX_POINTS = 50_000  # plenty at screen resolution

    def __init__(self, parent=None):
        super().__init__(
            parent,
            axisItems={"bottom": SecondAxis(orientation="bottom")},
            enableMenu=False,
        )
        self.setBackground(widgets.BG_APP)
        ink_plot(self)
        plot_item(self).hideAxis("left")
        plot_item(self).setLabel("bottom", "Temps", units="s", color=widgets.TEXT_DIM)
        self._curves: list = []  # min and max envelope curves
        self._line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen((255, 170, 80, 220), width=1.2)
        )
        self.addItem(self._line)

    def set_signal(self, y: np.ndarray, sr: int) -> None:
        """Draw the overview as a min/max envelope.

        Taking every Nth sample (the obvious decimation) drops the peaks and
        makes a long take look flat; per-bucket min/max keeps the real
        dynamics at any length. The two curves read as the filled band of
        the usual waveform overview.
        """
        y = np.asarray(y, dtype=float)
        step = max(1, len(y) // self.MAX_POINTS)
        if step > 1:
            n_buckets = len(y) // step
            buckets = y[: n_buckets * step].reshape(n_buckets, step)
            t = (np.arange(n_buckets) + 0.5) * step / sr
            lo, hi = buckets.min(axis=1), buckets.max(axis=1)
        else:
            t, lo, hi = np.arange(len(y)) / sr, y, y
        for curve in self._curves:
            self.removeItem(curve)
        pen = pg.mkPen((140, 200, 255, 200), width=0.8)
        self._curves = [self.plot(t, lo, pen=pen), self.plot(t, hi, pen=pen)]
        plot_item(self).setXRange(0, len(y) / sr, padding=0)

    def set_position(self, t: float) -> None:
        self._line.setPos(t)


class ResultsPanel(pg.LayoutWidget):
    """Side panel: tempo, key, chords, stats + per-note and per-segment tables.

    All labels come from i18n.tr() and refresh via retranslate().
    """

    # The value rows, top to bottom — the i18n keys themselves. Slots
    # (_values/_labels indexes) share the key names, so one literal serves
    # both, and the tr() key guard sees every key here statically.
    SLOT_KEYS = (
        "key source",
        "key duration",
        "key tempo",
        "key meter",
        "key key",
        "key key score",
        "key alternatives",
        "key chord",
        "key notes count",
        "key measures count",
        "key figures",
        "key tuning offset",
        "key intonation",
        "key coherence",
        "key reading diff",
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = pg.QtWidgets.QLabel("")
        self._title.setStyleSheet(
            f"font-size: {widgets.TYPE_SECTION:g}pt; color: {widgets.TEXT}; "
            "padding-bottom: 6px;"
        )
        self.addWidget(self._title, row=0, col=0, colspan=2)
        # empty state: a centered invitation shown before any analysis
        self._waiting = pg.QtWidgets.QLabel("")
        self._waiting.setAlignment(pg.QtCore.Qt.AlignmentFlag.AlignCenter)
        self._waiting.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_BODY:g}pt;"
        )
        self._waiting.setVisible(False)
        self.addWidget(self._waiting, row=len(self.SLOT_KEYS) + 3, col=0, colspan=2)
        self._labels: dict[str, pg.QtWidgets.QLabel] = {}
        self._values: dict[str, pg.QtWidgets.QLabel] = {}
        for i, slot in enumerate(self.SLOT_KEYS, start=1):
            kl = pg.QtWidgets.QLabel("")
            value_label = pg.QtWidgets.QLabel("—")
            kl.setTextInteractionFlags(pg.QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            value_label.setTextInteractionFlags(
                pg.QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
            )
            value_label.setWordWrap(True)
            self.addWidget(kl, row=i, col=0)
            self.addWidget(value_label, row=i, col=1)
            self._labels[slot] = kl
            self._values[slot] = value_label

        # Per-note table: position (measure:beat) + figure
        r = len(self.SLOT_KEYS) + 1
        self._notes_table = NotesTable(5)
        self._lbl_notes = pg.QtWidgets.QLabel("")
        self.addWidget(self._lbl_notes, row=r, col=0)
        self.addWidget(self._notes_table, row=r + 1, col=0, colspan=2)
        # the live-vs-final explainer, one line per cause (a live take
        # only): hidden for a file analysis, where nothing moved
        self._lbl_explain = pg.QtWidgets.QLabel("")
        self._lbl_explain.setWordWrap(True)
        self._lbl_explain.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self._lbl_explain.setVisible(False)
        self.addWidget(self._lbl_explain, row=r + 2, col=0, colspan=2)
        # The re-analysis DIFf detail (suspects shown with their diff label,
        # one line each): filled by `set_reading_diff`, hidden when the page
        # clears it (a new take, a manual edit, a failed re-analysis). The
        # plaintext rows keep the whole detail one selectable label — no
        # second table to keep in sync with the per-note one.
        self._lbl_diff = pg.QtWidgets.QLabel("")
        self._lbl_diff.setWordWrap(True)
        self._lbl_diff.setTextInteractionFlags(
            pg.QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._lbl_diff.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self._lbl_diff.setVisible(False)
        self.addWidget(self._lbl_diff, row=r + 3, col=0, colspan=2)
        # the diff facts kept across a retranslate (the counts, the detail
        # rows, the suspects) — None = no diff shown
        self._diff_facts: dict | None = None
        self._diff_lines: tuple[str, ...] = ()
        self._diff_suspect_lines: tuple[str, ...] = ()
        self._has_results: bool = False

        # Per-segment chord table
        r2 = r + 4
        self._seg_table = self._make_table(2)
        self._lbl_segs = pg.QtWidgets.QLabel("")
        self.addWidget(self._lbl_segs, row=r2, col=0)
        self.addWidget(self._seg_table, row=r2 + 1, col=0, colspan=2)
        self.retranslate()

    @staticmethod
    def _make_table(ncols: int) -> pg.QtWidgets.QTableWidget:
        table = pg.QtWidgets.QTableWidget(0, ncols)
        header = table.horizontalHeader()
        assert header is not None, "a table owns its header"
        header.setStretchLastSection(True)
        vertical = table.verticalHeader()
        assert vertical is not None, "a table owns its header"
        vertical.setVisible(False)
        table.setEditTriggers(pg.QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setMinimumHeight(78)
        table.setMaximumHeight(280)
        return table

    def retranslate(self) -> None:
        """Refresh every label in the current language (labels only).

        One literal line per row ON PURPOSE: the tr() key guard
        (tests/test_docs_guard.py) only sees literal arguments, so a typo'd
        key fails THERE instead of reaching the user as a raw label — a
        loop over SLOT_KEYS would be an invisible dynamic call.
        """
        self._title.setText(f"<b>{tr('key results title')}</b>")
        self._waiting.setText(tr("ui panel waiting"))
        self._waiting.setVisible(self._has_results is False)
        self._labels["key source"].setText(f"<b>{tr('key source')}</b>")
        self._labels["key duration"].setText(f"<b>{tr('key duration')}</b>")
        self._labels["key tempo"].setText(f"<b>{tr('key tempo')}</b>")
        self._labels["key meter"].setText(f"<b>{tr('key meter')}</b>")
        self._labels["key key"].setText(f"<b>{tr('key key')}</b>")
        self._labels["key key score"].setText(f"<b>{tr('key key score')}</b>")
        self._labels["key alternatives"].setText(f"<b>{tr('key alternatives')}</b>")
        self._labels["key chord"].setText(f"<b>{tr('key chord')}</b>")
        self._labels["key notes count"].setText(f"<b>{tr('key notes count')}</b>")
        self._labels["key measures count"].setText(f"<b>{tr('key measures count')}</b>")
        self._labels["key figures"].setText(f"<b>{tr('key figures')}</b>")
        self._labels["key tuning offset"].setText(f"<b>{tr('key tuning offset')}</b>")
        self._labels["key intonation"].setText(f"<b>{tr('key intonation')}</b>")
        self._labels["key coherence"].setText(f"<b>{tr('key coherence')}</b>")
        self._labels["key reading diff"].setText(f"<b>{tr('key reading diff')}</b>")
        self._lbl_notes.setText(f"<b>{tr('key notes table')}</b>")
        self._lbl_segs.setText(f"<b>{tr('key chord segments')}</b>")
        self._notes_table.setHorizontalHeaderLabels(
            [
                "#",
                f"{tr('key meter')}:{tr('key time col')}",
                tr("key note col"),
                tr("key figure col"),
                tr("key voice col"),
            ]
        )
        self._seg_table.setHorizontalHeaderLabels([tr("key span col"), tr("key chord")])
        self._notes_table.resizeColumnsToContents()
        self._seg_table.resizeColumnsToContents()
        # the kept diff facts re-render in the active language (no recompute)
        self._render_diff_compact()

    def set_results(self, res) -> None:
        self._has_results = res is not None
        self._waiting.setVisible(not self._has_results)
        if res is None:
            for vl in self._values.values():
                vl.setText("—")
            return
        self._values["key source"].setText(Path(res.source).name)
        self._values["key duration"].setText(f"{format_number(res.duration_s, 2)} s")
        self._values["key tempo"].setText(
            f"{format_number(res.tempo.bpm, 1)} BPM" if res.tempo else "—"
        )
        self._values["key meter"].setText(
            res.meter.label if getattr(res, "meter", None) else tr("key default meter")
        )
        if getattr(res, "note_positions", None) and res.tempo:
            self._values["key measures count"].setText(
                str(getattr(res, "num_measures", 0) or len(res.note_positions))
            )
        else:
            self._values["key measures count"].setText("—")
        # display translates the stored canonical labels ('C major' ->
        # 'C majeur'), like the staff header already does
        # a near-tie names its runner-up, never a lone winner (key_fact_text)
        self._values["key key"].setText(key_fact_text(res.key))
        self._values["key key score"].setText(
            format_number(res.key.best.score, 2) if res.key else "—"
        )
        alts = (
            ", ".join(
                f"{tr_key_label(a.label)} {format_number(a.score, 2)}" for a in res.key.alternatives
            )
            if res.key and res.key.alternatives
            else "—"
        )
        self._values["key alternatives"].setText(alts)

        # Global chord + runner-ups (labels translated at display, like keys)
        chord = getattr(res, "chord", None)
        if chord is not None:
            # a near-tie names its runner-up and the gap (chord_fact_text);
            # the OTHER alternatives stay in the parenthetical, so the
            # runner-up is never listed twice
            txt = chord_fact_text(chord)
            rival = chord_runner_up(chord) if chord_is_close(chord) else None
            others = [c for c in (chord.alternatives or []) if c is not rival]
            if others:
                txt += "  (" + ", ".join(tr_chord_label(c.label) for c in others) + ")"
            self._values["key chord"].setText(txt)
        else:
            self._values["key chord"].setText("—")

        self._values["key notes count"].setText(str(len(res.notes)))
        # The GLOBAL tuning offset (cents) the analysis measured, with a
        # one-line intonation advice for the singer. |offset| <= 10 c is
        # dead-on (a professional reads ±5-10); 10-25 c is a mild pull to
        # correct at the next take; beyond 25 c the take sits noticeably
        # off. At the semitone cut (or beyond the ±0.35 st / 35 cent bound)
        # the offset is ambiguous: it is reported, never absorbed, so the line
        # says so instead of giving a misleading direction.
        cents = getattr(res, "tuning_offset_cents", None)
        if cents is None:
            cents = round(100.0 * reported_tuning_offset_st(res), 1)
        if cents is None:
            self._values["key tuning offset"].setText("—")
        else:
            c = float(cents)
            ambiguous = bool(getattr(res, "tuning_offset_ambiguous", False))
            advice = tr("ui tuning ambiguous") if ambiguous else tuning_advice(c)
            self._values["key tuning offset"].setText(
                f"{format_number(c, 1, sign=True)} c — {advice}"
            )
        # The take's per-note intonation report: the SAME `intonation.
        # summarize` the JSON block carries, through the SAME rendering the
        # live feedback shows while singing — one writer of the words.
        self._values["key intonation"].setText(
            "\n".join(intonation_lines(summarize_intonation(res.notes))) or "—"
        )
        figs = figures_summary(res.notes)
        self._values["key figures"].setText(
            ", ".join(f"{tr_figure(k)} ×{v}" for k, v in figs.items()) if figs else "—"
        )

        # The take's coherence verdict, where the singer looks: the same
        # `coherence_report` the JSON block carries (same evidence, same
        # thresholds), read here so the verdict needs no script and no JSON
        # diving. A file analysis without evidence shows why it is silent.
        observation = getattr(res, "observation", None)
        if observation is None:
            self._values["key coherence"].setText(
                tr("ui coherence manual")
                if getattr(res, "manual_pitch_corrections", False)
                else tr("ui coherence na")
            )
        else:
            block = coherence_report(observation, res.notes)
            checked = block["checked"]
            n_suspects = len(block["suspects"])
            if n_suspects:
                self._values["key coherence"].setText(
                    tr("ui coherence suspects").format(
                        suspects=agreed_count(n_suspects, "unit suspect one", "unit suspect many"),
                        checked=agreed_count(
                            checked, "unit audited note one", "unit audited note many"
                        ),
                    )
                )
            else:
                self._values["key coherence"].setText(
                    tr("ui coherence clean").format(
                        checked=agreed_count(
                            checked, "unit audited note one", "unit audited note many"
                        )
                    )
                )

        # Per-note table (note names follow the UI language)
        positions = getattr(res, "note_positions", None) or []
        self._notes_table.setRowCount(len(res.notes))
        for i, n in enumerate(res.notes):
            pos = positions[i] if i < len(positions) else None
            vals = [
                str(i + 1),
                f"{pos[0]}:{pos[1]:g}" if pos else "—",
                note_display_pair(n.midi),
                tr_figure(n.figure) or "—",
                # the reading's own doubt, named in words: a note on thin
                # voicing is still a note (ADR 0005), and the table says so
                tr("ui doubt voice") if getattr(n, "voice_doubt", False) else "—",
            ]
            for c, v in enumerate(vals):
                self._notes_table.setItem(i, c, pg.QtWidgets.QTableWidgetItem(v))
        self._notes_table.resizeColumnsToContents()

        # The live/final explainer: WHY the final score differs from what
        # the singer watched, one honest line per cause (numbers included).
        # A file analysis has no live reading and stays silent.
        from ..core.compare import explain as explain_block

        if getattr(res, "manual_pitch_corrections", False):
            self._lbl_explain.setText(tr("ui coherence live pending"))
            self._lbl_explain.setVisible(True)
        else:
            lines = explain_block(getattr(res, "live_vs_final", None) or {})
            if lines:
                self._lbl_explain.setText("<br>".join(lines))
                self._lbl_explain.setVisible(True)
            else:
                self._lbl_explain.setVisible(False)

    # ------------------------------------------------------------------
    # the before/after reading diff (a re-analysis's presentation; the
    # comparison object comes from core.reading_diff — page renders only)
    # ------------------------------------------------------------------
    def set_reading_diff(self, comparison) -> None:
        """Show one before/after comparison (a successful re-analysis).

        `comparison` is the core's `ReadingComparison`: the panel renders
        its counts and detail; it never re-derives. Rows are built once and
        retranslated from the same facts.
        """
        self._diff_facts = {
            "stable": comparison.count("stable"),
            "changed": comparison.count("changed"),
            "near": comparison.count("near"),
            "missing": len(comparison.missing),
            "added": len(comparison.added),
            "suspects": len(comparison.after_suspects),
        }
        rows = reading_diff_rows(comparison)
        self._diff_lines = tuple(rows)
        suspect_rows: list[str] = []
        for row in comparison.after_suspects:
            tag = tr(f"diff suspect {row.status}") if row.status else tr("diff suspect unknown")
            suspects_line = tr("ui diff suspect row").format(
                midi=note_display_pair(row.midi),
                plateau=note_display_pair(row.plateau_midi),
                dur=format_number(row.plateau_s, 2),
                offset=f"{format_number(row.plateau_offset_st, 2, sign=True)} st",
                tag=tag,
                conf=(
                    tr("ui diff confidence").format(c=format_number(row.confidence, 2))
                    if row.confidence is not None
                    else ""
                ),
            )
            suspect_rows.append(suspects_line)
        for row in comparison.resolved_suspects:
            suspect_rows.append(
                tr("ui diff suspect resolved").format(
                    midi=note_display_pair(row.midi),
                    dur=format_number(row.duration_s, 2),
                )
            )
        self._diff_suspect_lines = tuple(suspect_rows)
        self._render_diff_compact()

    def clear_reading_diff(self) -> None:
        """Drop the before/after presentation (a new take, an edit, a failure)."""
        self._diff_facts = None
        self._diff_lines = ()
        self._diff_suspect_lines = ()
        self._render_diff_compact()

    def _render_diff_compact(self) -> None:
        """Render the count line and the detail from the kept facts.

        One literal tr() line ON PURPOSE (the tr() key guard only sees
        literal arguments); the kept rows are retranslated, never recomputed.
        """
        if self._diff_facts is None:
            self._values["key reading diff"].setText(tr("ui diff none"))
            self._lbl_diff.setVisible(False)
            return
        self._values["key reading diff"].setText(tr("ui diff compact").format(**self._diff_facts))
        detail = "<br>".join(self._diff_lines)
        suspects = "<br>".join(self._diff_suspect_lines)
        if suspects:
            header = tr("ui diff suspects header").format(n=len(self._diff_suspect_lines))
            suspects = f"<b>{header}</b><br>{suspects}"
        text = "<br>".join(part for part in (detail, suspects) if part)
        self._lbl_diff.setText(text)
        self._lbl_diff.setVisible(bool(text))

    def set_chord_progression(self, res) -> None:
        """Per-measure chord progression (falls back to legacy 2 s segments).

        Split from `set_results` so the diff renderer stays off the result's
        facts — the progression rows belong to the result, re-filled by it.
        """
        prog = getattr(res, "chord_progression", None)
        if prog:
            self._seg_table.setRowCount(len(prog))
            for r, (m0, m1, c) in enumerate(prog):
                span_txt = f"m. {m0}" if m1 == m0 + 1 else f"m. {m0}–{m1 - 1}"
                self._seg_table.setItem(r, 0, pg.QtWidgets.QTableWidgetItem(span_txt))
                self._seg_table.setItem(
                    r, 1, pg.QtWidgets.QTableWidgetItem(tr_chord_label(c.label))
                )
        else:
            segs = getattr(res, "chord_segments", None) or []
            self._seg_table.setRowCount(len(segs))
            for r, (t0, t1, c) in enumerate(segs):
                self._seg_table.setItem(
                    r,
                    0,
                    pg.QtWidgets.QTableWidgetItem(
                        f"{format_number(t0, 1)} – {format_number(t1, 1)} s"
                    ),
                )
                self._seg_table.setItem(
                    r, 1, pg.QtWidgets.QTableWidgetItem(tr_chord_label(c.label))
                )
        self._seg_table.resizeColumnsToContents()


class ErrorBanner(pg.QtWidgets.QLabel):
    """Inline red banner for user-facing errors (no modal popups)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setStyleSheet(
            f"background: {ERROR_BG}; color: {ERROR_TEXT}; border: 1px solid {ERROR_BORDER};"
            "border-radius: 2px; padding: 8px; font-weight: bold;"
        )
        self.hide()

    def show_error(self, message: str) -> None:
        self.setText(f"⚠  {message}")
        self.show()

    def clear(self) -> None:
        super().setText("")
        self.hide()

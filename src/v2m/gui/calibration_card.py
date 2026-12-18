"""The home page's calibration card: five guided rounds, one verdict.

The window feeds each round's heard pitch (from the capture the CARD
asks it to open), the card names the target then renders the verdict.
The offset never feeds the recognition path (ADR 0032) — file + display
only.
"""

from __future__ import annotations

import math
from typing import Callable

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core import capture_failure, mic_cal
from ..core.i18n import format_number, note_display, tr
from ..core.music import hz_to_midi
from . import widgets
from .widgets import action_button_style, render_driver_effects


class CalibrationCard(QWidget):
    """The flow's presentation: it renders CalibrationRun's public state.

    The window composes the capture session; the card only asks for the
    flow's start/close and renders the outcome.
    """

    def __init__(self, page, on_close: Callable[[], None] | None = None) -> None:
        super().__init__()
        self._page = page
        # the card's own close action must reach the window: the capture it
        # asked for is the window's to stop (a hidden card with a live mic
        # is a leak, not a state)
        self._on_close = on_close or (lambda: None)
        # the sequence owns the targets, the round and the heard pitches;
        # this widget only renders its public state. The e2e test reads the
        # same state, instead of three private widget fields.
        self.run = mic_cal.CalibrationRun()
        # the endpoint the report must keep saying in the active language:
        # None (run in progress), "saved" or "forgotten". A finished run has
        # no armed target, so retranslate renders this state, not a round.
        self._outcome: str | None = None
        # the two LIVE lines are formatted from these facts, never frozen
        # sentences: the heard note and a capture refusal must follow the
        # active language like every other line.
        self._heard_hz: float | None = None
        self._error: str | None = None
        self._error_key = ""
        root = QVBoxLayout(self)
        root.setContentsMargins(
            widgets.SPACE_SECTION,
            widgets.SPACE_RELATED,
            widgets.SPACE_SECTION,
            widgets.SPACE_RELATED,
        )
        self.prompt = QLabel("")
        self.prompt.setWordWrap(True)
        root.addWidget(self.prompt)
        self.progress = QLabel("")
        root.addWidget(self.progress)
        # what the mic reads RIGHT NOW: the one proof the flow is hearing
        # something. Without it a dead mic and a wrong note look identical
        # (a frozen prompt) and the user concludes the mic is not detected.
        self.heard_line = QLabel("")
        self.heard_line.setVisible(False)
        root.addWidget(self.heard_line)
        # a driver effects chain filters a SHARED capture before the app hears
        # it, so the offset measured here would carry someone else's processing
        self._driver_effects = False
        self.label_driver_effects = QLabel("")
        self.label_driver_effects.setWordWrap(True)
        self.label_driver_effects.setVisible(False)
        root.addWidget(self.label_driver_effects)
        self.error_line = QLabel("")
        self.error_line.setWordWrap(True)
        self.error_line.setVisible(False)
        root.addWidget(self.error_line)
        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.setVisible(False)
        root.addWidget(self.verdict)
        actions = QHBoxLayout()
        self.btn_stop = QPushButton("")
        self.btn_stop.clicked.connect(self.reset)
        actions.addWidget(self.btn_stop)
        self.btn_save = QPushButton("")
        self.btn_save.clicked.connect(self._save)
        self.btn_save.setVisible(False)
        actions.addWidget(self.btn_save)
        self.btn_forget = QPushButton("")
        self.btn_forget.clicked.connect(self._forget)
        actions.addWidget(self.btn_forget)
        actions.addStretch(1)
        root.addLayout(actions)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        """Rebuild the card's local styles from the active shared palette.

        The tokens are read THROUGH the module: a `from .widgets import`
        copy keeps the palette it was imported with, so the card kept the
        dark sheet under a light theme.
        """
        self.setStyleSheet(
            f"background: {widgets.BG_SUNKEN}; border: 1px solid {widgets.BORDER};"
            " border-radius: 2px;"
        )
        self.prompt.setStyleSheet(
            f"color: {widgets.TEXT}; font-size: {widgets.TYPE_BODY:g}pt;"
        )
        self.progress.setStyleSheet(f"color: {widgets.TEXT_DIM};")
        self.heard_line.setStyleSheet(f"color: {widgets.TEXT_DIM};")
        self.label_driver_effects.setStyleSheet(
            f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.error_line.setStyleSheet(f"color: {widgets.TEXT};")
        self.verdict.setStyleSheet(
            f"color: {widgets.TEXT}; font-size: {widgets.TYPE_BODY:g}pt;"
        )
        self.btn_stop.setStyleSheet(action_button_style(primary=False))
        self.btn_save.setStyleSheet(action_button_style(primary=True))
        self.btn_forget.setStyleSheet(action_button_style(primary=False))

    # the flow's states
    def start(self) -> None:
        """A fresh run: rounds cleared, first target named."""
        self.run.start()
        self._outcome = None
        self.verdict.setVisible(False)
        self.btn_save.setVisible(False)
        self.error_line.setVisible(False)
        self.heard_line.setVisible(False)
        self._driver_effects = False  # a new flow opens its own capture
        self._heard_hz = None
        self._error = None
        self._render_driver_effects()
        self._render_round()

    def _render_round(self) -> None:
        """The current round's prompt (re-rendered on a language switch).

        The target is READ OUT: the rounds rise by semitones (C, C#, D,
        D#, E) and a singer left guessing them holds the same note for
        five rounds — refused by the ±TARGET_ST gate every time, with no
        difference on screen from a microphone that hears nothing.
        """
        target = self.run.target
        if target is None:
            return
        self.prompt.setText(
            tr("ui calibrate target").format(
                n=self.run.round + 1,
                total=mic_cal.ROUNDS,
                note=note_display(int(round(float(hz_to_midi(target))))),
            )
        )
        self.progress.setText(self._age_line())

    def set_heard(self, hz: float | None) -> None:
        """What the capture reads NOW (None = nothing above the gate)."""
        self._heard_hz = hz
        self._render_heard()
        self.heard_line.setVisible(True)

    def _render_heard(self) -> None:
        """Format the last pitch in the active language (never freeze it)."""
        hz = self._heard_hz
        if hz is None or not math.isfinite(hz) or hz <= 0:
            self.heard_line.setText(tr("ui calibrate silent"))
        else:
            midi = int(round(float(hz_to_midi(hz))))
            self.heard_line.setText(tr("ui calibrate heard").format(note=note_display(midi)))

    def set_driver_effects(self, flagged: bool) -> None:
        """Say whether the driver may have processed this flow's capture."""
        self._driver_effects = flagged
        self._render_driver_effects()

    def _render_driver_effects(self) -> None:
        render_driver_effects(self.label_driver_effects, self._driver_effects)

    def set_error(self, error: str, failure_key: str = "") -> None:
        """A capture that never opened must be SAID (never a frozen prompt).

        The error and its key stay as facts; the sentence is rendered from
        them, so a language switch cannot leave the old one on screen.
        """
        self.heard_line.setVisible(False)
        self._error = error
        self._error_key = failure_key
        self._render_error()
        self.error_line.setVisible(True)

    def _render_error(self) -> None:
        if self._error is not None:
            self.error_line.setText(
                capture_failure.capture_failure_message(self._error, self._error_key)
            )

    def _age_line(self) -> str:
        saved = mic_cal.read()
        if saved is None:
            return ""
        import time

        age_s = time.time() - float(saved["date_s"])
        return tr("ui calibrate saved").format(
            cents=format_number(float(saved["offset_cents"]), 1, sign=True), age_s=int(age_s)
        )

    def feed(self, hz: float | None) -> bool:
        """One heard round; False while the held pitch is not the target.

        The sequence owns the ±TARGET_ST gate and the advance; this method
        only renders the state it returns. Without the gate, the previous
        round's held note was graded against the NEXT round's target (read
        -122 cents, measured): the round waits until the singer reaches the
        asked note.
        """
        if self.run.finished:
            return True
        if not self.run.feed(hz):
            return False
        if self.run.finished:
            self._render_verdict()
        else:
            self._render_round()
        return True

    def _render_verdict(self) -> None:
        """The run's public verdict, rendered once the five rounds are in."""
        verdict = self.run.verdict
        if verdict is None:
            return
        if verdict.recordable:
            self.prompt.setText(
                tr("ui calibrate found").format(
                    cents=format_number(verdict.offset_cents or 0.0, 1, sign=True)
                )
            )
            self.btn_save.setVisible(True)
        else:
            self.prompt.setText(tr("ui calibrate none"))
            self.btn_save.setVisible(False)
        self.progress.setText(
            tr("ui calibrate counts").format(used=verdict.n_used, skipped=verdict.n_skipped)
        )
        self.verdict.setVisible(True)
        self.verdict.setText(tr("ui calibrate context"))

    def _save(self) -> None:
        verdict = self.run.verdict
        if verdict is not None and mic_cal.write(verdict, self.run.targets):
            self._outcome = "saved"
            self._render_state()

    def _forget(self) -> None:
        mic_cal.clear()
        self._outcome = "forgotten"
        self._heard_hz = None
        self._error = None
        self.heard_line.setVisible(False)
        self.error_line.setVisible(False)
        self._render_state()

    def _render_state(self) -> None:
        """Render the run's endpoint, so a language switch cannot lose it.

        The prompt is a state machine, not the last round: a finished
        verdict, a saved offset and a forgotten calibration each own a
        sentence, and `retranslate` must re-render the CURRENT one. Save
        stays hidden after it was spent, and Forget after it was used — a
        language switch must never offer a second write.
        """
        if self._outcome == "forgotten":
            self.prompt.setText(tr("ui calibrate forgotten"))
            self.progress.setText("")
            self.verdict.setVisible(False)
            self.btn_save.setVisible(False)
        elif self._outcome == "saved":
            self.progress.setText(self._age_line())
            self.btn_save.setVisible(False)
            self.prompt.setText(tr("ui calibrate saved now"))
            self.verdict.setVisible(True)
            self.verdict.setText(tr("ui calibrate context"))
        elif self.run.finished:
            self._render_verdict()
        elif self.run.target is not None:
            self._render_round()

    def reset(self) -> None:
        """Close the card; the next open starts fresh."""
        self.setVisible(False)
        self._heard_hz = None
        self._error = None
        self.heard_line.setVisible(False)
        self.error_line.setVisible(False)
        self._on_close()

    def retranslate(self) -> None:
        self.btn_stop.setText(tr("ui calibrate stop"))
        self.btn_save.setText(tr("ui calibrate save"))
        self.btn_forget.setText(tr("ui calibrate forget"))
        self._render_driver_effects()  # the sentence follows the language
        self._render_heard()  # the live pitch follows it too
        self._render_error()  # so does a capture refusal
        self._render_state()  # round, verdict, saved and forgotten all follow it

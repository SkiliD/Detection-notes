"""The settings and diagnostics dialog, away from the home page's take-offs.

The home page is for starting a take. The microphone, the appearance switch,
the calibration rounds and the take history are settings or diagnostics:
they belong in one secondary window, opened by one quiet link. The dialog is
non-modal so a calibration round can run while the main window stays usable,
and closing it releases the calibration capture it started.
"""

from __future__ import annotations

from collections.abc import Callable

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core import coherence as coh
from ..core.i18n import format_number, tr
from . import widgets
from .calibration_card import CalibrationCard
from .qt_stubs import graphics_scene, plot_item
from .widgets import page_scroll, quiet_button_style


def _rule(object_name: str, thickness: int) -> QFrame:
    """One horizontal rule, painted by the application stylesheet."""
    rule = QFrame()
    rule.setObjectName(object_name)
    rule.setFrameShape(QFrame.Shape.NoFrame)
    rule.setFixedHeight(thickness)
    return rule


def caption_style() -> str:
    """A caption or a field note: the smallest of the four type sizes."""
    return f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"


def _combo_style(border: str) -> str:
    """One combo field with a readable edge and the shared ink focus ring.

    The field's 1 px edge uses `TEXT_DIM`, not the copper accent: copper is
    spent on the primary action, and this edge still clears 3:1 against both
    surfaces in both palettes. The focus rule pays for its extra border pixel
    out of the padding, so taking focus never resizes the field.
    """
    return (
        f"QComboBox {{ background: {widgets.BG_SUNKEN}; color: {widgets.TEXT}; "
        f"border: 1px solid {border}; border-radius: {widgets.CONTROL_RADIUS}px; "
        "padding: 4px 26px 4px 4px; }}"
        # The native drop-down paints its own square edge over the field's
        # round corner; a transparent drop-down leaves the field in charge.
        "QComboBox::drop-down { border: none; background: transparent; width: 22px; }"
        "QComboBox::down-arrow { image: none; }"
        f"QComboBox:focus {{ border: 2px dashed {widgets.TEXT}; padding: 3px 25px 3px 3px; }}"
    )


class SettingsDialog(QDialog):
    """Settings for the next capture, then the calibration and take history."""

    def __init__(
        self,
        parent: QWidget | None,
        toggle_language: Callable[[], None],
        snapshot_factory: Callable[[], coh.EvidenceSnapshot],
        show_status: Callable[[str, int], None],
        on_calibrate_toggled: Callable[[bool], None] | None = None,
        input_devices: Callable[[], list[tuple[str, str]]] | None = None,
        selected_input_key: str | None = None,
        input_device_changed: Callable[[str | None], None] | None = None,
        driver_note: Callable[[str], str | None] | None = None,
        theme: str = "dark",
        theme_changed: Callable[[str], None] | None = None,
        refresh_on_init: bool = True,
    ) -> None:
        super().__init__(parent)
        self._on_calibrate_toggled = on_calibrate_toggled or (lambda _on: None)
        self._snapshot_factory = snapshot_factory
        self._show_status = show_status
        self._input_devices = input_devices or (lambda: [])
        self._input_device_changed = input_device_changed or (lambda _key: None)
        self._driver_note = driver_note or (lambda _name: None)
        self._selected_input_key = selected_input_key
        self._theme_changed = theme_changed or (lambda _theme: None)
        self._theme = theme
        self._input_device_name = ""
        self._input_device_fell_back = False
        self._snapshot: coh.EvidenceSnapshot | None = None
        self._health_plot: pg.PlotWidget | None = None
        self._diagnostics_layout: QVBoxLayout | None = None
        self._health_plot_index = 0
        self.setModal(False)
        self.setSizeGripEnabled(True)
        # Two columns of the longest quiet label (285 px) plus the gap and the
        # page margins: a narrower dialog would scroll sideways over its own
        # settings instead of stacking them.
        self.setMinimumSize(640, 480)
        self.resize(720, 640)
        self._build(toggle_language)
        self.retranslate()
        if refresh_on_init:
            self.refresh_theme()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build(self, toggle_language: Callable[[], None]) -> None:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(
            widgets.SPACE_PAGE, widgets.SPACE_PAGE, widgets.SPACE_PAGE, widgets.SPACE_PAGE
        )
        layout.setSpacing(0)

        self.heading = QLabel("")
        self.heading.setWordWrap(True)
        self.heading.setStyleSheet(widgets.display_title_style(widgets.TYPE_SECTION))
        layout.addWidget(self.heading)
        self.intro = QLabel("")
        self.intro.setWordWrap(True)
        self.intro.setStyleSheet(caption_style())
        layout.addWidget(self.intro)
        layout.addSpacing(widgets.SPACE_RELATED)
        layout.addWidget(_rule("hairline", 1))
        layout.addSpacing(widgets.SPACE_SECTION)

        self._build_settings(layout, toggle_language)
        layout.addSpacing(widgets.SPACE_SECTION)
        self._build_input(layout)
        layout.addSpacing(widgets.SPACE_SECTION)
        self._build_diagnostics(layout)
        layout.addStretch(1)

        self.btn_close = QPushButton("")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)
        layout.addSpacing(widgets.SPACE_SECTION)
        layout.addWidget(self.btn_close, 0, Qt.AlignmentFlag.AlignRight)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = page_scroll(content)
        outer.addWidget(self.scroll_area)

    def _build_settings(
        self, layout: QVBoxLayout, toggle_language: Callable[[], None]
    ) -> None:
        settings = QGridLayout()
        settings.setContentsMargins(0, 0, 0, 0)
        settings.setHorizontalSpacing(widgets.SPACE_RELATED)
        settings.setVerticalSpacing(widgets.SPACE_RELATED)
        settings.setColumnStretch(0, 1)
        settings.setColumnStretch(1, 1)

        self.btn_lang = QPushButton("")
        self.btn_lang.setMinimumHeight(40)
        self.btn_lang.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lang.clicked.connect(toggle_language)
        settings.addWidget(self.btn_lang, 0, 0)

        self.theme_selector = widgets.InkComboBox()
        self.theme_selector.setMinimumHeight(40)
        self.theme_selector.setSizePolicy(
            self.theme_selector.sizePolicy().Policy.Expanding,
            self.theme_selector.sizePolicy().verticalPolicy(),
        )
        self.theme_selector.currentIndexChanged.connect(self._on_theme_selected)
        settings.addWidget(self.theme_selector, 0, 1)

        self.btn_coherence = QPushButton("")
        self.btn_coherence.setMinimumHeight(40)
        self.btn_coherence.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_coherence.clicked.connect(self.open_coherence)
        settings.addWidget(self.btn_coherence, 1, 0)

        self.btn_calibrate = QPushButton("")
        self.btn_calibrate.setMinimumHeight(40)
        self.btn_calibrate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_calibrate.clicked.connect(self.open_calibration)
        settings.addWidget(self.btn_calibrate, 1, 1)
        layout.addLayout(settings)

    def _build_input(self, layout: QVBoxLayout) -> None:
        self.input_label = QLabel("")
        self.input_label.setStyleSheet(caption_style())
        layout.addWidget(self.input_label)
        layout.addSpacing(widgets.SPACE_TIGHT)

        self.input_device = widgets.InkComboBox()
        # A combo asks for the width of its WIDEST item; one long or missing
        # device name then stretches the whole dialog and adds a horizontal
        # scrollbar. Ignore that hint and size the field from the dialog.
        self.input_device.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.input_device.setMinimumContentsLength(24)
        self.input_device.setMinimumWidth(0)
        self.input_device.setSizePolicy(
            self.input_device.sizePolicy().Policy.Ignored,
            self.input_device.sizePolicy().Policy.Fixed,
        )
        self.input_device.currentIndexChanged.connect(self.select_input_device)
        layout.addWidget(self.input_device)

        self.input_device_status = QLabel("")
        self.input_device_status.setWordWrap(True)
        self.input_device_status.setStyleSheet(caption_style())
        layout.addWidget(self.input_device_status)

        self.input_device_note = QLabel("")
        self.input_device_note.setWordWrap(True)
        self.input_device_note.setStyleSheet(caption_style())
        self.input_device_note.setVisible(False)
        layout.addWidget(self.input_device_note)

    def _build_diagnostics(self, layout: QVBoxLayout) -> None:
        self.diagnostics_label = QLabel("")
        self.diagnostics_label.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        layout.addWidget(self.diagnostics_label)
        layout.addSpacing(widgets.SPACE_TIGHT)

        self.calibration_card = CalibrationCard(
            self, on_close=lambda: self._on_calibrate_toggled(False)
        )
        self.calibration_card.setVisible(False)
        layout.addWidget(self.calibration_card)
        layout.addSpacing(widgets.SPACE_RELATED)

        self.coherence_text = QPlainTextEdit("")
        self.coherence_text.setReadOnly(True)
        self.coherence_text.setVisible(False)
        self.coherence_text.setMinimumHeight(180)
        layout.addWidget(self.coherence_text)

        self._diagnostics_layout = layout
        self._health_plot_index = layout.count()

    # ------------------------------------------------------------------
    # Opening and closing
    # ------------------------------------------------------------------
    def _present(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def open_calibration(self) -> None:
        """Show the dialog, then toggle the calibration card."""
        self._present()
        self.calibration_card.setVisible(not self.calibration_card.isVisible())
        self.coherence_text.setVisible(False)
        if self._health_plot is not None:
            self._health_plot.setVisible(False)
        self._on_calibrate_toggled(self.calibration_card.isVisible())

    def open_coherence(self) -> None:
        """Show the dialog, load one evidence snapshot, render the reading."""
        self._present()
        if self.calibration_card.isVisible():
            self.calibration_card.setVisible(False)
            self._on_calibrate_toggled(False)
        try:
            snapshot = self._snapshot_factory()
        except Exception as error:
            self.coherence_text.setPlainText(tr("err ui unreadable").format(e=error))
            self.coherence_text.setVisible(True)
            return
        self._snapshot = snapshot
        if not snapshot.takes:
            self.coherence_text.setPlainText(tr("ui coherence none"))
            self.coherence_text.setVisible(True)
            self._draw_health(snapshot.health_weeks)
            return
        text = coh.session_table_text(
            snapshot.takes,
            rows=snapshot.sessions,
            weeks=snapshot.health_weeks,
        )
        if snapshot.practice_windows:
            text += "\n" + tr("ui practice windows title") + "\n"
            for window in snapshot.practice_windows:
                rate = (
                    format_number(window["suspect_rate"], 1)
                    if window["suspect_rate"] is not None
                    else "-"
                )
                contours = (
                    f"{format_number(round(window['contour_rate'] * 100), 0)}%"
                    if window["contour_rate"] is not None
                    else "-"
                )
                text += (
                    tr("ui practice window row").format(
                        window=tr(f"time {window['window']}"),
                        takes=window["takes"],
                        rate=rate,
                        contours=contours,
                    )
                    + "\n"
                )
        self.coherence_text.setPlainText(text)
        self.coherence_text.setVisible(True)
        self._draw_health(snapshot.health_weeks)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's own name
        """Closing the dialog releases the calibration capture it started."""
        if self.calibration_card.isVisible():
            self.calibration_card.setVisible(False)
            self._on_calibrate_toggled(False)
        super().closeEvent(event)

    @property
    def snapshot(self) -> coh.EvidenceSnapshot | None:
        """The evidence snapshot shown by the last coherence open."""
        return self._snapshot

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _on_theme_selected(self, index: int) -> None:
        theme = self.theme_selector.itemData(index)
        if theme not in ("dark", "light") or theme == self._theme:
            return
        self._theme = theme
        self._theme_changed(theme)

    def set_theme(self, theme: str) -> None:
        """Keep the selector aligned with the application theme fact."""
        if theme not in widgets.THEMES:
            raise ValueError(f"unknown theme: {theme}")
        self._theme = theme
        index = self.theme_selector.findData(theme)
        if index >= 0 and index != self.theme_selector.currentIndex():
            self.theme_selector.blockSignals(True)
            self.theme_selector.setCurrentIndex(index)
            self.theme_selector.blockSignals(False)

    def _refresh_input_devices(self) -> None:
        """Refresh the available-input list while preserving its stable key."""
        selected = self._selected_input_key
        devices = self._input_devices()
        self.input_device.blockSignals(True)
        self.input_device.clear()
        self.input_device.addItem(tr("ui input device default"), None)
        found_selected = selected is None
        for key, label in devices:
            self.input_device.addItem(label, key)
            found_selected = found_selected or key == selected
        if selected is not None and not found_selected:
            parts = selected.split("\x1f")
            missing_name = parts[1] if len(parts) > 1 else selected
            self.input_device.addItem(
                tr("ui input device unavailable").format(device=missing_name), selected
            )
        index = self.input_device.findData(selected)
        self.input_device.setCurrentIndex(index if index >= 0 else 0)
        self.input_device.blockSignals(False)
        self.input_device.setToolTip(tr("ui input device tooltip"))

    def select_input_device(self, index: int) -> None:
        """The user picked an input device: record its key and tell the window."""
        key = self.input_device.itemData(index)
        self._selected_input_key = key
        self._input_device_changed(key)

    def set_input_device_status(self, name: str, fell_back: bool = False) -> None:
        """Show the endpoint selected for the next capture."""
        self._input_device_name = name
        self._input_device_fell_back = fell_back
        self._refresh_input_devices()
        self._render_input_device_status()

    def _render_input_device_status(self) -> None:
        key = (
            "ui input device fallback next"
            if self._input_device_fell_back
            else "ui input device next"
        )
        self.input_device_status.setText(tr(key).format(device=self._input_device_name))
        note = self._driver_note(self._input_device_name) or ""
        self.input_device_note.setText(note)
        self.input_device_note.setVisible(bool(note))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @property
    def health_plot(self) -> pg.PlotWidget:
        """The health chart, built on first access when coherence opens."""
        if self._health_plot is None:
            self._health_plot = self._build_health_plot()
        return self._health_plot

    def _build_health_plot(self) -> pg.PlotWidget:
        plot = pg.PlotWidget(enableMenu=False)
        plot.setVisible(False)
        plot.setFixedHeight(140)
        plot.setMaximumWidth(640)
        plot.hideAxis("bottom")
        item = plot_item(plot)
        item.hideButtons()
        item.setMouseEnabled(x=False, y=False)
        for axis in ("left", "bottom"):
            item.getAxis(axis).setPen(pg.mkPen(widgets.BORDER))
            item.getAxis(axis).setTextPen(pg.mkPen(widgets.TEXT_DIM))
        item.vb.setBackgroundColor(widgets.BG_SUNKEN)
        item.setTitle(
            tr("ui health chart title"),
            color=widgets.TEXT,
            size=f"{widgets.TYPE_CAPTION:g}pt",
        )
        graphics_scene(plot).sigMouseClicked.connect(self.on_health_clicked)
        layout = self._diagnostics_layout
        if layout is not None:
            layout.insertWidget(
                self._health_plot_index, plot, 0, Qt.AlignmentFlag.AlignHCenter
            )
        return plot

    def _draw_health(self, weeks: list[dict]) -> None:
        self.health_plot.clear()
        if not weeks:
            self.health_plot.setVisible(False)
            return
        xs = list(range(len(weeks)))
        ys = [week["contour_rate"] * 100.0 for week in weeks]
        self.health_plot.plot(xs, ys, pen=pg.mkPen(widgets.TEXT, width=2), antialias=True)
        self.health_plot.addItem(
            pg.ScatterPlotItem(
                xs,
                ys,
                size=9,
                brush=pg.mkBrush(widgets.TEXT),
                pen=pg.mkPen(widgets.BG_SUNKEN),
            )
        )
        plot_item(self.health_plot).setXRange(-0.5, len(weeks) - 0.5, padding=0)
        plot_item(self.health_plot).setYRange(0, 100, padding=0)
        self.health_plot.setVisible(True)

    def on_health_clicked(self, event) -> None:
        """Show the selected week's takes from the same snapshot as the chart."""
        if getattr(event, "button", lambda: None)() != pg.QtCore.Qt.MouseButton.LeftButton:
            return
        snapshot = self._snapshot
        if snapshot is None or not snapshot.health_weeks:
            self._show_status(tr("ui health click none"), 5_000)
            return
        x = float("nan")
        try:
            x = plot_item(self.health_plot).vb.mapSceneToView(event.scenePos()).x()
            index = int(round(x))
        except Exception:
            index = -1
        if not x == x or abs(x - round(x)) > 0.5 or not 0 <= index < len(snapshot.health_weeks):
            self._show_status(tr("ui health click none"), 5_000)
            return
        week = snapshot.health_weeks[index]
        status = coh.week_detail_status(week)
        if not status:
            self._show_status(tr("ui health click none"), 5_000)
            return
        self._show_status(status, 8_000)
        self.coherence_text.setPlainText(coh.week_detail_text(week, snapshot.takes))

    # ------------------------------------------------------------------
    # Language and theme
    # ------------------------------------------------------------------
    def retranslate(self) -> None:
        self.setWindowTitle(tr("ui settings title"))
        self.heading.setText(tr("ui settings title"))
        self.intro.setText(tr("ui settings intro"))
        self.input_label.setText(tr("ui home microphone"))
        self.diagnostics_label.setText(tr("ui settings diagnostics"))
        self.btn_lang.setText(tr("ui lang button"))
        self.btn_coherence.setText(tr("ui coherence sessions btn"))
        self.btn_calibrate.setText(tr("ui calibrate mic button"))
        self.btn_close.setText(tr("ui settings close"))
        self.theme_selector.setAccessibleName(tr("ui theme label"))
        self.theme_selector.setToolTip(tr("ui theme label"))
        self.theme_selector.blockSignals(True)
        self.theme_selector.clear()
        self.theme_selector.addItem(tr("ui theme dark"), "dark")
        self.theme_selector.addItem(tr("ui theme light"), "light")
        self.theme_selector.setCurrentIndex(max(0, self.theme_selector.findData(self._theme)))
        self.theme_selector.blockSignals(False)
        self.input_device.setAccessibleName(tr("ui home microphone"))
        self.btn_coherence.setToolTip(tr("ui coherence sessions tooltip"))
        self._refresh_input_devices()
        self._render_input_device_status()
        self.calibration_card.retranslate()
        if self._health_plot is not None:
            plot_item(self._health_plot).setTitle(
                tr("ui health chart title"),
                color=widgets.TEXT,
                size=f"{widgets.TYPE_CAPTION:g}pt",
            )

    def refresh_theme(self) -> None:
        """Refresh the dialog's inline palette and its plot axes."""
        self.heading.setStyleSheet(widgets.display_title_style(widgets.TYPE_SECTION))
        self.intro.setStyleSheet(caption_style())
        self.input_label.setStyleSheet(caption_style())
        self.diagnostics_label.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        self.input_device_status.setStyleSheet(caption_style())
        self.input_device_note.setStyleSheet(caption_style())
        self.coherence_text.setStyleSheet(
            f"background: {widgets.BG_SUNKEN}; color: {widgets.TEXT}; "
            f"border: 1px solid {widgets.BORDER}; border-radius: 2px; "
            f"padding: 8px; font-size: {widgets.TYPE_CAPTION:g}pt;"
        )
        self.calibration_card.refresh_theme()
        if self._health_plot is not None:
            item = plot_item(self._health_plot)
            for axis in ("left", "bottom"):
                item.getAxis(axis).setPen(pg.mkPen(widgets.BORDER))
                item.getAxis(axis).setTextPen(pg.mkPen(widgets.TEXT_DIM))
            item.vb.setBackgroundColor(widgets.BG_SUNKEN)
            item.setTitle(
                tr("ui health chart title"),
                color=widgets.TEXT,
                size=f"{widgets.TYPE_CAPTION:g}pt",
            )
            self._draw_health(self._snapshot.health_weeks if self._snapshot else [])
        self.btn_lang.setStyleSheet(quiet_button_style())
        self.btn_coherence.setStyleSheet(quiet_button_style())
        self.btn_calibrate.setStyleSheet(quiet_button_style())
        self.btn_close.setStyleSheet(quiet_button_style())
        self.theme_selector.setStyleSheet(_combo_style(widgets.TEXT_DIM))
        self.input_device.setStyleSheet(_combo_style(widgets.TEXT_DIM))

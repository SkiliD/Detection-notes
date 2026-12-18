"""The home page: three arrangements, one bounded measure and one archive read.

`StartView` is the first-run invitation, `ColumnView` is the single-column
arrangement below 1168 px and `SpreadView` is the two-column arrangement at and
above it. The page owns the archive read, the measure, the stacked views and
the settings dialog; each view owns its own widgets and texts.
"""

from __future__ import annotations

from typing import Callable, ClassVar

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import coherence as coh
from ..core import takes
from . import widgets
from .home_views import (
    SPREAD_MEASURE,
    SPREAD_MIN_WIDTH,
    ColumnView,
    SpreadView,
    StartView,
    TakeRow,
    WeekBlock,
    day_text,
    facts_text,
    moment_text,
    week_duration_text,
    week_range_text,
)
from .retheme import retheme_tree
from .settings_dialog import SettingsDialog
from .widgets import page_scroll

# The reading measure: wide enough for the two words under the plate in both
# languages, narrow enough that the eye returns to the left edge without
# hunting — a column, not a full-width form.
ACTION_COLUMN_MAX = 640

# The page's own breathing room: the page step, like the window's edge.
PAGE_MARGIN = widgets.SPACE_PAGE

# How many archived readings the page shows.
RECENT_LIMIT = 6


def _measure_width(view: StartView | ColumnView | SpreadView, available: int) -> int:
    """The active view's measure, bounded by the available width."""
    wanted = SPREAD_MEASURE if isinstance(view, SpreadView) else ACTION_COLUMN_MAX
    return min(wanted, max(0, available))


class _HomeStack(QStackedWidget):
    """A stack whose hidden pages never contribute to the page's size hints."""

    def sizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().sizeHint()
        return current.sizeHint()

    def minimumSizeHint(self) -> QSize:
        current = self.currentWidget()
        if current is None:
            return super().minimumSizeHint()
        return current.minimumSizeHint()


class _Measure(QWidget):
    """The active measure: hidden pages never contribute to its size hints."""

    def __init__(self, home: HomePage) -> None:
        super().__init__()
        self._home = home

    def _view_hint(self, minimum: bool) -> QSize:
        view = self._home._active_view
        if view is None:
            return QSize(0, 0)
        layout = view.layout()
        if layout is None:
            return QSize(0, 0)
        height = layout.minimumSize().height() if minimum else layout.sizeHint().height()
        return QSize(0, height)

    def sizeHint(self) -> QSize:
        return self._view_hint(minimum=False)

    def minimumSizeHint(self) -> QSize:
        return self._view_hint(minimum=True)


class _HomeContent(QWidget):
    """The scroll content: its height follows the active view only."""

    def __init__(self, home: HomePage) -> None:
        super().__init__()
        self._home = home

    def _content_hint(self) -> QSize:
        view = self._home._active_view
        if view is None:
            return QSize(0, 2 * PAGE_MARGIN)
        layout = view.layout()
        if layout is None:
            return QSize(0, 2 * PAGE_MARGIN)
        return QSize(0, layout.minimumSize().height() + 2 * PAGE_MARGIN)

    def sizeHint(self) -> QSize:
        return self._content_hint()

    def minimumSizeHint(self) -> QSize:
        return self._content_hint()

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt's own name
        view = self._home._active_view
        if view is None:
            return 2 * PAGE_MARGIN
        margin = 2 * PAGE_MARGIN
        measure_width = _measure_width(view, width - margin)
        layout = view.layout()
        height = -1
        if layout is not None and layout.hasHeightForWidth():
            height = layout.heightForWidth(measure_width)
        if height < 0:
            height = view.sizeHint().height()
        return max(view.minimumSizeHint().height(), height) + margin


__all__ = [
    "ACTION_COLUMN_MAX",
    "PAGE_MARGIN",
    "RECENT_LIMIT",
    "SPREAD_MEASURE",
    "SPREAD_MIN_WIDTH",
    "ColumnView",
    "HomePage",
    "SpreadView",
    "StartView",
    "TakeRow",
    "WeekBlock",
    "day_text",
    "facts_text",
    "moment_text",
    "week_duration_text",
    "week_range_text",
]


class HomePage(QWidget):
    """The home screen: the active arrangement and one settings dialog."""

    SURFACE: ClassVar[frozenset[str]] = frozenset(
        {
            "calibration_open",
            "close_calibration_card",
            "feed_calibration",
            "refresh_theme",
            "retranslate",
            "set_calibration_driver_effects",
            "set_calibration_error",
            "set_calibration_heard",
            "set_input_device_status",
            "set_theme",
            "show_coherence",
            "start_calibration_card",
        }
    )

    def __init__(
        self,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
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
        open_take: Callable[[str], None] | None = None,
        refresh_settings_on_init: bool = True,
    ) -> None:
        super().__init__()
        self._snapshot_factory = snapshot_factory
        self._show_status = show_status
        self._theme = theme
        self._open_take = open_take
        self._archive = takes.HomeArchive(takes=(), week=None)
        self._active_view: StartView | ColumnView | SpreadView | None = None
        self._build(open_file, start_live, open_finder)
        self.settings_dialog = SettingsDialog(
            self,
            toggle_language=toggle_language,
            snapshot_factory=snapshot_factory,
            show_status=show_status,
            on_calibrate_toggled=on_calibrate_toggled,
            input_devices=input_devices,
            selected_input_key=selected_input_key,
            input_device_changed=input_device_changed,
            driver_note=driver_note,
            theme=theme,
            theme_changed=theme_changed,
            refresh_on_init=refresh_settings_on_init,
        )
        self._alias_settings_widgets()

    def _alias_settings_widgets(self) -> None:
        """Keep the historical page attributes pointing at the dialog's widgets.

        Tests and the window read the home page's settings through these names.
        The widgets live in the dialog, and every write goes through the same
        object.
        """
        dialog = self.settings_dialog
        self.btn_lang = dialog.btn_lang
        self.theme_selector = dialog.theme_selector
        self.btn_coherence = dialog.btn_coherence
        self.btn_calibrate = dialog.btn_calibrate
        self.input_device = dialog.input_device
        self.input_device_status = dialog.input_device_status
        self.input_device_note = dialog.input_device_note
        self.calibration_card = dialog.calibration_card
        self.coherence_text = dialog.coherence_text

    @property
    def health_plot(self):
        """The dialog's health chart, created when coherence opens."""
        return self.settings_dialog.health_plot

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build(
        self,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
    ) -> None:
        content = _HomeContent(self)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN, PAGE_MARGIN)
        layout.setSpacing(0)

        self._measure = _Measure(self)
        self._measure.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        )
        measure_layout = QVBoxLayout(self._measure)
        measure_layout.setContentsMargins(0, 0, 0, 0)
        measure_layout.setSpacing(0)

        self._stack = _HomeStack(self._measure)
        self._stack.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        self._stack.setMinimumWidth(0)
        measure_layout.addWidget(self._stack)

        callbacks = {
            "open_file": open_file,
            "start_live": start_live,
            "open_finder": open_finder,
            "open_settings": self._open_settings,
            "open_take": (
                self._open_archive_take if self._open_take is not None else None
            ),
        }
        self._start_view = StartView(**callbacks)
        self._column_view = ColumnView(**callbacks)
        self._spread_view = SpreadView(**callbacks)
        self._views = (self._start_view, self._column_view, self._spread_view)
        for view in self._views:
            view.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
            )
            view.setMinimumWidth(0)
            self._stack.addWidget(view)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addStretch(1)
        row.addWidget(self._measure)
        row.addStretch(1)
        layout.addLayout(row, 1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll_area = page_scroll(content)
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        outer.addWidget(self.scroll_area)
        self._refresh_archive()

    @property
    def active_view(self) -> StartView | ColumnView | SpreadView:
        """The view currently on screen."""
        assert self._active_view is not None, "the home page selects a view at build"
        return self._active_view

    @property
    def title(self):
        return self.active_view.title

    @property
    def subtitle(self):
        return self.active_view.subtitle

    @property
    def btn_live(self):
        return self.active_view.btn_live

    @property
    def btn_file(self):
        return self.active_view.btn_file

    @property
    def btn_finder(self):
        return self.active_view.btn_finder

    @property
    def hint(self):
        return self.active_view.hint

    @property
    def btn_settings(self):
        return self.active_view.btn_settings

    @property
    def privacy(self):
        return self.active_view.privacy

    # ------------------------------------------------------------------
    # Archive and view selection
    # ------------------------------------------------------------------
    def _open_archive_take(self, take: takes.TakeSummary) -> None:
        """Open one take's kept audio through the window's analysis entry."""
        if self._open_take is None or take.audio is None:
            return
        self._open_take(str(take.audio))

    def _refresh_archive(self) -> None:
        """Read the archive once and give the same facts to all three views."""
        self._archive = takes.home_archive(limit=RECENT_LIMIT)
        for view in self._views:
            view.set_archive(self._archive)
        self._select_view()
        self._relayout()

    def _select_view(self) -> None:
        """Choose Start, Column or Spread and move focus off a hidden view."""
        if not self._archive.takes:
            view = self._start_view
        elif self.width() >= SPREAD_MIN_WIDTH:
            view = self._spread_view
        else:
            view = self._column_view
        previous = self._active_view
        focused = self.focusWidget()
        move_focus = (
            previous is not None
            and previous is not view
            and focused is not None
            and previous.isAncestorOf(focused)
        )
        self._active_view = view
        self._stack.setCurrentWidget(view)
        content = self.scroll_area.widget()
        if content is not None:
            content.updateGeometry()
        if move_focus:
            view.btn_live.setFocus(Qt.FocusReason.OtherFocusReason)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt's own name
        super().resizeEvent(event)
        self._select_view()
        self._relayout()
        QTimer.singleShot(0, self._relayout)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt's own name
        super().showEvent(event)
        self._relayout()
        self._refresh_archive()
        QTimer.singleShot(0, self._relayout)

    def _relayout(self) -> None:
        """Size the measure from the active view and the viewport."""
        viewport = self.scroll_area.viewport()
        assert viewport is not None, "a scroll area owns its viewport"
        available = viewport.width() - 2 * PAGE_MARGIN
        self._measure.setFixedWidth(_measure_width(self.active_view, available))

    # ------------------------------------------------------------------
    # Settings dialog delegation
    # ------------------------------------------------------------------
    def _open_settings(self) -> None:
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def show_coherence(self) -> None:
        """Open the settings dialog and load one evidence snapshot."""
        self.settings_dialog.open_coherence()

    def set_input_device_status(self, name: str, fell_back: bool = False) -> None:
        """Show the endpoint selected for the next capture in the dialog."""
        self.settings_dialog.set_input_device_status(name, fell_back)

    def calibration_open(self) -> bool:
        """Whether the calibration card is currently shown."""
        return self.calibration_card.isVisible()

    def close_calibration_card(self) -> None:
        """Hide the calibration card."""
        self.calibration_card.setVisible(False)

    def start_calibration_card(self) -> None:
        """Start the calibration card's round collector."""
        self.calibration_card.start()

    def set_calibration_driver_effects(self, flagged: bool) -> None:
        """Say whether this calibration capture's driver may process the signal."""
        self.calibration_card.set_driver_effects(flagged)

    def set_calibration_error(self, msg: str, failure_key: str) -> None:
        """Name a calibration capture failure on the card."""
        self.calibration_card.set_error(msg, failure_key)

    def set_calibration_heard(self, hz: float | None) -> None:
        """Update the card's heard-pitch readout."""
        self.calibration_card.set_heard(hz)

    def feed_calibration(self, hz: float | None) -> bool:
        """Feed the held pitch to the armed round; True when the round advanced."""
        return self.calibration_card.feed(hz)

    def set_theme(self, theme: str) -> None:
        """Keep the dialog's selector aligned with the application theme fact."""
        if theme not in widgets.THEMES:
            raise ValueError(f"unknown theme: {theme}")
        self._theme = theme
        self.settings_dialog.set_theme(theme)

    # ------------------------------------------------------------------
    # Language and theme
    # ------------------------------------------------------------------
    def retranslate(self) -> None:
        for view in self._views:
            view.retranslate()
        self.settings_dialog.retranslate()
        self._relayout()

    def retheme(self) -> None:
        """Re-ink painted widgets and keep previews in step with the palette."""
        retheme_tree(self)
        for view in self._views:
            view.refresh_theme()

    def refresh_theme(self) -> None:
        """Refresh every view's local palette and the dialog it owns."""
        for view in self._views:
            view.refresh_theme()
        self.settings_dialog.refresh_theme()
        self._relayout()

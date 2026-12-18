"""The home page composes the three architectures over one archive read.

StartView is the first-run invitation, ColumnView is the single-column
arrangement below 1168 px and SpreadView is the two-column arrangement at and
above it. HomePage owns the measure, the view switch, the archive read and the
settings dialog; the views own their widgets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QPoint, QSize, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QLabel,
    QPushButton,
    QSizePolicy,
)

from v2m.core import coherence as coh
from v2m.core import i18n, takes
from v2m.core.i18n import set_language, tr
from v2m.gui import widgets
from v2m.gui.home_page import (
    ACTION_COLUMN_MAX,
    PAGE_MARGIN,
    RECENT_LIMIT,
    SPREAD_MEASURE,
    SPREAD_MIN_WIDTH,
)
from v2m.gui.home_views import (
    COMPACT_MINI,
    LEAD_MINI,
    PREVIEW_HEIGHT,
    ColumnView,
    SpreadView,
    StartView,
    TakeRow,
    WeekBlock,
)

_REFERENCE_TAKES = (
    ("live_20261027_184400", 27, 12.3, 144.0),
    ("live_20261027_183000", 43, 24.8, 167.0),
    ("live_20261027_181300", 31, 25.176, 162.0),
    ("live_20261013_132700", 21, 12.2, 156.0),
    ("live_20261012_124400", 17, 11.2, 167.0),
    ("live_20261010_190700", 20, 12.1, 153.0),
)

_DEFAULT_POINTS = (
    {"start_s": 0.2, "end_s": 0.8, "midi": 60},
    {"start_s": 1.0, "end_s": 1.6, "midi": 64},
)


def _settle_page(page) -> None:
    """Run the page's own layout until its measured width is stable."""
    for _ in range(4):
        QApplication.processEvents()
        page._relayout()
        content = page.scroll_area.widget()
        content.layout().activate()
        page.scroll_area.updateGeometry()
    QApplication.processEvents()


_NAV_CALLS: list[str] = []


@pytest.fixture(scope="module")
def _driver_note_holder():
    """One endpoint note shared by the module's page, reset before each test."""

    class _Note:
        value: str | None = None

        def __call__(self, name: str) -> str | None:
            return self.value

    return _Note()


@pytest.fixture
def driver_note(_driver_note_holder):
    """What the OS reports for the next capture; a test sets `value`."""
    _driver_note_holder.value = None
    return _driver_note_holder


@pytest.fixture(scope="module")
def _open_take_holder():
    """One Open recorder shared by the module's page, reset before each test."""

    class _Open:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def __call__(self, path: str) -> None:
            self.calls.append(path)

    return _Open()


@pytest.fixture
def open_take(_open_take_holder):
    """The page's TakeRow callback: one path per activation."""
    _open_take_holder.calls.clear()
    return _open_take_holder


def _write_report(
    root,
    stem,
    *,
    notes,
    duration,
    bpm=None,
    points=None,
    audio=True,
):
    """One archived take with a real report, optional BPM and preview notes."""
    folder = Path(root) / stem
    folder.mkdir(parents=True, exist_ok=True)
    source_points = _DEFAULT_POINTS if points is None else points
    report_points = []
    for point in source_points:
        if isinstance(point, takes.TakePoint):
            report_points.append(
                {
                    "start_s": point.start_s,
                    "end_s": point.end_s,
                    "midi": point.midi,
                }
            )
        else:
            report_points.append(
                {
                    key: value
                    for key, value in dict(point).items()
                    if key in {"start_s", "end_s", "midi"}
                }
            )
    report = {
        "n_notes": notes,
        "duration_s": duration,
        "notes": report_points,
        "key": {"best": "A# minor"},
    }
    if bpm is not None:
        report["tempo"] = {"bpm": bpm}
    (folder / f"{stem}.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    if audio:
        (folder / f"{stem}.wav").write_bytes(b"RIFF")
    return folder


def _write_reference_six(root, *, notes=None, duration=None, bpm=None, audio=True):
    """The six reference takes from the plan, newest first."""
    for stem, base_notes, base_duration, base_bpm in _REFERENCE_TAKES:
        _write_report(
            root,
            stem,
            notes=base_notes if notes is None else notes,
            duration=base_duration if duration is None else duration,
            bpm=base_bpm if bpm is None else bpm,
            audio=audio,
        )


def _show_six(page, width=1280, **report_kwargs):
    _write_reference_six(coh.LIVE_TAKES_DIR, **report_kwargs)
    page.resize(width, 780)
    page._refresh_archive()
    _settle_page(page)
    return page.active_view


def _has_ink(widget) -> bool:
    image = widget.grab().toImage()
    return any(
        image.pixelColor(x, y).alpha() > 0
        for y in range(image.height())
        for x in range(image.width())
    )


def _tab_stops(page) -> list:
    stops: list = []
    widget = page.btn_live
    seen: set[int] = set()
    for _ in range(300):
        if widget.focusPolicy() != Qt.FocusPolicy.NoFocus and widget.isVisible():
            stops.append(widget)
        widget = widget.nextInFocusChain()
        if widget is page.btn_live or id(widget) in seen:
            break
        seen.add(id(widget))
    return stops


def _visible_labels(root) -> list[QLabel]:
    return [label for label in root.findChildren(QLabel) if label.isVisible()]


def _snapshot() -> coh.EvidenceSnapshot:
    return coh.EvidenceSnapshot(
        root=coh.LIVE_TAKES_DIR,
        takes=[],
        sessions=[],
        days=[],
        practice_windows=[],
        health_weeks=[],
        regression=None,
        journal={},
    )


@pytest.fixture(scope="module")
def _home(qapp, tmp_path_factory, _driver_note_holder, _open_take_holder):
    """One HomePage and SettingsDialog for the module, built once."""
    from v2m.gui.home_page import HomePage

    widgets.set_theme("dark")
    qapp.setStyleSheet(widgets.theme_stylesheet())
    saved_coh = coh.LIVE_TAKES_DIR
    saved_takes = takes.LIVE_TAKES_DIR
    root = tmp_path_factory.mktemp("home_page_start")
    coh.LIVE_TAKES_DIR = root
    takes.LIVE_TAKES_DIR = root
    try:
        home = HomePage(
            open_file=lambda: _NAV_CALLS.append("file"),
            start_live=lambda: _NAV_CALLS.append("live"),
            open_finder=lambda: _NAV_CALLS.append("finder"),
            toggle_language=lambda: None,
            snapshot_factory=_snapshot,
            show_status=lambda *_: None,
            driver_note=_driver_note_holder,
            open_take=_open_take_holder,
        )
        set_language("fr")
        home.retranslate()
        home.resize(1280, 780)
        home.show()
        for _ in range(3):
            qapp.processEvents()
    finally:
        coh.LIVE_TAKES_DIR = saved_coh
        takes.LIVE_TAKES_DIR = saved_takes
    yield home
    home.settings_dialog.close()
    home.close()


@pytest.fixture
def page(_home, qapp, driver_note, open_take):
    """Reset the shared page so each test starts on a clean home screen."""
    _NAV_CALLS.clear()
    set_language("fr")
    widgets.set_theme("dark")
    _home.set_theme("dark")
    _home.set_input_device_status("")
    _home.retranslate()
    dialog = _home.settings_dialog
    dialog.close()
    dialog.calibration_card.setVisible(False)
    dialog.coherence_text.setVisible(False)
    dialog.health_plot.setVisible(False)
    dialog.resize(720, 640)
    _home.resize(1280, 780)
    _home.show()
    for _ in range(3):
        qapp.processEvents()
    _home._refresh_archive()
    _settle_page(_home)
    yield _home


def test_the_home_is_anchored_to_the_top(page):
    """The masthead keeps the page's top edge in Start and Column."""
    page.resize(1280, 900)
    _settle_page(page)
    surface = page.scroll_area.widget()
    view = page.active_view
    assert isinstance(view, StartView)
    rule_top = view.masthead_rule.mapTo(surface, QPoint(0, 0)).y()
    assert rule_top == PAGE_MARGIN

    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    page.resize(900, 900)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, ColumnView)
    rule_top = view.masthead_rule.mapTo(surface, QPoint(0, 0)).y()
    assert rule_top == PAGE_MARGIN


def test_spread_header_keeps_title_row_and_two_rules(page):
    """The wide masthead is one row between a 2 px rule and a 1 px rule."""
    view = _show_six(page, 1280)
    assert isinstance(view, SpreadView)
    assert view.masthead_rule.height() == 2
    assert view.deck_rule.height() == 1
    title_pos = view.title.mapTo(view, QPoint(0, 0))
    subtitle_pos = view.subtitle.mapTo(view, QPoint(0, 0))
    rule_pos = view.masthead_rule.mapTo(view, QPoint(0, 0))
    assert title_pos.x() == 0
    assert title_pos.y() == rule_pos.y() + view.masthead_rule.height() + widgets.SPACE_SECTION
    assert subtitle_pos.y() == title_pos.y()
    assert view.subtitle.maximumWidth() == 440
    assert view.subtitle.width() <= 440
    assert subtitle_pos.x() + view.subtitle.width() == view.width()
    header_bottom = max(
        title_pos.y() + view.title.height(),
        subtitle_pos.y() + view.subtitle.height(),
    )
    deck_pos = view.deck_rule.mapTo(view, QPoint(0, 0))
    assert deck_pos.y() == header_bottom + widgets.SPACE_SECTION
    columns_top = view.left_column.mapTo(view, QPoint(0, 0)).y()
    assert columns_top == deck_pos.y() + view.deck_rule.height() + widgets.SPACE_SECTION


def test_the_primary_action_is_a_compact_plate_with_a_waveform_mark(page):
    """The plate, its waveform mark and the two words keep one left edge."""
    page.resize(1280, 780)
    _settle_page(page)
    views = [page.active_view]
    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    page.resize(900, 780)
    page._refresh_archive()
    _settle_page(page)
    views.append(page.active_view)
    _write_reference_six(coh.LIVE_TAKES_DIR)
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    views.append(page.active_view)
    assert [type(view) for view in views] == [StartView, ColumnView, SpreadView]
    surface = page.scroll_area.widget()
    for view in views:
        assert view.btn_live.height() == 48
        assert not view.btn_live.icon().isNull()
        assert view.btn_live.iconSize() == QSize(18, 18)
        assert view.btn_live.styleSheet() == widgets.action_button_style(primary=True)
        assert view.btn_file.styleSheet() == widgets.link_button_style(ink=True)
        assert view.btn_finder.styleSheet() == widgets.link_button_style(ink=True)
        assert view.btn_settings.styleSheet() == widgets.link_button_style()
        left = view.btn_live.mapTo(view, QPoint(0, 0)).x()
        assert left == 0
        assert 0 < view.btn_live.width() < view.width()
        assert view.btn_file.mapTo(view, QPoint(0, 0)).x() == left
        assert view.btn_file.mapTo(view, QPoint(0, 0)).x() < view.btn_finder.mapTo(
            view, QPoint(0, 0)
        ).x()
        plate_bottom = (
            view.btn_live.mapTo(view, QPoint(0, 0)).y() + view.btn_live.height()
        )
        assert view.btn_file.mapTo(view, QPoint(0, 0)).y() >= plate_bottom - 2
        surface_left = view.btn_live.mapTo(surface, QPoint(0, 0)).x()
        assert surface_left > 0
        assert surface_left + view.btn_live.width() < surface.width()
        page.refresh_theme()
        assert not view.btn_live.icon().isNull()
        assert view.btn_live.styleSheet() == widgets.action_button_style(primary=True)
        assert view.btn_file.styleSheet() == widgets.link_button_style(ink=True)
        assert view.btn_finder.styleSheet() == widgets.link_button_style(ink=True)
        assert view.btn_settings.styleSheet() == widgets.link_button_style()


def test_the_settings_link_sits_below_the_actions(page):
    """The quiet settings link never competes with the take-offs."""
    page.resize(1280, 780)
    _settle_page(page)
    view = page.active_view
    bottom = (
        view.btn_finder.mapTo(view, QPoint(0, 0)).y() + view.btn_finder.height()
    )
    settings_top = view.btn_settings.mapTo(view, QPoint(0, 0)).y()
    assert settings_top >= bottom - 2
    assert widgets.ACCENT not in view.btn_settings.styleSheet()
    assert widgets.PLATE in view.btn_live.styleSheet()
    assert widgets.ACCENT not in view.btn_live.styleSheet()


def test_archive_chooses_start_column_or_spread_by_width(page):
    """The archive and the page width choose exactly one of the three views."""
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    start = page.active_view
    assert isinstance(start, StartView)
    assert page._stack.currentWidget() is start
    assert page._measure.width() == ACTION_COLUMN_MAX == 640
    assert start.take_rows == []
    assert not hasattr(start, "week_block")
    assert not page._column_view.isVisible()
    assert not page._spread_view.isVisible()

    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    for width in (900, 1167):
        page.resize(width, 780)
        page._refresh_archive()
        _settle_page(page)
        view = page.active_view
        assert isinstance(view, ColumnView)
        assert page._stack.currentWidget() is view
        assert page._measure.width() == ACTION_COLUMN_MAX == 640
        assert view.isVisible()
        assert not start.isVisible()
        assert not page._spread_view.isVisible()

    _write_reference_six(coh.LIVE_TAKES_DIR)
    for width in (1168, 1280):
        page.resize(width, 780)
        page._refresh_archive()
        _settle_page(page)
        view = page.active_view
        assert isinstance(view, SpreadView)
        assert page._stack.currentWidget() is view
        assert page._measure.width() == SPREAD_MEASURE == 1120
        assert view.isVisible()
        assert not page._start_view.isVisible()
        assert not page._column_view.isVisible()


def test_spread_columns_gutter_preview_rows_week_footer(page):
    """The wide arrangement keeps its measured columns, gutter, week and foot."""
    view = _show_six(page, 1280)
    assert isinstance(view, SpreadView)
    assert page._measure.width() == SPREAD_MEASURE == 1120
    left = view.left_column
    right = view.right_column
    assert left.width() == 535
    assert right.width() == 536
    assert left.width() + right.width() == 1071
    assert (left.width() + right.width()) / 2 == 535.5
    left_right = left.mapTo(view, QPoint(0, 0)).x() + left.width()
    right_left = right.mapTo(view, QPoint(0, 0)).x()
    rule_x = view.gutter_rule.mapTo(view, QPoint(0, 0)).x()
    assert rule_x - left_right == 24
    assert right_left - (rule_x + view.gutter_rule.width()) == 24
    assert right_left - left_right == 49
    assert view.gutter_rule.width() == 1
    assert view.lead_row.preview.width() == 535
    assert view.lead_row.preview.height() == PREVIEW_HEIGHT == 140
    visible_rows = [row for row in view.take_rows if row.isVisible()]
    assert len(view.rows) == 5
    assert visible_rows == view.take_rows
    for row in view.rows:
        assert (row.preview.width(), row.preview.height()) == COMPACT_MINI == (72, 28)
    last_row_bottom = (
        view.rows[-1].mapTo(right, QPoint(0, 0)).y() + view.rows[-1].height()
    )
    week_top = view.week_block.mapTo(right, QPoint(0, 0)).y()
    assert week_top > last_row_bottom
    assert view.week_block.isVisible()
    assert view.week_block.rule is not None
    assert view.week_block.rule.isVisible()
    assert view.btn_settings.isVisible()
    assert view.privacy.isVisible()
    assert view.privacy.maximumWidth() == 430
    assert view.privacy.width() <= 430
    privacy_right = (
        view.privacy.mapTo(view, QPoint(0, 0)).x() + view.privacy.width()
    )
    assert privacy_right == view.width()
    settings_bottom = (
        view.btn_settings.mapTo(view, QPoint(0, 0)).y() + view.btn_settings.height()
    )
    assert view.height() - settings_bottom <= 6


def test_spread_1280_by_780_with_six_real_reports_does_not_scroll(page):
    """Six real reference reports fit the suite's 1280x780 window."""
    view = _show_six(page, 1280)
    assert isinstance(view, SpreadView)
    assert page.scroll_area.verticalScrollBar().maximum() == 0
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    viewport = page.scroll_area.viewport()
    settings_bottom = page.btn_settings.mapTo(
        viewport, page.btn_settings.rect().bottomLeft()
    ).y()
    assert settings_bottom <= viewport.height()
    assert page.privacy.isVisible()
    assert view.lead_row.facts.text() == "27 notes · 12,3 s · 144 BPM"
    assert view.week_block.figures.text() == "3 prises · 101 notes · 1 min 02"
    assert view.week_block.range.text() == "26 oct. – 1 nov."
    texts = [label.text() for label in _visible_labels(view)]
    assert all("A# minor" not in text and "C major" not in text for text in texts)


def test_column_arrangement_lists_lead_and_five_compact_rows(page):
    """Column A shows the newest take large, five compact rows and the week."""
    _write_reference_six(coh.LIVE_TAKES_DIR)
    for width in (900, 1167):
        page.resize(width, 780)
        page._refresh_archive()
        _settle_page(page)
        view = page.active_view
        assert isinstance(view, ColumnView)
        assert page._measure.width() == ACTION_COLUMN_MAX == 640
        assert view.recent_title.text() == tr("ui recent takes") == "Dernières prises"
        assert view.week_block.variant == "line"
        assert view.week_block.rule is None
        title_pos = view.week_block.title.mapTo(view, QPoint(0, 0))
        figures_pos = view.week_block.figures.mapTo(view, QPoint(0, 0))
        range_pos = view.week_block.range.mapTo(view, QPoint(0, 0))
        assert title_pos.x() == 0
        assert title_pos.y() == figures_pos.y() == range_pos.y()
        assert figures_pos.x() >= title_pos.x() + view.week_block.title.width()
        assert range_pos.x() > figures_pos.x()
        assert range_pos.x() + view.week_block.range.width() == view.width()
        assert view.week_block.figures.text() == "3 prises · 101 notes · 1 min 02"
        assert view.week_block.range.text() == "26 oct. – 1 nov."
        assert view.lead_row.variant == "lead"
        assert (
            view.lead_row.preview.width(),
            view.lead_row.preview.height(),
        ) == LEAD_MINI == (136, 44)
        for row in view.rows:
            assert (row.preview.width(), row.preview.height()) == COMPACT_MINI
        visible = [row for row in view.take_rows if row.isVisible()]
        assert len(visible) == 6
        assert len(set(visible)) == 6
        assert len(page._archive.takes) <= RECENT_LIMIT
        assert visible == view.take_rows
        assert [row.when.text() for row in visible] == [
            "27 oct. 18:44",
            "27 oct. 18:30",
            "27 oct. 18:13",
            "13 oct. 13:27",
            "12 oct. 12:44",
            "10 oct. 19:07",
        ]
        assert page.scroll_area.horizontalScrollBar().maximum() == 0


def test_single_take_hides_the_right_list_and_week_absent_when_none(page):
    """One take collapses B's list; 40+ week entries remove the week block."""
    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, SpreadView)
    assert view.rows_block.isHidden()
    assert not view.rows_block.isVisible()
    assert view.lead_row.isVisible()
    assert all(row.isHidden() for row in view.rows)
    assert view.week_block.isVisible()
    assert view.week_block.rule is not None
    assert view.week_block.rule.isVisible()
    assert sum(1 for block in view.findChildren(WeekBlock) if block.isVisible()) == 1
    first_item = view.week_slot_layout.itemAt(0)
    assert first_item is not None
    assert first_item.widget() is view.week_block
    assert first_item.spacerItem() is None
    last_item = view.week_slot_layout.itemAt(view.week_slot_layout.count() - 1)
    assert last_item is not None
    assert last_item.spacerItem() is not None
    assert view.week_block.height() < view.right_column.height()
    assert view.week_block.mapTo(view.right_column, QPoint(0, 0)).y() == 0
    assert view.week_block.mapTo(view, QPoint(0, 0)).y() == view.right_column.mapTo(
        view, QPoint(0, 0)
    ).y()
    assert [row for row in view.take_rows if row.isVisible()] == [view.lead_row]

    page.resize(900, 780)
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    assert column.lead_row.isVisible()
    assert all(row.isHidden() for row in column.rows)
    assert column.week_block.isVisible()
    assert [row for row in column.take_rows if row.isVisible()] == [column.lead_row]

    _write_reference_six(coh.LIVE_TAKES_DIR)
    for index in range(38):
        (Path(coh.LIVE_TAKES_DIR) / f"live_20261026_1200{index:02d}").mkdir()
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, SpreadView)
    assert page._archive.week is None
    assert view.week_block.isHidden()
    assert view.week_block.rule is not None
    assert not view.week_block.rule.isVisible()
    assert view.rows_block.isVisible()
    assert len([row for row in view.take_rows if row.isVisible()]) == 6
    week_title = tr("ui week latest")
    assert week_title not in [label.text() for label in _visible_labels(view)]
    assert sum(1 for block in view.findChildren(WeekBlock) if block.isVisible()) == 0

    page.resize(900, 780)
    page._refresh_archive()
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    assert column.week_block.isHidden()
    assert column.week_block.rule is None
    assert len([row for row in column.take_rows if row.isVisible()]) == 6
    assert week_title not in [label.text() for label in _visible_labels(column)]


def test_take_without_audio_note_or_bpm(page, open_take):
    """Missing audio, notes, BPM or bad notes keep the row's other facts."""
    root = coh.LIVE_TAKES_DIR
    _write_report(
        root,
        "live_20261027_180000",
        notes=12,
        duration=3.4,
        bpm=120,
        audio=False,
    )
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, SpreadView)
    row = view.lead_row
    assert row.when.text() == "27 oct. 18:00"
    assert row.facts.text() == "12 notes · 3,4 s · 120 BPM"
    assert row.preview.isVisible()
    assert _has_ink(row.preview)
    assert row.word.isHidden()
    assert not row.isEnabled()
    assert row.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert row.accessibleName() == ""
    assert row.toolTip() == ""
    open_take.calls.clear()
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().center())
    QApplication.processEvents()
    assert open_take.calls == []

    page.resize(900, 780)
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    assert column.lead_row.word.isHidden()
    assert not column.lead_row.isEnabled()
    assert _has_ink(column.lead_row.preview)

    _write_report(
        root,
        "live_20261027_181000",
        notes=0,
        duration=2.0,
        bpm=140,
        points=(),
    )
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, SpreadView)
    row = view.lead_row
    assert row.when.text() == "27 oct. 18:10"
    assert row.facts.text() == "0 notes · 2,0 s · 140 BPM"
    assert row.preview.isVisible()
    assert row.preview.height() == PREVIEW_HEIGHT
    assert not _has_ink(row.preview)
    assert row.word.isVisible()
    assert row.isEnabled()
    assert row.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert "27 oct. 18:10" in row.accessibleName()
    assert "0 notes" in row.accessibleName()
    open_take.calls.clear()
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().center())
    QApplication.processEvents()
    assert open_take.calls == [
        str(Path(root) / "live_20261027_181000" / "live_20261027_181000.wav")
    ]

    page.resize(900, 780)
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    column_row = column.lead_row
    assert column_row.preview.isVisible()
    assert not _has_ink(column_row.preview)
    assert column_row.word.isVisible()
    assert column_row.isEnabled()

    _write_report(
        root,
        "live_20261027_182000",
        notes=12,
        duration=3.4,
        bpm=None,
    )
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    assert page.active_view.lead_row.facts.text() == "12 notes · 3,4 s"
    assert "BPM" not in page.active_view.lead_row.facts.text()
    page.resize(900, 780)
    _settle_page(page)
    assert page.active_view.lead_row.facts.text() == "12 notes · 3,4 s"
    assert "BPM" not in page.active_view.lead_row.facts.text()

    _write_report(
        root,
        "live_20261027_183000",
        notes=12,
        duration=3.4,
        bpm=None,
        points=(
            {"start_s": 0.1, "end_s": 0.2, "midi": 60},
            {"start_s": 0.4, "end_s": 0.3, "midi": 62},
            {"start_s": 0.5, "end_s": 0.6, "midi": 200},
            {"start_s": 0.7, "end_s": 0.8, "midi": 64},
        ),
    )
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, SpreadView)
    row = view.lead_row
    assert row.facts.text() == "12 notes · 3,4 s"
    assert page._archive.takes[0].notes == 12
    assert len(page._archive.takes[0].preview) == 2
    assert _has_ink(row.preview)


def test_whole_row_is_the_target_and_opens_audio_analysis(page, open_take, qapp):
    """Clicks, keys and the accessible name use the row's archive audio."""
    _write_reference_six(coh.LIVE_TAKES_DIR)
    original_language = i18n.get_language()
    try:
        for width, variant in ((900, "lead"), (1280, "preview")):
            open_take.calls.clear()
            page.resize(width, 780)
            page._refresh_archive()
            _settle_page(page)
            view = page.active_view
            assert isinstance(view, (ColumnView, SpreadView))
            row = view.lead_row
            assert isinstance(row, TakeRow)
            assert isinstance(row, QPushButton)
            assert row.variant == variant
            assert row.width() >= 24 and row.height() >= 24
            assert isinstance(row.word, QLabel)
            assert row.word.font().underline()
            assert row.word.focusPolicy() == Qt.FocusPolicy.NoFocus
            assert row.word.text() == tr("ui open take") == "Analyser"
            assert view.btn_live.styleSheet() == widgets.action_button_style(primary=True)
            assert view.btn_file.styleSheet() == widgets.link_button_style(ink=True)
            assert view.btn_finder.styleSheet() == widgets.link_button_style(ink=True)
            assert view.btn_settings.styleSheet() == widgets.link_button_style()
            expected_name = tr("ui open take label").format(
                when="27 oct. 18:44", facts="27 notes · 12,3 s · 144 BPM"
            )
            assert row.accessibleName() == expected_name
            assert row.toolTip() == expected_name
            assert "audio gardé" in expected_name
            wav = str(
                Path(coh.LIVE_TAKES_DIR)
                / "live_20261027_184400"
                / "live_20261027_184400.wav"
            )
            preview_point = row.preview.mapTo(row, row.preview.rect().center())
            QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=preview_point)
            qapp.processEvents()
            assert open_take.calls == [wav]
            facts_point = row.facts.mapTo(row, row.facts.rect().center())
            QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=facts_point)
            qapp.processEvents()
            assert open_take.calls == [wav, wav]
            blank_point = row.rect().bottomRight() - QPoint(2, 2)
            assert row.childAt(blank_point) is None
            QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=blank_point)
            qapp.processEvents()
            assert open_take.calls == [wav, wav, wav]
            page.activateWindow()
            row.setFocus()
            qapp.processEvents()
            for key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
                before = len(open_take.calls)
                QTest.keyClick(row, key)
                qapp.processEvents()
                assert len(open_take.calls) == before + 1
                assert open_take.calls[-1] == wav

        set_language("en")
        page.retranslate()
        for width in (900, 1280):
            page.resize(width, 780)
            _settle_page(page)
            row = page.active_view.lead_row
            label = tr("ui open take label").format(
                when="27 Oct 18:44", facts="27 notes · 12.3 s · 144 BPM"
            )
            assert row.accessibleName() == label == row.toolTip()
            assert "kept audio" in label
            assert row.word.text() == "Analyse"
        set_language("fr")
        page.retranslate()

        _write_report(
            coh.LIVE_TAKES_DIR,
            "live_20261028_120000",
            notes=5,
            duration=2.0,
            audio=False,
        )
        page.resize(1280, 780)
        page._refresh_archive()
        _settle_page(page)
        row = page.active_view.lead_row
        assert not row.isEnabled()
        assert row.word.isHidden()
        assert row.focusPolicy() == Qt.FocusPolicy.NoFocus
        open_take.calls.clear()
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().center())
        QTest.keyClick(row, Qt.Key.Key_Return)
        QTest.keyClick(row, Qt.Key.Key_Space)
        qapp.processEvents()
        assert open_take.calls == []
    finally:
        set_language(original_language)
        page.retranslate()


def test_tab_order_is_plate_words_row_lead_five_settings(page):
    """Tab visits the plate, words, visible rows and settings only."""
    page.resize(1280, 780)
    _settle_page(page)
    assert isinstance(page.active_view, StartView)
    assert _tab_stops(page) == [
        page.btn_live,
        page.btn_file,
        page.btn_finder,
        page.btn_settings,
    ]

    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_183000", notes=43, duration=24.8)
    for width, expected_type in ((900, ColumnView), (1280, SpreadView)):
        page.resize(width, 780)
        page._refresh_archive()
        _settle_page(page)
        view = page.active_view
        assert isinstance(view, expected_type)
        assert view.rows[0].isVisible()
        assert all(row.isHidden() for row in view.rows[1:])
        assert _tab_stops(page) == [
            view.btn_live,
            view.btn_file,
            view.btn_finder,
            view.lead_row,
            view.rows[0],
            view.btn_settings,
        ]

    _write_reference_six(coh.LIVE_TAKES_DIR)
    for width, expected_type in ((900, ColumnView), (1280, SpreadView)):
        page.resize(width, 780)
        page._refresh_archive()
        _settle_page(page)
        view = page.active_view
        assert isinstance(view, expected_type)
        expected = [
            view.btn_live,
            view.btn_file,
            view.btn_finder,
            view.lead_row,
            *view.rows,
            view.btn_settings,
        ]
        assert _tab_stops(page) == expected
        assert view.week_block not in expected
        assert view.privacy not in expected


def test_language_and_theme_rewrite_both_arrangements(page, qapp):
    """Both arrangements already hold English; a theme switch redraws ink."""
    view = _show_six(page, 1280)
    assert isinstance(view, SpreadView)
    original_theme = widgets.current_theme()
    original_language = i18n.get_language()
    try:
        set_language("en")
        page.retranslate()
        assert page.title.text() == tr("ui home title")
        assert page.subtitle.text() == tr("ui app subtitle")
        assert page.btn_live.text() == tr("ui sing live")
        assert page.btn_file.text() == tr("ui open file")
        assert page.btn_finder.text() == tr("ui finder button")
        assert page.hint.text() == tr("ui drop hint")
        assert page.btn_settings.text() == tr("ui settings button")
        assert page.privacy.text() == tr("ui home privacy")
        assert view.latest_title.text() == tr("ui latest take")
        assert view.recent_title.text() == tr("ui recent takes")
        assert view.lead_row.when.text() == "27 Oct 18:44"
        assert view.lead_row.facts.text() == "27 notes · 12.3 s · 144 BPM"
        assert view.week_block.title.text() == tr("ui week latest")
        assert view.week_block.figures.text() == "3 takes · 101 notes · 1 min 02"
        assert view.week_block.range.text() == "26 Oct – 1 Nov"

        spread_preview = view.lead_row.preview
        qapp.processEvents()
        spread_dark = spread_preview.grab().toImage()
        widgets.set_theme("light")
        page.refresh_theme()
        qapp.processEvents()
        assert spread_preview.grab().toImage() != spread_dark
        assert widgets.PLATE in view.btn_live.styleSheet()
        for button in view.findChildren(QPushButton):
            if button is not view.btn_live:
                assert widgets.PLATE not in button.styleSheet()
        assert widgets.PLATE not in view.title.styleSheet()
        assert widgets.PLATE not in view.week_block.title.styleSheet()

        page.resize(900, 780)
        _settle_page(page)
        column = page.active_view
        assert isinstance(column, ColumnView)
        assert column.recent_title.text() == tr("ui recent takes")
        assert column.lead_row.when.text() == "27 Oct 18:44"
        assert column.lead_row.facts.text() == "27 notes · 12.3 s · 144 BPM"
        assert column.week_block.figures.text() == "3 takes · 101 notes · 1 min 02"
        assert column.week_block.range.text() == "26 Oct – 1 Nov"

        preview = column.lead_row.preview
        qapp.processEvents()
        light_image = preview.grab().toImage()
        widgets.set_theme("dark")
        page.refresh_theme()
        qapp.processEvents()
        assert preview.grab().toImage() != light_image
        assert widgets.PLATE in column.btn_live.styleSheet()
        for button in column.findChildren(QPushButton):
            if button is not column.btn_live:
                assert widgets.PLATE not in button.styleSheet()
        assert widgets.PLATE not in column.title.styleSheet()
        assert widgets.PLATE not in column.week_block.title.styleSheet()
    finally:
        set_language(original_language)
        widgets.set_theme(original_theme)
        page.retranslate()
        page.refresh_theme()
        qapp.processEvents()


def test_resize_switches_arrangement_without_reading_archive_or_leaking_focus(
    page, monkeypatch, qapp
):
    """Resize changes the arrangement and moves hidden focus, never the archive."""
    _write_reference_six(coh.LIVE_TAKES_DIR)
    real_archive = takes.home_archive
    calls: list[tuple[tuple, dict]] = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real_archive(*args, **kwargs)

    monkeypatch.setattr(takes, "home_archive", spy)
    page.resize(1280, 780)
    page._refresh_archive()
    _settle_page(page)
    assert len(calls) == 1
    assert isinstance(page.active_view, SpreadView)
    for width, expected in (
        (1167, ColumnView),
        (1168, SpreadView),
        (900, ColumnView),
        (1280, SpreadView),
        (1167, ColumnView),
        (1168, SpreadView),
    ):
        page.resize(width, 780)
        _settle_page(page)
        assert isinstance(page.active_view, expected)
        assert isinstance(page._stack.currentWidget(), expected)
        assert page.scroll_area.horizontalScrollBar().maximum() == 0
        assert len(calls) == 1

    page.resize(1280, 780)
    _settle_page(page)
    spread = page.active_view
    assert isinstance(spread, SpreadView)
    assert spread.lead_row.variant == "preview"
    assert spread.lead_row.preview.height() == PREVIEW_HEIGHT == 140
    page.resize(900, 780)
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    assert column.lead_row.variant == "lead"
    assert (
        column.lead_row.preview.width(),
        column.lead_row.preview.height(),
    ) == LEAD_MINI == (136, 44)

    page.resize(1280, 780)
    _settle_page(page)
    spread = page.active_view
    page.activateWindow()
    spread.lead_row.setFocus()
    qapp.processEvents()
    assert spread.lead_row.hasFocus()
    page.resize(900, 780)
    _settle_page(page)
    column = page.active_view
    assert isinstance(column, ColumnView)
    assert not spread.isVisible()
    assert page.focusWidget() is column.btn_live
    assert column.btn_live.hasFocus()
    assert _tab_stops(page) == [
        column.btn_live,
        column.btn_file,
        column.btn_finder,
        column.lead_row,
        *column.rows,
        column.btn_settings,
    ]

    page.activateWindow()
    column.lead_row.setFocus()
    qapp.processEvents()
    assert column.lead_row.hasFocus()
    page.resize(1280, 780)
    _settle_page(page)
    spread = page.active_view
    assert isinstance(spread, SpreadView)
    assert not column.isVisible()
    assert page.focusWidget() is spread.btn_live
    assert spread.btn_live.hasFocus()
    assert _tab_stops(page) == [
        spread.btn_live,
        spread.btn_file,
        spread.btn_finder,
        spread.lead_row,
        *spread.rows,
        spread.btn_settings,
    ]
    assert len(calls) == 1


def test_show_rereads_archive_and_start_page_stays_single_at_wide(
    page, monkeypatch, qapp, tmp_path
):
    """An empty archive is Start at any width; showing rereads exactly once."""
    page.resize(1280, 780)
    _settle_page(page)
    start = page.active_view
    assert isinstance(start, StartView)
    assert start.take_rows == []
    assert not hasattr(start, "week_block")
    assert start.findChildren(WeekBlock) == []
    assert page._measure.width() == 640
    assert page.scroll_area.verticalScrollBar().maximum() == 0

    real_archive = takes.home_archive
    calls: list[int] = []

    def spy(*args, **kwargs):
        calls.append(1)
        return real_archive(*args, **kwargs)

    monkeypatch.setattr(takes, "home_archive", spy)
    page.hide()
    qapp.processEvents()
    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    page.show()
    qapp.processEvents()
    _settle_page(page)
    assert len(calls) == 1
    view = page.active_view
    assert isinstance(view, SpreadView)
    assert view.lead_row.isVisible()
    assert view.week_block.isVisible()
    assert view.week_block.rule is not None
    assert view.week_block.rule.isVisible()

    page.hide()
    qapp.processEvents()
    page.show()
    qapp.processEvents()
    _settle_page(page)
    assert len(calls) == 2

    empty_root = tmp_path / "empty_after_takes"
    empty_root.mkdir()
    monkeypatch.setattr(takes, "LIVE_TAKES_DIR", empty_root)
    page.hide()
    qapp.processEvents()
    page.show()
    qapp.processEvents()
    _settle_page(page)
    assert len(calls) == 3
    empty_start = page.active_view
    assert isinstance(empty_start, StartView)
    assert empty_start.findChildren(WeekBlock) == []
    assert page._measure.width() == 640
    assert page.scroll_area.verticalScrollBar().maximum() == 0


def test_archive_reread_with_same_view_updates_content_height(page):
    """More takes in the same arrangement grow the scroll content."""
    _write_report(coh.LIVE_TAKES_DIR, "live_20261027_184400", notes=27, duration=12.3)
    page.resize(900, 560)
    page._refresh_archive()
    _settle_page(page)
    view = page.active_view
    assert isinstance(view, ColumnView)
    assert all(row.isHidden() for row in view.rows)
    content = page.scroll_area.widget()
    before_height = content.height()
    before_scroll = page.scroll_area.verticalScrollBar().maximum()

    _write_reference_six(coh.LIVE_TAKES_DIR)
    page._refresh_archive()
    _settle_page(page)
    assert page.active_view is view
    assert all(row.isVisible() for row in view.rows)
    assert content.height() > before_height
    assert page.scroll_area.verticalScrollBar().maximum() > before_scroll


@pytest.mark.parametrize("width", [320, 360, 400, 480, 640, 900, 1167, 1168, 1280])
@pytest.mark.parametrize("language", ["fr", "en"])
def test_home_never_overflows_at_any_width_in_both_languages(page, width, language):
    """Every visible control stays inside the surface at all widths."""
    _write_reference_six(
        coh.LIVE_TAKES_DIR,
        notes=127,
        duration=123.4,
        bpm=144.0,
    )
    set_language(language)
    page.retranslate()
    height = 560 if width == 900 else 780
    page.resize(width, height)
    page._refresh_archive()
    _settle_page(page)
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    view = page.active_view
    expected_type = SpreadView if width >= SPREAD_MIN_WIDTH else ColumnView
    assert isinstance(view, expected_type)
    wanted = SPREAD_MEASURE if isinstance(view, SpreadView) else ACTION_COLUMN_MAX
    viewport = page.scroll_area.viewport()
    assert page._measure.width() == min(wanted, viewport.width() - 2 * PAGE_MARGIN)
    surface = page.scroll_area.widget()
    checked = [
        view.btn_live,
        view.btn_file,
        view.btn_finder,
        view.hint,
        view.btn_settings,
        view.privacy,
    ]
    assert view.privacy.isVisible()
    checked.extend(
        [
            view.week_block,
            view.week_block.title,
            view.week_block.figures,
            view.week_block.range,
        ]
    )
    for row in view.take_rows:
        if not row.isVisible():
            continue
        checked.append(row)
        assert row.width() <= view.width()
        assert row.when.wordWrap() and row.facts.wordWrap()
        assert row.when.minimumWidth() == 0
        assert row.facts.minimumWidth() == 0
        assert row.when.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
        assert row.facts.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
        for label in (row.when, row.facts):
            position = label.mapTo(row, QPoint(0, 0))
            assert position.x() >= 0
            assert position.x() + label.width() <= row.width()
        facts_right = row.facts.mapTo(row, QPoint(0, 0)).x() + row.facts.width()
        word_left = row.word.mapTo(row, QPoint(0, 0)).x()
        assert facts_right <= word_left
    for widget in checked:
        assert widget.isVisible()
        position = widget.mapTo(surface, QPoint(0, 0))
        assert position.x() >= 0, (language, width, type(widget).__name__, position.x())
        assert position.x() + widget.width() <= surface.width(), (
            language,
            width,
            type(widget).__name__,
            position.x() + widget.width(),
            surface.width(),
        )
    if width == 900:
        assert page.scroll_area.verticalScrollBar().maximum() > 0
        assert view.findChildren(QAbstractScrollArea) == []
    if isinstance(view, SpreadView):
        assert view.left_column.findChildren(QAbstractScrollArea) == []
        assert view.right_column.findChildren(QAbstractScrollArea) == []
    set_language("fr")


def test_rows_are_not_actionable_without_an_open_callback(qapp, tmp_path, monkeypatch):
    """A page with no open callback keeps its rows as plain facts."""
    from v2m.gui.home_page import HomePage

    root = tmp_path / "home_without_open"
    root.mkdir()
    monkeypatch.setattr(takes, "LIVE_TAKES_DIR", root)
    monkeypatch.setattr(coh, "LIVE_TAKES_DIR", root)
    _write_report(root, "live_20261027_184400", notes=27, duration=12.3)
    home = HomePage(
        open_file=lambda: None,
        start_live=lambda: None,
        open_finder=lambda: None,
        toggle_language=lambda: None,
        snapshot_factory=_snapshot,
        show_status=lambda *_: None,
    )
    try:
        home.resize(1280, 780)
        home.show()
        qapp.processEvents()
        _settle_page(home)
        view = home.active_view
        assert isinstance(view, SpreadView)
        row = view.lead_row
        assert not row.isEnabled()
        assert row.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert row.word.isHidden()
        assert row.accessibleName() == ""
        assert row.toolTip() == ""
        QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().center())
        QTest.keyClick(row, Qt.Key.Key_Return)
        QTest.keyClick(row, Qt.Key.Key_Space)
        qapp.processEvents()
        assert row.isVisible()
    finally:
        home.settings_dialog.close()
        home.close()


def test_the_settings_link_opens_the_dialog_without_leaving_the_home(page):
    assert page.settings_dialog.isHidden()
    page.btn_settings.click()
    QApplication.processEvents()
    assert page.settings_dialog.isVisible()
    assert not page.settings_dialog.isModal()
    assert page.isVisible()


def test_the_settings_and_diagnostics_live_in_the_dialog(page):
    """The page's scroll surface must not contain the settings widgets."""
    surface = page.scroll_area.widget()
    for widget in (
        page.theme_selector,
        page.input_device,
        page.calibration_card,
        page.coherence_text,
        page.health_plot,
    ):
        assert widget.window() is page.settings_dialog
        assert not surface.isAncestorOf(widget), f"{widget} is still on the home surface"


def test_the_dialog_controls_do_not_overlap(page):
    from PyQt6.QtCore import QRect

    page.btn_settings.click()
    page.settings_dialog.resize(720, 640)
    QApplication.processEvents()
    dialog = page.settings_dialog
    assert dialog.scroll_area.horizontalScrollBar().maximum() == 0, (
        "the dialog must not scroll sideways at its default width"
    )
    dialog.resize(640, 640)
    QApplication.processEvents()
    assert dialog.scroll_area.horizontalScrollBar().maximum() == 0, (
        "the dialog must not scroll sideways at its floor"
    )
    controls = [
        page.btn_lang,
        page.theme_selector,
        page.btn_coherence,
        page.btn_calibrate,
        page.input_device,
        dialog.btn_close,
    ]
    rects = [
        QRect(widget.mapTo(dialog, QPoint(0, 0)), widget.size()) for widget in controls
    ]
    for index, rect in enumerate(rects):
        assert dialog.rect().contains(rect), f"control {index} escapes the dialog: {rect}"
        for other in rects[index + 1 :]:
            assert not rect.intersects(other), (
                f"dialog controls {rect} and {other} overlap"
            )


@pytest.mark.parametrize("language", ["fr", "en"])
def test_home_invitation_and_next_microphone_retranslate(page, language):
    set_language(language)
    page.set_input_device_status("Studio mic", fell_back=True)
    page.retranslate()
    assert page.title.text() == tr("ui home title")
    assert page.subtitle.text() == tr("ui app subtitle")
    assert page.btn_settings.text() == tr("ui settings button")
    assert page.input_device_status.text() == tr("ui input device fallback next").format(
        device="Studio mic"
    )
    assert page.input_device.accessibleName() == tr("ui home microphone")
    assert page.calibration_card.isHidden()
    assert page.coherence_text.isHidden()
    set_language("fr")
    page.retranslate()


def test_the_home_names_driver_effects_for_the_next_capture(page, driver_note):
    page.btn_settings.click()
    QApplication.processEvents()
    driver_note.value = "Le pilote Windows publie une chaîne d'effets pour ce micro"
    page.set_input_device_status("Microphone (RODE NT-USB)")
    assert page.input_device_note.isVisible()
    assert page.input_device_note.text() == driver_note.value

    driver_note.value = None
    page.set_input_device_status("Microphone (Camo)")
    assert not page.input_device_note.isVisible()


def test_home_actions_keep_their_own_navigation_callbacks(page):
    assert _NAV_CALLS == []
    for button in (page.btn_live, page.btn_file, page.btn_finder):
        button.click()
    assert _NAV_CALLS == ["live", "file", "finder"]


def test_the_window_hands_the_open_word_its_analysis(qapp, tmp_path, monkeypatch):
    """The page's TakeRow callback must use the window's file-analysis entry."""
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    try:
        assert win.page_home._open_take == win.start_analysis
    finally:
        win.close()

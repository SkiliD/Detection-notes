"""The home page is a MASTHEAD, not a form.

The page holds one bounded measure, centred in the window, whose type runs
flush left: a heavy rule, the headline, the deck, then a hairline and the
actions. The primary take-off spans the measure and the two secondary ones
share a row under it (a column once their translated labels no longer fit).
Language, appearance and follow-ups share the quiet footer below the actions,
so settings read as secondary controls.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from v2m.core import coherence as coh
from v2m.core.i18n import set_language
from v2m.gui import main_window, widgets
from v2m.gui.home_page import (
    ACTION_COLUMN_MAX,
    PAGE_MARGIN,
    QUIET_BUTTON_PADDING,
    SETTINGS_TO_FIELD_GAP,
    action_pair_fits,
    quiet_footer_fits,
)

FIXED_ADVANCE = 200
FIXED_THEME_WIDTH = 80


@pytest.fixture
def fixed_home_metrics(page, monkeypatch):
    """Pin the measurements the Qt layout reads; the rules are tested directly."""
    from PyQt6.QtCore import QSize

    from v2m.gui import home_page

    class FixedMetrics:
        def __init__(self, _font):
            pass

        def horizontalAdvance(self, _text):
            return FIXED_ADVANCE

    monkeypatch.setattr(home_page, "QFontMetrics", FixedMetrics)
    monkeypatch.setattr(
        page.theme_selector,
        "sizeHint",
        lambda: QSize(FIXED_THEME_WIDTH, 32),
    )


def _settle_page(page) -> None:
    """Run the footer's own reflow until the measured layout is stable."""
    from PyQt6.QtWidgets import QApplication

    for _ in range(4):
        page._arrange_footer()
        page.scroll_area.widget().layout().activate()
        page.scroll_area.widget().adjustSize()
        page.scroll_area.updateGeometry()
        QApplication.processEvents()


def _apply_action_pair(page, paired: bool) -> None:
    """Apply one branch of the pair layout, independent of font metrics."""
    from PyQt6.QtWidgets import QApplication

    page._set_action_pair(paired)
    page._measure.layout().activate()
    QApplication.processEvents()


@pytest.fixture
def driver_note():
    """What the OS reports for the next capture; a test sets `value`."""

    class _Note:
        value: str | None = None

        def __call__(self, name: str) -> str | None:
            return self.value

    return _Note()


@pytest.fixture
def page(qapp, tmp_path, monkeypatch, driver_note):
    from v2m.gui.home_page import HomePage

    monkeypatch.setattr(main_window, "THEME_FILE", tmp_path / "theme")
    widgets.set_theme("dark")
    qapp.setStyleSheet(widgets.theme_stylesheet())

    home = HomePage(
        open_file=lambda: None,
        start_live=lambda: None,
        open_finder=lambda: None,
        toggle_language=lambda: None,
        snapshot_factory=lambda: coh.EvidenceSnapshot(
            root=coh.LIVE_TAKES_DIR,
            takes=[],
            sessions=[],
            days=[],
            practice_windows=[],
            health_weeks=[],
            regression=None,
            journal={},
        ),
        show_status=lambda *_: None,
        driver_note=driver_note,
    )
    set_language("fr")
    home.retranslate()  # labels size the buttons; an empty button collapses
    home.resize(1280, 780)
    home.show()
    for _ in range(3):
        qapp.processEvents()
    yield home
    home.close()
    set_language("fr")
    widgets.set_theme("dark")


def test_the_home_names_driver_effects_for_the_next_capture(page, driver_note):
    """A capture the driver may process is named under the chosen endpoint."""
    driver_note.value = "Le pilote Windows publie une chaîne d'effets pour ce micro"
    page.set_input_device_status("Microphone (RODE NT-USB)")
    assert page.input_device_note.isVisible()
    assert page.input_device_note.text() == driver_note.value

    # an endpoint nobody reported, or one the OS cannot identify: no note
    driver_note.value = None
    page.set_input_device_status("Microphone (Camo)")
    assert not page.input_device_note.isVisible()


def test_singing_is_the_first_primary_action(page):
    from v2m.gui.widgets import action_button_style

    _settle_page(page)
    _apply_action_pair(page, paired=True)
    # the primary action and the pair live in different hosts: compare page
    # coordinates, never each button's local y
    live_top = page.btn_live.mapTo(page, page.btn_live.rect().topLeft()).y()
    file_top = page.btn_file.mapTo(page, page.btn_file.rect().topLeft()).y()
    finder_top = page.btn_finder.mapTo(page, page.btn_finder.rect().topLeft()).y()
    assert live_top < file_top
    # the two secondary take-offs share one row, file before finder
    assert file_top == finder_top
    assert page.btn_file.x() < page.btn_finder.x()
    assert page.btn_live.styleSheet() == action_button_style(primary=True)
    assert page.btn_file.styleSheet() == action_button_style(primary=False)
    assert page.btn_live.nextInFocusChain() is page.btn_file
    assert page.btn_file.nextInFocusChain() is page.btn_finder


@pytest.mark.parametrize("language", ["fr", "en"])
def test_home_invitation_and_next_microphone_retranslate(page, language):
    from v2m.core.i18n import set_language, tr

    set_language(language)
    page.set_input_device_status("Studio mic", fell_back=True)
    page.retranslate()
    assert page.title.text() == tr("ui home title")
    assert page.subtitle.text() == tr("ui app subtitle")
    assert page.input_device_status.text() == tr("ui input device fallback next").format(
        device="Studio mic"
    )
    assert page.input_device.accessibleName() == tr("ui home microphone")
    assert page.calibration_card.isHidden()
    assert page.coherence_text.isHidden()
    set_language("fr")
    page.retranslate()


def test_home_actions_keep_their_own_navigation_callbacks(page):
    from v2m.gui.home_page import HomePage

    calls = []
    home = HomePage(
        open_file=lambda: calls.append("file"),
        start_live=lambda: calls.append("live"),
        open_finder=lambda: calls.append("finder"),
        toggle_language=lambda: None,
        snapshot_factory=page._snapshot_factory,
        show_status=lambda *_: None,
    )
    try:
        assert calls == []
        for button in (home.btn_live, home.btn_file, home.btn_finder):
            button.click()
        assert calls == ["live", "file", "finder"]
    finally:
        home.close()


def test_the_home_is_a_masthead_with_one_left_edge(page):
    """Heavy rule, headline, deck, hairline, actions.

    A page has ONE left edge: centering each block on its own axis is what
    made the screen read as a stack of panels.
    """
    from PyQt6.QtCore import Qt

    measure_left = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    for label in (page.title, page.subtitle):
        assert bool(label.alignment() & Qt.AlignmentFlag.AlignLeft), "flush left"
        assert label.mapTo(page, label.rect().topLeft()).x() == measure_left
    title_top = page.title.mapTo(page, page.title.rect().topLeft()).y()
    deck_bottom = page.subtitle.mapTo(page, page.subtitle.rect().bottomLeft()).y()
    deck_rule = page._deck_rule.mapTo(page, page._deck_rule.rect().bottomLeft()).y()
    assert page._masthead_rule.mapTo(page, page._masthead_rule.rect().topLeft()).y() < (
        title_top
    )
    assert deck_bottom <= deck_rule <= page.btn_live.mapTo(
        page, page.btn_live.rect().topLeft()
    ).y()
    # the top rule carries weight, the separator stays a hairline
    assert page._masthead_rule.height() > page._deck_rule.height()


def test_the_primary_action_spans_the_measure_and_the_pair_splits_it(page):
    """One measure: the primary plate spans it, the pair halves it."""
    _settle_page(page)
    _apply_action_pair(page, paired=True)
    width = page._measure.width()
    assert 0 < width <= ACTION_COLUMN_MAX, f"measure {width} escapes the column"
    assert page.btn_live.width() == width
    assert page.btn_file.width() == page.btn_finder.width()
    assert abs(page.btn_file.width() + page.btn_finder.width() + 12 - width) <= 2
    # coordinates live in the button's local space: map to the page
    left = page.btn_live.mapTo(page, page.btn_live.rect().topLeft()).x()
    right = left + page.btn_live.width()
    assert left > 0 and right < page.width(), "the column must not touch the edges"
    # centered: equal margins on both sides (2 px of rounding tolerance)
    assert abs(left - (page.width() - right)) <= 2


def test_the_secondary_pair_fits_exactly_at_its_measured_width():
    """One pixel less than the two labels and the gap turns the pair into a column."""
    widths = [100, 120]
    assert action_pair_fits(232, widths, 12)
    assert not action_pair_fits(231, widths, 12)


def test_the_quiet_footer_fits_exactly_at_its_measured_width():
    """One pixel less than the buttons, selector and gaps stacks the footer."""
    widths = [100, 120, 90]
    assert quiet_footer_fits(436, widths, 90, 12)
    assert not quiet_footer_fits(435, widths, 90, 12)


def test_the_secondary_pair_applies_column_and_row_layouts(page):
    """The chosen branch becomes a column, then one shared line."""
    _apply_action_pair(page, paired=False)
    assert not page._actions_paired
    assert page.btn_file.mapTo(page, page.btn_file.rect().topLeft()).y() < (
        page.btn_finder.mapTo(page, page.btn_finder.rect().topLeft()).y()
    )
    assert page.btn_file.width() == page._measure.width()
    assert page.btn_finder.width() == page._measure.width()

    _apply_action_pair(page, paired=True)
    assert page._actions_paired
    assert page.btn_file.y() == page.btn_finder.y()


def test_the_quiet_controls_share_one_footer_row(page, fixed_home_metrics):
    """Language and follow-ups form one row, on the headline's left edge."""
    _settle_page(page)
    buttons = (page.btn_lang, page.btn_coherence, page.btn_calibrate)
    widths = [FIXED_ADVANCE + QUIET_BUTTON_PADDING] * len(buttons)
    available = page.scroll_area.viewport().width() - 2 * PAGE_MARGIN
    assert quiet_footer_fits(
        available,
        widths,
        FIXED_THEME_WIDTH,
        page._footer.spacing(),
    )
    assert {button.styleSheet() for button in buttons} == {widgets.quiet_button_style()}
    assert len({button.y() for button in buttons}) == 1
    assert [button.minimumWidth() for button in buttons] == widths
    assert [button.maximumWidth() for button in buttons] == widths
    assert page._footer_row.width() == sum(widths) + FIXED_THEME_WIDTH + 3 * page._footer.spacing()
    assert all(button.height() < page.btn_file.height() for button in buttons)
    left = buttons[0].mapTo(page, buttons[0].rect().topLeft()).x()
    measure_left = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    assert abs(left - measure_left) <= 2, "the strip starts on the column's edge"


def test_the_footer_row_sits_below_the_action_column(page):
    """Order: actions first, follow-ups after — never interleaved."""
    bottom = page.btn_finder.mapTo(page, page.btn_finder.rect().bottomLeft()).y()
    footer_top = page.btn_lang.mapTo(page, page.btn_lang.rect().topLeft()).y()
    assert footer_top >= bottom - 2


@pytest.mark.parametrize("width", [900, 1280])
def test_the_settings_strip_leaves_a_real_gap_before_the_microphone(page, width):
    """The settings strip and the microphone field are separate sections."""
    page.resize(width, 780)
    _settle_page(page)
    footer_bottom = page._footer_row.mapTo(
        page, page._footer_row.rect().bottomLeft()
    ).y()
    field_top = page.input_device.mapTo(page, page.input_device.rect().topLeft()).y()
    gap = field_top - footer_bottom - 1
    assert SETTINGS_TO_FIELD_GAP <= gap <= SETTINGS_TO_FIELD_GAP + 2, (
        f"the settings strip is only {gap}px above the microphone field"
    )


@pytest.mark.parametrize("width", [320, 900, 1024, 1280])
def test_the_footer_controls_never_overlap_or_leave_their_band(page, width):
    """A one-row strip may be wider than the measure, never wider than the page."""
    from PyQt6.QtCore import QPoint, QRect

    page.resize(width, 780)
    _settle_page(page)
    band = QRect(page._footer_row.mapTo(page, QPoint(0, 0)), page._footer_row.size())
    controls = [
        page.btn_lang,
        page.theme_selector,
        page.btn_coherence,
        page.btn_calibrate,
    ]
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    assert 0 <= band.left() and band.right() < page.width()
    rects = [QRect(widget.mapTo(page, QPoint(0, 0)), widget.size()) for widget in controls]
    for index, rect in enumerate(rects):
        assert band.contains(rect), f"control {index} escapes the settings band: {rect} vs {band}"
        for other in rects[index + 1 :]:
            assert not rect.intersects(other), (
                f"footer controls {rect} and {other} overlap at {width}px"
            )


@pytest.mark.parametrize("width", [900, 1280])
def test_the_settings_band_settles_without_a_manual_reflow(page, width):
    """A resize or the first show places the band; tests must not reflow it."""
    from PyQt6.QtWidgets import QApplication

    page.resize(width, 780)
    QApplication.processEvents()
    row_x = page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x()
    measure_x = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    assert abs(row_x - measure_x) <= 2, (width, row_x, measure_x)
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    assert page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x() >= 0
    assert page.theme_selector.width() <= page.theme_selector.sizeHint().width() + 1


def test_the_band_settles_at_the_window_floor_without_a_manual_reflow(page):
    """The 560 px floor loses a scrollbar; the band must see its viewport."""
    from PyQt6.QtWidgets import QApplication, QBoxLayout

    for width, height, direction in (
        (900, 560, QBoxLayout.Direction.TopToBottom),
        (1140, 560, QBoxLayout.Direction.LeftToRight),
    ):
        page.resize(width, height)
        for _ in range(2):
            QApplication.processEvents()
        row_x = page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x()
        measure_x = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
        assert abs(row_x - measure_x) <= 2, (width, height, row_x, measure_x)
        assert page._footer.direction() == direction, (width, height)
        assert page.scroll_area.horizontalScrollBar().maximum() == 0
        if direction == QBoxLayout.Direction.LeftToRight:
            assert page._footer_row.width() > ACTION_COLUMN_MAX
        else:
            assert page._footer_row.width() == page._measure.width()


def test_the_band_follows_a_narrow_then_wide_resize(page):
    """The 320 -> 1280 path must not leave the band at the old width."""
    from PyQt6.QtWidgets import QApplication

    page.resize(320, 780)
    QApplication.processEvents()
    assert page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x() == (
        page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    )
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    page.resize(1280, 780)
    QApplication.processEvents()
    row_x = page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x()
    measure_x = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    assert abs(row_x - measure_x) <= 2, (row_x, measure_x)
    assert page._footer_row.width() > ACTION_COLUMN_MAX
    assert page.scroll_area.horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize("width", [900, 1280])
def test_the_theme_selector_keeps_its_natural_width(page, width):
    """A stretched combo leaves its chevron detached from the field."""
    page.resize(width, 780)
    _settle_page(page)
    selector = page.theme_selector
    natural = selector.sizeHint().width()
    assert selector.width() <= natural + 1, (
        f"the theme selector stretches from {natural}px to {selector.width()}px"
    )
    assert selector.width() < page._footer_row.width(), (
        "the selector absorbed the footer row instead of keeping its field width"
    )


@pytest.mark.parametrize("language", ["fr", "en"])
@pytest.mark.parametrize("width", [320, 360, 400, 480, 640, 800, 1024])
def test_home_controls_fit_on_narrow_and_laptop_windows(
    page, language, width, fixed_home_metrics
):
    """Translated controls fit without overflow and keep the footer compact."""
    from PyQt6.QtWidgets import QBoxLayout

    set_language(language)
    page.retranslate()
    page.resize(width, 700)
    _settle_page(page)
    assert page.scroll_area.horizontalScrollBar().maximum() == 0
    # one row while the labels fit; the strip spans at least the measure and
    # grows past it when a one-row footer needs the width
    available = page.scroll_area.viewport().width() - 2 * PAGE_MARGIN
    measure = min(ACTION_COLUMN_MAX, available)
    assert measure <= page._footer_row.width() <= available
    quiet_widths = [FIXED_ADVANCE + QUIET_BUTTON_PADDING] * 3
    required = sum(quiet_widths) + FIXED_THEME_WIDTH + 3 * page._footer.spacing()
    measure_left = PAGE_MARGIN + max(0, (available - measure) // 2)
    row_fits_page = measure_left + required <= page.width()
    expected_direction = (
        QBoxLayout.Direction.LeftToRight
        if quiet_footer_fits(
            available,
            quiet_widths,
            FIXED_THEME_WIDTH,
            page._footer.spacing(),
        )
        and row_fits_page
        else QBoxLayout.Direction.TopToBottom
    )
    assert page._footer.direction() == expected_direction, (
        language,
        width,
        available,
        quiet_widths,
    )
    footer_left = page._footer_row.mapTo(page, page._footer_row.rect().topLeft()).x()
    measure_left = page._measure.mapTo(page, page._measure.rect().topLeft()).x()
    assert abs(footer_left - measure_left) <= 2
    for widget in (
        page._actions_host,
        page.btn_live,
        page.btn_file,
        page.btn_finder,
        page._footer_row,
        page.btn_lang,
        page.btn_coherence,
        page.btn_calibrate,
        page.input_device,
        page.input_device_status,
    ):
        rect = widget.rect()
        top_left = widget.mapTo(page, rect.topLeft())
        assert top_left.x() >= 0, (language, width, widget, top_left.x())
        assert top_left.x() + rect.width() <= page.width(), (
            language,
            width,
            widget,
            top_left.x(),
            rect.width(),
        )
    assert page.input_device.width() > 0
    assert page.input_device_status.wordWrap()
    assert page.input_device_status.maximumWidth() <= width

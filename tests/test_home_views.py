"""Tests for the home views: the painted preview, rows, week and arrangements."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QEnterEvent, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel, QPushButton, QSizePolicy, QWidget

from v2m.core import i18n, takes
from v2m.core.i18n import set_language, tr
from v2m.gui import widgets
from v2m.gui.home_views import (
    COMPACT_MINI,
    LEAD_MINI,
    PREVIEW_HEIGHT,
    PRIVACY_MAX_WIDTH,
    ROW_PADDING,
    SPREAD_MEASURE,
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
from v2m.gui.take_preview import TakePreview


def _painted_pixels(image: QImage) -> list[tuple[int, int, QColor]]:
    """Every pixel that carries ink, as (x, y, colour)."""
    pixels: list[tuple[int, int, QColor]] = []
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if color.alpha() > 0:
                pixels.append((x, y, color))
    return pixels


def _assert_fully_transparent(image: QImage) -> None:
    assert not image.isNull()
    for y in range(image.height()):
        for x in range(image.width()):
            alpha = image.pixelColor(x, y).alpha()
            assert alpha == 0, f"unexpected painted pixel at ({x}, {y}): alpha {alpha}"


def _mean_y(pixels: list[tuple[int, int, QColor]]) -> float:
    return sum(y for _, y, _ in pixels) / len(pixels)


def _has_opaque_colour(
    pixels: list[tuple[int, int, QColor]], token: str
) -> bool:
    target = token.lower()
    return any(
        color.alpha() == 255 and color.name().lower() == target
        for _, _, color in pixels
    )


def _assert_no_copper(pixels: list[tuple[int, int, QColor]]) -> None:
    copper = {widgets.PLATE.lower(), widgets.ACCENT.lower()}
    found = {color.name().lower() for _, _, color in pixels} & copper
    assert not found, f"copper found in the preview: {sorted(found)}"


class _UpdateCounter(TakePreview):
    def __init__(self, mode: str, *, height: int) -> None:
        super().__init__(mode, height=height)  # type: ignore[arg-type]
        self.updates = 0

    def update(self) -> None:  # type: ignore[override]
        self.updates += 1
        super().update()


def test_take_preview_is_fixed_non_focusable_and_paints_nothing_without_points(qapp):
    lead = TakePreview("roll", width=136, height=44)
    compact = TakePreview("roll", width=72, height=28)
    contour = TakePreview("contour", height=140)
    for preview in (lead, compact, contour):
        assert preview.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert preview.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert preview.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert not preview.autoFillBackground()

    assert (lead.width(), lead.height()) == (136, 44)
    assert (lead.minimumWidth(), lead.maximumWidth()) == (136, 136)
    assert (lead.minimumHeight(), lead.maximumHeight()) == (44, 44)
    assert (compact.width(), compact.height()) == (72, 28)
    assert (compact.minimumWidth(), compact.maximumWidth()) == (72, 72)
    assert (compact.minimumHeight(), compact.maximumHeight()) == (28, 28)

    assert contour.minimumWidth() == 0
    assert contour.sizePolicy().horizontalPolicy() in (
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Ignored,
    )
    contour.resize(535, 140)
    assert (contour.width(), contour.height()) == (535, 140)
    contour.resize(400, 140)
    assert (contour.width(), contour.height()) == (400, 140)

    for preview in (lead, compact, contour):
        _assert_fully_transparent(preview.grab().toImage())


def test_contour_centres_points_on_time_and_draws_no_copper(qapp):
    preview = TakePreview("contour", height=140)
    preview.resize(535, 140)
    _assert_fully_transparent(preview.grab().toImage())

    preview.set_points(
        (takes.TakePoint(0.1, 0.3, 60), takes.TakePoint(0.7, 0.9, 72)),
        1.0,
    )
    pixels = _painted_pixels(preview.grab().toImage())
    assert pixels
    low_pixels = [pixel for pixel in pixels if pixel[0] < preview.width() / 2]
    high_pixels = [pixel for pixel in pixels if pixel[0] > preview.width() / 2]
    assert low_pixels and high_pixels
    assert _mean_y(high_pixels) < _mean_y(low_pixels)
    _assert_no_copper(pixels)

    single = TakePreview("contour", height=140)
    single.resize(535, 140)
    single.set_points((takes.TakePoint(0.2, 0.4, 64),), 1.0)
    single_pixels = _painted_pixels(single.grab().toImage())
    assert single_pixels
    mean_x = sum(x for x, _, _ in single_pixels) / len(single_pixels)
    assert abs(mean_x - 0.3 * single.width()) <= 2.0


def test_roll_bars_follow_note_pitch_and_duration(qapp):
    preview = TakePreview("roll", width=136, height=44)
    preview.set_points(
        (takes.TakePoint(0.1, 0.4, 60), takes.TakePoint(0.6, 0.9, 72)),
        1.0,
    )
    pixels = _painted_pixels(preview.grab().toImage())
    assert pixels
    low_pixels = [pixel for pixel in pixels if pixel[0] < preview.width() / 2]
    high_pixels = [pixel for pixel in pixels if pixel[0] > preview.width() / 2]
    assert low_pixels and high_pixels
    assert _mean_y(high_pixels) < _mean_y(low_pixels)
    _assert_no_copper(pixels)

    short = TakePreview("roll", width=136, height=44)
    short.set_points((takes.TakePoint(0.1, 0.3, 64),), 1.0)
    short_pixels = _painted_pixels(short.grab().toImage())
    long = TakePreview("roll", width=136, height=44)
    long.set_points((takes.TakePoint(0.1, 0.9, 64),), 1.0)
    long_pixels = _painted_pixels(long.grab().toImage())
    short_columns = {x for x, _, _ in short_pixels}
    long_columns = {x for x, _, _ in long_pixels}
    assert len(long_columns) > len(short_columns) * 2
    _assert_no_copper(short_pixels)
    _assert_no_copper(long_pixels)
    assert _has_opaque_colour(long_pixels, widgets.TEXT_DIM)

    text_preview = TakePreview("roll", width=136, height=44, ink=widgets.TEXT)
    text_preview.set_points((takes.TakePoint(0.1, 0.9, 64),), 1.0)
    text_pixels = _painted_pixels(text_preview.grab().toImage())
    assert _has_opaque_colour(text_pixels, widgets.TEXT)
    _assert_no_copper(text_pixels)


def test_preview_repaints_in_the_active_theme(qapp):
    original = widgets.current_theme()
    try:
        widgets.set_theme("dark")
        contour = _UpdateCounter("contour", height=140)
        contour.resize(535, 140)
        contour.set_points(
            (takes.TakePoint(0.1, 0.4, 60), takes.TakePoint(0.5, 0.9, 72)),
            1.0,
        )
        dark_pixels = _painted_pixels(contour.grab().toImage())
        assert dark_pixels
        dark_names = {color.name().lower() for _, _, color in dark_pixels}

        dim_preview = TakePreview("roll", width=136, height=44)
        dim_preview.set_points((takes.TakePoint(0.1, 0.9, 64),), 1.0)
        assert _has_opaque_colour(
            _painted_pixels(dim_preview.grab().toImage()), widgets.TEXT_DIM
        )
        text_preview = TakePreview(
            "roll", width=136, height=44, ink=widgets.TEXT
        )
        text_preview.set_points((takes.TakePoint(0.1, 0.9, 64),), 1.0)
        assert _has_opaque_colour(
            _painted_pixels(text_preview.grab().toImage()), widgets.TEXT
        )

        widgets.set_theme("light")
        updates_before = contour.updates
        contour.refresh_theme()
        assert contour.updates == updates_before + 1
        dim_preview.refresh_theme()
        text_preview.refresh_theme()

        light_pixels = _painted_pixels(contour.grab().toImage())
        assert light_pixels
        light_names = {color.name().lower() for _, _, color in light_pixels}
        assert light_names.isdisjoint(dark_names)
        assert _has_opaque_colour(
            _painted_pixels(dim_preview.grab().toImage()), widgets.TEXT_DIM
        )
        assert _has_opaque_colour(
            _painted_pixels(text_preview.grab().toImage()), widgets.TEXT
        )
    finally:
        widgets.set_theme(original)


@pytest.fixture
def take():
    """A take summary factory with a valid preview and kept audio."""

    def build(
        *,
        stem: str = "live_20261027_184400",
        moment: dt.datetime = dt.datetime(2026, 10, 27, 18, 44),
        notes: int = 27,
        duration: float = 12.3,
        audio: Path | None = Path("live_20261027_184400.wav"),
        bpm: float | None = 144.0,
        preview: tuple[takes.TakePoint, ...] = (
            takes.TakePoint(0.2, 0.8, 60),
            takes.TakePoint(2.0, 3.0, 64),
        ),
    ) -> takes.TakeSummary:
        return takes.TakeSummary(
            stem=stem,
            moment=moment,
            notes=notes,
            duration=duration,
            audio=audio,
            bpm=bpm,
            preview=preview,
        )

    return build


@pytest.fixture
def week():
    """A practice week factory matching the plan's reference values."""

    def build(**overrides) -> takes.WeekSummary:
        values = {
            "monday": dt.date(2026, 10, 26),
            "sunday": dt.date(2026, 11, 1),
            "takes": 3,
            "notes": 101,
            "seconds": 62.276,
        }
        values.update(overrides)
        return takes.WeekSummary(**values)

    return build


def _same_colour(a: QColor, b: QColor) -> bool:
    return a.alpha() == 255 and (a.red(), a.green(), a.blue()) == (
        b.red(),
        b.green(),
        b.blue(),
    )


def _count_colour(image: QImage, token: str) -> int:
    target = QColor(token)
    return sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if _same_colour(image.pixelColor(x, y), target)
    )


def _enter(row: QWidget) -> None:
    row.enterEvent(QEnterEvent(QPointF(4.0, 4.0), QPointF(4.0, 4.0), QPointF(4.0, 4.0)))


def _leave(row: QWidget) -> None:
    row.leaveEvent(QEvent(QEvent.Type.Leave))


def _settle_view(view: QWidget, width: int, height: int, qapp) -> None:
    view.resize(width, height)
    view.show()
    for _ in range(4):
        layout = view.layout()
        if layout is not None:
            layout.activate()
        qapp.processEvents()


def _archive_with_six(take, week) -> takes.HomeArchive:
    specs = (
        ("live_20261027_184400", dt.datetime(2026, 10, 27, 18, 44), 27, 12.3, 144.0),
        ("live_20261027_183000", dt.datetime(2026, 10, 27, 18, 30), 43, 24.8, 167.0),
        ("live_20261027_181300", dt.datetime(2026, 10, 27, 18, 13), 31, 25.176, 162.0),
        ("live_20261013_132700", dt.datetime(2026, 10, 13, 13, 27), 21, 12.2, 156.0),
        ("live_20261012_124400", dt.datetime(2026, 10, 12, 12, 44), 17, 11.2, 167.0),
        ("live_20261010_190700", dt.datetime(2026, 10, 10, 19, 7), 20, 12.1, 153.0),
    )
    rows = tuple(
        take(
            stem=stem,
            moment=moment,
            notes=notes,
            duration=duration,
            bpm=bpm,
            audio=Path(f"{stem}.wav"),
        )
        for stem, moment, notes, duration, bpm in specs
    )
    return takes.HomeArchive(takes=rows, week=week())


def test_take_row_is_one_flat_button_with_an_underlined_word(qapp, take):
    sample = take()
    for variant in ("preview", "lead", "compact"):
        row = TakeRow(variant, on_open=lambda _take: None)
        row.set_take(sample)
        row.resize(535 if variant == "preview" else 360, 400 if variant == "preview" else 80)
        row.show()
        qapp.processEvents()
        layout = row.layout()
        assert layout is not None
        layout.activate()
        try:
            assert isinstance(row, QPushButton)
            assert row.variant == variant
            assert row.focusPolicy() == Qt.FocusPolicy.StrongFocus
            assert row.sizePolicy().horizontalPolicy() in (
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Ignored,
            )
            assert row.minimumWidth() == 0
            assert row.minimumHeight() >= 24
            assert row.sizeHint().height() >= 24
            assert row.height() >= 24
            assert row.width() >= 24
            assert isinstance(row.word, QLabel)
            assert row.word.text() == tr("ui open take")
            assert row.word.font().underline()
            assert widgets.TEXT_DIM.lower() in row.word.styleSheet().lower()
            assert row.findChildren(QPushButton) == []
            assert row.text_column.sizePolicy().horizontalPolicy() in (
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Ignored,
            )
            assert row.text_column.minimumWidth() == 0
            for label in (row.when, row.facts):
                assert label.wordWrap()
                assert label.minimumWidth() == 0
                assert label.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
            children = row.findChildren(QWidget)
            assert children
            for child in children:
                assert child.focusPolicy() == Qt.FocusPolicy.NoFocus, (variant, child)
                assert child.testAttribute(
                    Qt.WidgetAttribute.WA_TransparentForMouseEvents
                ), (variant, child)
        finally:
            row.close()


def test_take_row_click_keyboard_and_accessible_name(qapp, take):
    original = i18n.get_language()
    set_language("fr")
    try:
        sample = take(
            moment=dt.datetime(2026, 10, 27, 18, 44),
            notes=27,
            duration=12.3,
            bpm=144.0,
        )
        assert moment_text(sample.moment) == "27 oct. 18:44"
        assert facts_text(sample) == "27 notes · 12,3 s · 144 BPM"
        assert facts_text(take(bpm=None)) == "27 notes · 12,3 s"
        expected = tr("ui open take label").format(
            when=moment_text(sample.moment), facts=facts_text(sample)
        )
        assert "audio gardé" in expected
        for variant in ("preview", "lead", "compact"):
            calls: list[takes.TakeSummary] = []
            row = TakeRow(variant, on_open=calls.append)
            row.set_take(sample)
            row.resize(535 if variant == "preview" else 420, 420 if variant == "preview" else 80)
            row.show()
            qapp.processEvents()
            layout = row.layout()
            assert layout is not None
            layout.activate()
            try:
                assert row.accessibleName() == expected
                assert row.toolTip() == expected
                assert row.focusPolicy() == Qt.FocusPolicy.StrongFocus
                assert row.isEnabled()
                assert row.word.isVisible()
                preview_pos = row.preview.geometry().center()
                QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=preview_pos)
                qapp.processEvents()
                assert calls == [sample]
                QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().center())
                qapp.processEvents()
                assert calls == [sample, sample]
                row.setFocus()
                qapp.processEvents()
                for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                    before = len(calls)
                    QTest.keyClick(row, key)
                    qapp.processEvents()
                    assert len(calls) == before + 1, (variant, key, calls)
                    assert calls[-1] is sample
            finally:
                row.close()

        silent = TakeRow("lead", on_open=lambda _take: None)
        silent.set_take(take(audio=None))
        assert silent.focusPolicy() == Qt.FocusPolicy.NoFocus
        silent.close()

        set_language("en")
        english = TakeRow("lead", on_open=lambda _take: None)
        try:
            english.set_take(sample)
            label = tr("ui open take label").format(
                when=moment_text(sample.moment), facts=facts_text(sample)
            )
            assert english.accessibleName() == label
            assert english.toolTip() == label
            assert "27 Oct 18:44" in label
            assert "27 notes · 12.3 s · 144 BPM" in label
            assert "kept audio" in label
        finally:
            english.close()
    finally:
        set_language(original)


@pytest.mark.parametrize(
    ("variant", "width", "height"),
    (("lead", 420, 80), ("preview", 535, 400)),
    ids=("lead", "preview"),
)
def test_take_row_hover_press_sink_and_ring(qapp, take, variant, width, height):
    from test_gui_stylesheet import _contrast

    original_theme = widgets.current_theme()
    try:
        for theme in ("dark", "light"):
            widgets.set_theme(theme)
            colors = widgets.theme_colors(theme)
            assert _contrast(colors["text_dim"], colors["bg_app"]) >= 4.5
            assert _contrast(colors["text_dim"], colors["bg_sunken"]) >= 4.5
            assert _contrast(colors["text"], colors["bg_sunken"]) >= 4.5

        widgets.set_theme("dark")
        sample = take()
        row = TakeRow(variant, on_open=lambda _take: None)
        row.set_take(sample)
        row.resize(width, height)
        row.show()
        qapp.processEvents()
        layout = row.layout()
        assert layout is not None
        layout.activate()
        _leave(row)
        qapp.processEvents()
        try:
            side = 0 if variant == "preview" else ROW_PADDING

            def grab() -> QImage:
                return row.grab().toImage()

            def content_tops() -> tuple[int, int]:
                origin = QPoint(0, 0)
                return (
                    row.facts.mapTo(row, origin).y(),
                    row.preview.mapTo(row, origin).y(),
                )

            assert _count_colour(grab(), widgets.BG_SUNKEN) == 0
            _enter(row)
            qapp.processEvents()
            assert _count_colour(grab(), widgets.BG_SUNKEN) > 0
            _leave(row)
            qapp.processEvents()
            assert _count_colour(grab(), widgets.BG_SUNKEN) == 0

            size_before = row.size()
            row.activateWindow()
            row.setFocus()
            qapp.processEvents()
            assert row.hasFocus()
            assert row.size() == size_before
            ring_image = grab()
            ring_pixels = _painted_pixels(ring_image)
            assert any(
                _same_colour(color, QColor(widgets.TEXT))
                for _, _, color in ring_pixels
            )
            top_xs = [
                x
                for x in range(ring_image.width())
                if any(
                    _same_colour(ring_image.pixelColor(x, y), QColor(widgets.TEXT))
                    for y in range(0, 3)
                )
            ]
            left_ys = [
                y
                for y in range(ring_image.height())
                if any(
                    _same_colour(ring_image.pixelColor(x, y), QColor(widgets.TEXT))
                    for x in range(0, 3)
                )
            ]
            assert top_xs and left_ys
            assert len(top_xs) < ring_image.width() - 2, (
                "the ring must be dashed, not solid"
            )
            assert row.size() == size_before

            row.clearFocus()
            qapp.processEvents()
            height_before = row.height()
            facts_before, preview_before = content_tops()
            QTest.mousePress(row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
            qapp.processEvents()
            layout.activate()
            assert row.height() == height_before
            assert _count_colour(grab(), widgets.BG_SUNKEN) > 0
            facts_down, preview_down = content_tops()
            assert facts_down == facts_before + 1
            assert preview_down == preview_before + 1
            margins = layout.contentsMargins()
            assert (margins.left(), margins.right()) == (side, side)
            assert margins.top() == ROW_PADDING + 1
            assert margins.bottom() == ROW_PADDING - 1
            assert margins.top() + margins.bottom() == 2 * ROW_PADDING
            QTest.mouseRelease(row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
            qapp.processEvents()
            layout.activate()
            assert content_tops() == (facts_before, preview_before)
            assert row.height() == height_before

            row.setFocus()
            qapp.processEvents()
            QTest.keyPress(row, Qt.Key.Key_Space)
            qapp.processEvents()
            layout.activate()
            assert row.height() == height_before
            facts_key, preview_key = content_tops()
            assert facts_key == facts_before + 1
            assert preview_key == preview_before + 1
            key_margins = layout.contentsMargins()
            assert (key_margins.left(), key_margins.right()) == (side, side)
            assert key_margins.top() == ROW_PADDING + 1
            assert key_margins.bottom() == ROW_PADDING - 1
            QTest.keyRelease(row, Qt.Key.Key_Space)
            qapp.processEvents()
            layout.activate()
            assert content_tops() == (facts_before, preview_before)
        finally:
            row.close()
    finally:
        widgets.set_theme(original_theme)


def test_take_row_elides_its_word_when_narrow_and_restores_it(qapp, take):
    original = i18n.get_language()
    set_language("fr")
    row = TakeRow("lead", on_open=lambda _take: None)
    try:
        row.set_take(take())
        full_word = tr("ui open take")
        # The 136 px miniature leaves 72 px of meta: 36 px stay for the facts
        # and 24 px for the word, which forces an ellipsis whatever the font.
        row.resize(232, 200)
        row.show()
        for _ in range(4):
            layout = row.layout()
            assert layout is not None
            layout.activate()
            qapp.processEvents()

        natural_width = row.word.fontMetrics().horizontalAdvance(full_word)
        shown = row.word.text()
        assert shown != full_word
        assert shown.endswith("…")
        assert full_word.startswith(shown[:-1])
        assert row.word.width() < natural_width
        assert row.word.width() == row.word.sizeHint().width()
        assert row.facts.width() > 0
        facts_right = row.facts.mapTo(row, QPoint(0, 0)).x() + row.facts.width()
        word_left = row.word.mapTo(row, QPoint(0, 0)).x()
        assert facts_right <= word_left

        row.resize(640, 200)
        for _ in range(4):
            layout = row.layout()
            assert layout is not None
            layout.activate()
            qapp.processEvents()
        assert row.word.text() == full_word
        assert row.word.width() == row.word.sizeHint().width() == natural_width
    finally:
        row.close()
        set_language(original)


def test_take_row_without_audio_has_no_word_focus_hover_or_press(qapp, take):
    original_theme = widgets.current_theme()
    widgets.set_theme("dark")
    calls: list[takes.TakeSummary] = []
    no_audio = take(audio=None)
    with_audio = take(audio=Path("kept.wav"))
    rows = (TakeRow("lead", on_open=calls.append), TakeRow("lead", on_open=None))
    try:
        rows[0].set_take(no_audio)
        rows[1].set_take(with_audio)
        for row, sample in ((rows[0], no_audio), (rows[1], with_audio)):
            row.resize(420, 80)
            row.show()
            qapp.processEvents()
            layout = row.layout()
            assert layout is not None
            layout.activate()
            try:
                assert not row.isEnabled()
                assert row.focusPolicy() == Qt.FocusPolicy.NoFocus
                assert row.word.isHidden()
                assert row.accessibleName() == ""
                assert row.toolTip() == ""
                assert not row.facts.isHidden()
                assert row.facts.text() == facts_text(sample)
                assert not row.preview.isHidden()
                assert _painted_pixels(row.preview.grab().toImage())
                _leave(row)
                qapp.processEvents()

                def content_tops(target=row) -> tuple[int, int]:
                    origin = QPoint(0, 0)
                    return (
                        target.facts.mapTo(target, origin).y(),
                        target.preview.mapTo(target, origin).y(),
                    )

                before = content_tops()
                assert _count_colour(row.grab().toImage(), widgets.BG_SUNKEN) == 0
                _enter(row)
                qapp.processEvents()
                assert _count_colour(row.grab().toImage(), widgets.BG_SUNKEN) == 0
                QTest.mousePress(row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
                qapp.processEvents()
                layout.activate()
                assert _count_colour(row.grab().toImage(), widgets.BG_SUNKEN) == 0
                assert content_tops() == before
                QTest.mouseRelease(row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
                QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
                for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                    QTest.keyClick(row, key)
                qapp.processEvents()
                assert calls == []
                assert content_tops() == before
            finally:
                row.close()
    finally:
        widgets.set_theme(original_theme)


def test_take_row_and_preview_never_use_copper(qapp, take):
    original_theme = widgets.current_theme()
    try:
        for theme in ("dark", "light"):
            widgets.set_theme(theme)
            sample = take()
            copper = {
                QColor(widgets.PLATE).name().lower(),
                QColor(widgets.ACCENT).name().lower(),
            }
            for variant in ("preview", "lead", "compact"):
                row = TakeRow(variant, on_open=lambda _take: None)
                row.set_take(sample)
                row.resize(
                    535 if variant == "preview" else 420,
                    400 if variant == "preview" else 80,
                )
                row.show()
                qapp.processEvents()
                layout = row.layout()
                assert layout is not None
                layout.activate()
                try:
                    def assert_clean(
                        image: QImage, forbidden=copper, label=(theme, variant)
                    ) -> None:
                        pixels = _painted_pixels(image)
                        assert pixels
                        found = {color.name().lower() for _, _, color in pixels} & forbidden
                        assert not found, (*label, sorted(found))

                    assert_clean(row.grab().toImage())
                    assert_clean(row.preview.grab().toImage())
                    _enter(row)
                    qapp.processEvents()
                    assert_clean(row.grab().toImage())
                    _leave(row)
                    row.setFocus()
                    qapp.processEvents()
                    assert_clean(row.grab().toImage())
                    QTest.mousePress(
                        row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10)
                    )
                    qapp.processEvents()
                    assert_clean(row.grab().toImage())
                    QTest.mouseRelease(
                        row, Qt.MouseButton.LeftButton, pos=QPoint(10, 10)
                    )
                    assert widgets.TEXT_DIM.lower() in row.word.styleSheet().lower()
                finally:
                    row.close()
    finally:
        widgets.set_theme(original_theme)


def test_week_block_formats_counts_duration_and_range(qapp, week):
    original = i18n.get_language()
    try:
        set_language("fr")
        sample = week()
        assert week_duration_text(62.276) == "1 min 02"
        assert week_duration_text(59.6) == "1 min 00"
        assert week_duration_text(0) == "0 min 00"
        assert day_text(sample.monday) == "26 oct."
        assert day_text(sample.sunday) == "1 nov."
        assert week_range_text(sample) == "26 oct. – 1 nov."
        line = WeekBlock("line")
        block = WeekBlock("block")
        line.set_week(sample)
        block.set_week(sample)
        try:
            assert line.variant == "line"
            assert block.variant == "block"
            assert line.rule is None
            assert block.rule is not None
            assert block.rule.height() == 1
            assert line.title.text() == tr("ui week latest")
            assert block.title.text() == tr("ui week latest")
            assert f"{widgets.TYPE_BODY:g}pt" in line.title.styleSheet()
            assert f"{widgets.TYPE_SECTION:g}pt" in block.title.styleSheet()
            for widget in (line, block):
                assert widget.figures.text() == "3 prises · 101 notes · 1 min 02"
                assert widget.range.text() == "26 oct. – 1 nov."
                assert widget.focusPolicy() == Qt.FocusPolicy.NoFocus
                assert all(
                    child.focusPolicy() == Qt.FocusPolicy.NoFocus
                    for child in widget.findChildren(QWidget)
                )
            set_language("en")
            for widget in (line, block):
                widget.refresh_text()
                assert widget.title.text() == tr("ui week latest")
                assert widget.figures.text() == "3 takes · 101 notes · 1 min 02"
                assert widget.range.text() == "26 Oct – 1 Nov"
            assert week_range_text(sample) == "26 Oct – 1 Nov"

            singular = week(takes=1, notes=1, seconds=5.0)
            set_language("fr")
            line.set_week(singular)
            line.refresh_text()
            assert line.figures.text() == "1 prise · 1 note · 0 min 05"
            assert line.range.text() == "26 oct. – 1 nov."
            set_language("en")
            line.refresh_text()
            assert line.figures.text() == "1 take · 1 note · 0 min 05"

            line.set_week(None)
            block.set_week(None)
            assert line.isHidden()
            assert block.isHidden()
            assert not block.rule.isVisible()
        finally:
            line.close()
            block.close()
    finally:
        set_language(original)


def test_views_build_start_column_and_spread(qapp, take, week):
    original = i18n.get_language()
    set_language("fr")
    archive = _archive_with_six(take, week)
    views: list[QWidget] = []
    try:
        def make(cls):
            calls: list[str] = []
            view = cls(
                open_file=lambda: calls.append("file"),
                start_live=lambda: calls.append("live"),
                open_finder=lambda: calls.append("finder"),
                open_settings=lambda: calls.append("settings"),
                open_take=lambda _take: None,
            )
            views.append(view)
            return view, calls

        start, start_calls = make(StartView)
        assert start.take_rows == []
        assert not hasattr(start, "week_block")
        assert not hasattr(start, "recent_title")
        assert start.findChildren(WeekBlock) == []
        start.set_archive(archive)
        assert start.take_rows == []
        _settle_view(start, 640, 780, qapp)
        assert start.masthead_rule.height() == 2
        assert start.deck_rule.height() == 1
        assert start.footer_rule.height() == 1
        assert start.privacy.maximumWidth() == PRIVACY_MAX_WIDTH == 430
        for name, button in (
            ("live", start.btn_live),
            ("file", start.btn_file),
            ("finder", start.btn_finder),
        ):
            button.click()
            assert start_calls[-1] == name
        start.btn_settings.click()
        assert start_calls == ["live", "file", "finder", "settings"]

        column, column_calls = make(ColumnView)
        column.set_archive(archive)
        assert len(column.rows) == 5
        assert column.take_rows == [column.lead_row, *column.rows]
        assert column.lead_row.variant == "lead"
        assert all(row.variant == "compact" for row in column.rows)
        assert column.lead_row.preview.size().width() == LEAD_MINI[0] == 136
        assert column.lead_row.preview.height() == LEAD_MINI[1] == 44
        assert all(
            (row.preview.width(), row.preview.height()) == COMPACT_MINI == (72, 28)
            for row in column.rows
        )
        assert column.week_block.variant == "line"
        assert column.week_block.rule is None
        assert column.recent_title.text() == tr("ui recent takes") == "Dernières prises"
        assert column.privacy.maximumWidth() == 430
        _settle_view(column, 640, 780, qapp)
        assert column.lead_row.isVisible()
        assert all(row.isVisible() for row in column.rows)
        for name, button in (
            ("live", column.btn_live),
            ("file", column.btn_file),
            ("finder", column.btn_finder),
        ):
            button.click()
            assert column_calls[-1] == name
        column.btn_settings.click()
        assert column_calls == ["live", "file", "finder", "settings"]

        spread, spread_calls = make(SpreadView)
        spread.set_archive(archive)
        assert spread.lead_row.variant == "preview"
        assert all(row.variant == "compact" for row in spread.rows)
        assert spread.take_rows == [spread.lead_row, *spread.rows]
        assert spread.week_block.variant == "block"
        assert spread.latest_title.text() == tr("ui latest take") == "Dernière prise"
        assert spread.recent_title.text() == tr("ui recent takes") == "Dernières prises"
        assert spread.subtitle.maximumWidth() == 440
        assert spread.privacy.maximumWidth() == 430
        assert spread.columns_layout.spacing() == 0
        left_index = spread.columns_layout.indexOf(spread.left_column)
        right_index = spread.columns_layout.indexOf(spread.right_column)
        rule_index = spread.columns_layout.indexOf(spread.gutter_rule)
        assert spread.columns_layout.stretch(left_index) == 535
        assert spread.columns_layout.stretch(right_index) == 536
        assert (
            spread.left_column.sizePolicy().horizontalPolicy()
            == QSizePolicy.Policy.Ignored
        )
        assert (
            spread.right_column.sizePolicy().horizontalPolicy()
            == QSizePolicy.Policy.Ignored
        )
        assert spread.gutter_rule.width() == 1
        assert spread.gutter_rule.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert rule_index == left_index + 2
        assert right_index == rule_index + 2
        before_item = spread.columns_layout.itemAt(rule_index - 1)
        after_item = spread.columns_layout.itemAt(rule_index + 1)
        assert before_item.spacerItem() is not None
        assert before_item.spacerItem().sizeHint().width() == 24
        assert after_item.spacerItem() is not None
        assert after_item.spacerItem().sizeHint().width() == 24
        _settle_view(spread, SPREAD_MEASURE, 780, qapp)
        assert spread.columns_layout.geometry().width() == SPREAD_MEASURE
        assert spread.left_column.width() == 535
        assert spread.right_column.width() == 536
        assert (spread.left_column.width() + spread.right_column.width()) / 2 == 535.5
        assert spread.lead_row.preview.width() == 535
        assert spread.lead_row.preview.height() == PREVIEW_HEIGHT == 140
        assert spread.subtitle.width() <= 440
        rule_x = spread.gutter_rule.mapTo(spread, QPoint(0, 0)).x()
        left_x = spread.left_column.mapTo(spread, QPoint(0, 0)).x()
        right_x = spread.right_column.mapTo(spread, QPoint(0, 0)).x()
        assert rule_x - (left_x + spread.left_column.width()) == 24
        assert right_x - (rule_x + spread.gutter_rule.width()) == 24
        for name, button in (
            ("live", spread.btn_live),
            ("file", spread.btn_file),
            ("finder", spread.btn_finder),
        ):
            button.click()
            assert spread_calls[-1] == name
        spread.btn_settings.click()
        assert spread_calls == ["live", "file", "finder", "settings"]
    finally:
        for view in views:
            view.close()
        set_language(original)


def test_spread_single_take_and_missing_week(qapp, take, week):
    original = i18n.get_language()
    set_language("fr")
    view = SpreadView(
        open_file=lambda: None,
        start_live=lambda: None,
        open_finder=lambda: None,
        open_settings=lambda: None,
        open_take=lambda _take: None,
    )
    try:
        first = take(moment=dt.datetime(2026, 10, 27, 18, 44))
        second = take(
            moment=dt.datetime(2026, 10, 27, 18, 30),
            notes=43,
            duration=24.8,
        )
        _settle_view(view, SPREAD_MEASURE, 780, qapp)

        view.set_archive(takes.HomeArchive(takes=(first,), week=week()))
        _settle_view(view, SPREAD_MEASURE, 780, qapp)
        assert view.rows_block.isHidden()
        assert view.lead_row.isVisible()
        assert all(row.isHidden() for row in view.rows)
        assert view.week_block.isVisible()
        assert view.week_block.rule is not None
        assert view.week_block.rule.isVisible()
        first_item = view.week_slot_layout.itemAt(0)
        assert first_item is not None
        assert first_item.widget() is view.week_block
        assert first_item.spacerItem() is None
        assert view.week_block.mapTo(view.right_column, QPoint(0, 0)).y() == 0
        assert view.week_block.mapTo(view, QPoint(0, 0)).y() == view.right_column.mapTo(
            view, QPoint(0, 0)
        ).y()
        assert [row for row in view.take_rows if row.isVisible()] == [view.lead_row]

        view.set_archive(takes.HomeArchive(takes=(first, second), week=week()))
        _settle_view(view, SPREAD_MEASURE, 780, qapp)
        assert view.rows_block.isVisible()
        assert view.lead_row.isVisible()
        assert view.rows[0].isVisible()
        assert all(row.isHidden() for row in view.rows[1:])
        assert [row for row in view.take_rows if row.isVisible()] == [
            view.lead_row,
            view.rows[0],
        ]
        assert view.week_block.isVisible()
        week_top = view.week_block.mapTo(view.right_column, QPoint(0, 0)).y()
        rows_bottom = (
            view.rows_block.mapTo(view.right_column, QPoint(0, 0)).y()
            + view.rows_block.height()
        )
        assert week_top >= rows_bottom
        assert (
            week_top + view.week_block.height() >= view.right_column.height() - 1
        )
        assert view.week_slot_layout.itemAt(0).spacerItem() is not None
        assert (
            view.week_slot_layout.itemAt(view.week_slot_layout.count() - 1).widget()
            is view.week_block
        )

        view.set_archive(takes.HomeArchive(takes=(first, second), week=None))
        _settle_view(view, SPREAD_MEASURE, 780, qapp)
        assert view.week_block.isHidden()
        assert not view.week_block.rule.isVisible()
        assert view.rows_block.isVisible()
        assert view.lead_row.isVisible()
        assert view.rows[0].isVisible()
        assert all(row.isHidden() for row in view.rows[1:])
        assert [row for row in view.take_rows if row.isVisible()] == [
            view.lead_row,
            view.rows[0],
        ]
    finally:
        view.close()
        set_language(original)


def test_views_retranslate_and_refresh_theme_in_both_languages(qapp, take, week):
    original_language = i18n.get_language()
    original_theme = widgets.current_theme()
    sample_take = take(
        moment=dt.datetime(2026, 10, 27, 18, 44),
        notes=27,
        duration=12.3,
        bpm=144.0,
    )
    archive = takes.HomeArchive(takes=(sample_take,), week=week())
    try:
        for cls, width in ((StartView, 640), (ColumnView, 640), (SpreadView, SPREAD_MEASURE)):
            set_language("fr")
            widgets.set_theme("dark")
            view = cls(
                open_file=lambda: None,
                start_live=lambda: None,
                open_finder=lambda: None,
                open_settings=lambda: None,
                open_take=lambda _take: None,
            )
            try:
                view.set_archive(archive)
                _settle_view(view, width, 780, qapp)
                view.retranslate()
                assert view.title.text() == tr("ui home title")
                assert view.subtitle.text() == tr("ui app subtitle")
                assert view.btn_live.text() == tr("ui sing live")
                assert view.btn_file.text() == tr("ui open file")
                assert view.btn_finder.text() == tr("ui finder button")
                assert view.hint.text() == tr("ui drop hint")
                assert view.btn_settings.text() == tr("ui settings button")
                assert view.privacy.text() == tr("ui home privacy")
                if cls is not StartView:
                    assert view.week_block.title.text() == tr("ui week latest")
                    assert view.week_block.figures.text() == "3 prises · 101 notes · 1 min 02"
                    assert view.week_block.range.text() == "26 oct. – 1 nov."
                    assert view.lead_row.when.text() == "27 oct. 18:44"
                    assert view.lead_row.facts.text() == "27 notes · 12,3 s · 144 BPM"
                    assert view.lead_row.word.text() == "Analyser"

                set_language("en")
                view.retranslate()
                assert view.title.text() == tr("ui home title")
                assert view.subtitle.text() == tr("ui app subtitle")
                assert view.btn_live.text() == tr("ui sing live")
                assert view.btn_file.text() == tr("ui open file")
                assert view.btn_finder.text() == tr("ui finder button")
                assert view.hint.text() == tr("ui drop hint")
                assert view.btn_settings.text() == tr("ui settings button")
                assert view.privacy.text() == tr("ui home privacy")
                if cls is not StartView:
                    assert view.week_block.title.text() == tr("ui week latest")
                    assert view.week_block.figures.text() == "3 takes · 101 notes · 1 min 02"
                    assert view.week_block.range.text() == "26 Oct – 1 Nov"
                    assert view.lead_row.when.text() == "27 Oct 18:44"
                    assert view.lead_row.facts.text() == "27 notes · 12.3 s · 144 BPM"
                    assert view.lead_row.word.text() == "Analyse"
                    label = tr("ui open take label").format(
                        when="27 Oct 18:44", facts="27 notes · 12.3 s · 144 BPM"
                    )
                    assert view.lead_row.accessibleName() == label
                    assert "kept audio" in view.lead_row.accessibleName()

                set_language("fr")
                view.retranslate()
                if cls is not StartView:
                    assert view.week_block.range.text() == "26 oct. – 1 nov."
                    assert view.lead_row.when.text() == "27 oct. 18:44"
                    assert view.lead_row.facts.text() == "27 notes · 12,3 s · 144 BPM"

                widgets.set_theme("dark")
                view.refresh_theme()
                qapp.processEvents()
                if cls is StartView:
                    before = view.masthead_rule.grab().toImage()
                else:
                    before = view.lead_row.preview.grab().toImage()
                widgets.set_theme("light")
                view.refresh_theme()
                qapp.processEvents()
                if cls is StartView:
                    after = view.masthead_rule.grab().toImage()
                else:
                    after = view.lead_row.preview.grab().toImage()
                assert before != after, cls.__name__
                assert widgets.TEXT in view.masthead_rule.styleSheet()
                assert widgets.BORDER_SOFT in view.deck_rule.styleSheet()
                assert widgets.TEXT_FAINT in view.privacy.styleSheet()
                assert view.btn_live.styleSheet() == widgets.action_button_style(primary=True)
                assert view.btn_file.styleSheet() == widgets.link_button_style(ink=True)
                assert view.btn_finder.styleSheet() == widgets.link_button_style(ink=True)
                assert view.btn_settings.styleSheet() == widgets.link_button_style()
                if cls is not StartView:
                    assert widgets.TEXT_FAINT in view.lead_row.when.styleSheet()
                    assert widgets.TEXT in view.lead_row.facts.styleSheet()
                    assert widgets.TEXT_DIM in view.lead_row.word.styleSheet()
                    assert widgets.TEXT_FAINT in view.week_block.range.styleSheet()
                    if cls is SpreadView:
                        assert view.week_block.rule is not None
                        assert widgets.BORDER_SOFT in view.week_block.rule.styleSheet()
                    else:
                        assert view.week_block.rule is None
            finally:
                view.close()
    finally:
        set_language(original_language)
        widgets.set_theme(original_theme)


def test_whole_row_and_buttons_receive_real_hit_testing(qapp, take, week):
    original = i18n.get_language()
    set_language("fr")
    archive = _archive_with_six(take, week)
    calls: list[str] = []
    opened: list[takes.TakeSummary] = []

    def build(cls):
        return cls(
            open_file=lambda: calls.append("file"),
            start_live=lambda: calls.append("live"),
            open_finder=lambda: calls.append("finder"),
            open_settings=lambda: calls.append("settings"),
            open_take=opened.append,
        )

    views: list[QWidget] = []
    try:
        for cls, width, height in (
            (StartView, 640, 780),
            (ColumnView, 640, 780),
            (SpreadView, SPREAD_MEASURE, 780),
            (ColumnView, 272, 2000),
        ):
            view = build(cls)
            views.append(view)
            view.set_archive(archive)
            _settle_view(view, width, height, qapp)
            for name, button in (
                ("live", view.btn_live),
                ("file", view.btn_file),
                ("finder", view.btn_finder),
                ("settings", view.btn_settings),
            ):
                point = button.mapTo(view, button.rect().center())
                hit = view.childAt(point)
                assert hit is button, (cls.__name__, width, name, type(hit).__name__)
                QTest.mouseClick(
                    hit,
                    Qt.MouseButton.LeftButton,
                    pos=hit.mapFrom(view, point),
                )
                qapp.processEvents()
                assert calls[-1] == name

            if cls is StartView:
                continue
            targets = [
                (view.lead_row, view.lead_row.preview),
                (view.lead_row, view.lead_row.facts),
                (view.rows[0], view.rows[0].preview),
                (view.rows[0], view.rows[0].facts),
            ]
            for row, child in targets:
                assert child.isVisible()
                assert child.width() > 0 and child.height() > 0
                point = child.mapTo(view, child.rect().center())
                hit = view.childAt(point)
                assert hit is row, (cls.__name__, width, type(hit).__name__)
                expected = (
                    archive.takes[0] if row is view.lead_row else archive.takes[1]
                )
                before = len(opened)
                QTest.mouseClick(
                    hit,
                    Qt.MouseButton.LeftButton,
                    pos=hit.mapFrom(view, point),
                )
                qapp.processEvents()
                assert len(opened) == before + 1
                assert opened[-1] == expected
    finally:
        for view in views:
            view.close()
        set_language(original)


def test_rows_pin_their_wrapped_height_in_real_layouts(qapp, take, week):
    original = i18n.get_language()
    set_language("fr")
    long_takes = tuple(
        take(
            stem=f"live_2026102{7 - index}_18440{index}",
            moment=dt.datetime(2026, 10, 27, 18, 44 - index),
            notes=127,
            duration=123.4,
            bpm=144.0,
            audio=Path(f"long{index}.wav"),
        )
        for index in range(6)
    )
    archive = takes.HomeArchive(takes=long_takes, week=week())
    narrow = ColumnView(
        open_file=lambda: None,
        start_live=lambda: None,
        open_finder=lambda: None,
        open_settings=lambda: None,
        open_take=lambda _take: None,
    )
    normal = ColumnView(
        open_file=lambda: None,
        start_live=lambda: None,
        open_finder=lambda: None,
        open_settings=lambda: None,
        open_take=lambda _take: None,
    )
    silent = TakeRow("lead", on_open=lambda _take: None)
    try:
        narrow.set_archive(archive)
        _settle_view(narrow, 272, 2000, qapp)
        assert narrow.recent_title.isVisible()
        assert (
            narrow.recent_title.mapTo(narrow, QPoint(0, 0)).y()
            < narrow.week_block.mapTo(narrow, QPoint(0, 0)).y()
        )
        assert (
            narrow.week_block.mapTo(narrow, QPoint(0, 0)).y()
            < narrow.lead_row.mapTo(narrow, QPoint(0, 0)).y()
        )
        tall_heights: dict[TakeRow, int] = {}
        previous_bottom = -1
        for row in narrow.take_rows:
            assert row.isVisible()
            assert row.height() == row.heightForWidth(272)
            assert row.minimumHeight() == row.height() == row.maximumHeight()
            assert row.height() >= 24
            top = row.mapTo(narrow, QPoint(0, 0)).y()
            assert top >= previous_bottom
            previous_bottom = top + row.height()
            tall_heights[row] = row.height()

            preview_pos = row.preview.mapTo(row, QPoint(0, 0))
            assert preview_pos.y() == ROW_PADDING
            assert preview_pos.y() + row.preview.height() <= row.height()
            assert row.preview.width() > 0 and row.preview.height() > 0

            facts_pos = row.facts.mapTo(row, QPoint(0, 0))
            word_pos = row.word.mapTo(row, QPoint(0, 0))
            text_pos = row.text_column.mapTo(row, QPoint(0, 0))
            assert row.facts.width() > 0
            assert row.word.width() > 0
            full_word = tr("ui open take")
            assert row.word.width() == row.word.sizeHint().width()
            if row.word.text() != full_word:
                assert row.word.text().endswith("…")
                assert full_word.startswith(row.word.text()[:-1])
                assert row.word.width() < row.word.fontMetrics().horizontalAdvance(
                    full_word
                )
            assert facts_pos.x() >= 0
            assert facts_pos.x() + row.facts.width() <= word_pos.x()
            assert word_pos.x() + row.word.width() <= text_pos.x() + row.text_column.width()
            assert facts_pos.y() + row.facts.height() <= text_pos.y() + row.text_column.height()
            assert row.facts.wordWrap()

        narrow.resize(272, 900)
        for _ in range(4):
            layout = narrow.layout()
            assert layout is not None
            layout.activate()
            qapp.processEvents()
        for row in narrow.take_rows:
            assert row.height() == tall_heights[row] == row.heightForWidth(272)
            assert row.preview.mapTo(row, QPoint(0, 0)).y() == ROW_PADDING

        normal.set_archive(_archive_with_six(take, week))
        _settle_view(normal, 640, 780, qapp)
        previous_geometry = None
        for row in normal.take_rows:
            geometry = row.geometry()
            assert row.height() == row.heightForWidth(640)
            assert row.minimumHeight() == row.height() == row.maximumHeight()
            assert row.height() < 100
            assert geometry.width() == 640
            if previous_geometry is not None:
                assert previous_geometry.bottom() < geometry.top()
            previous_geometry = geometry
            assert row.preview.mapTo(row, QPoint(0, 0)).y() == ROW_PADDING
            assert row.preview.mapTo(row, QPoint(0, 0)).y() + row.preview.height() <= row.height()
            assert row.facts.width() > 0
            assert row.word.text() == tr("ui open take")
            assert row.word.width() == row.word.sizeHint().width()
            facts_pos = row.facts.mapTo(row, QPoint(0, 0))
            word_pos = row.word.mapTo(row, QPoint(0, 0))
            text_pos = row.text_column.mapTo(row, QPoint(0, 0))
            assert facts_pos.y() == word_pos.y()
            assert word_pos.x() + row.word.width() == text_pos.x() + row.text_column.width()

        explicit_silent = take(
            stem="live_20261027_184500",
            notes=127,
            duration=123.4,
            bpm=144.0,
            audio=None,
        )
        silent.set_take(explicit_silent)
        silent.resize(272, 100)
        silent.show()
        for _ in range(4):
            layout = silent.layout()
            assert layout is not None
            layout.activate()
            qapp.processEvents()
        assert silent.word.isHidden()
        assert silent.facts.width() == silent.text_column.width()
        assert silent.height() == silent.heightForWidth(272)
        assert silent.height() < tall_heights[narrow.lead_row]
        facts_bottom = silent.facts.mapTo(silent, QPoint(0, 0)).y() + silent.facts.height()
        assert facts_bottom <= silent.height()
    finally:
        narrow.close()
        normal.close()
        silent.close()
        set_language(original)


def test_preview_axis_and_facts_baseline(qapp, take):
    original = i18n.get_language()
    try:
        set_language("fr")
        sample = take(notes=27, duration=12.3, bpm=144.0)
        row = TakeRow("preview", on_open=lambda _take: None)
        lead = TakeRow("lead", on_open=lambda _take: None)
        try:
            row.set_take(sample)
            row.resize(535, 500)
            row.show()
            for _ in range(4):
                layout = row.layout()
                assert layout is not None
                layout.activate()
                qapp.processEvents()
            assert row.axis_start is not None
            assert row.axis_label is not None
            assert row.axis_duration is not None
            assert row.axis_start.text() == "0 s"
            assert row.axis_label.text() == tr("ui home axis") == "hauteur dans le temps"
            assert row.axis_duration.text() == "12,3 s"
            for axis_label in (row.axis_start, row.axis_label, row.axis_duration):
                assert f"{widgets.TYPE_CAPTION:g}pt" in axis_label.styleSheet()
                assert widgets.TEXT_FAINT.lower() in axis_label.styleSheet().lower()
                assert axis_label.focusPolicy() == Qt.FocusPolicy.NoFocus
                assert axis_label.testAttribute(
                    Qt.WidgetAttribute.WA_TransparentForMouseEvents
                )
            preview_pos = row.preview.mapTo(row, QPoint(0, 0))
            axis_tops = [
                label.mapTo(row, QPoint(0, 0))
                for label in (row.axis_start, row.axis_label, row.axis_duration)
            ]
            assert len({point.y() for point in axis_tops}) == 1
            axis_top = axis_tops[0].y() - (preview_pos.y() + row.preview.height())
            assert axis_top == widgets.SPACE_TIGHT
            assert row.preview.width() == 535
            assert axis_tops[0].x() == 0
            assert axis_tops[2].x() + row.axis_duration.width() == row.width()
            center_x = axis_tops[1].x() + row.axis_label.width() / 2
            assert abs(center_x - row.width() / 2) <= 1.0
            text_pos = row.text_column.mapTo(row, QPoint(0, 0))
            text_gap = text_pos.y() - (axis_tops[0].y() + row.axis_label.height())
            assert text_gap == widgets.SPACE_RELATED
            facts_pos = row.facts.mapTo(row, QPoint(0, 0))
            word_pos = row.word.mapTo(row, QPoint(0, 0))
            assert facts_pos.y() == word_pos.y()
            assert facts_pos.x() == 0
            assert word_pos.x() + row.word.width() == row.text_column.width()
            assert row.word.font().underline()

            lead.set_take(sample)
            lead.resize(640, 100)
            lead.show()
            for _ in range(4):
                layout = lead.layout()
                assert layout is not None
                layout.activate()
                qapp.processEvents()
            lead_facts = lead.facts.mapTo(lead, QPoint(0, 0))
            lead_word = lead.word.mapTo(lead, QPoint(0, 0))
            lead_text = lead.text_column.mapTo(lead, QPoint(0, 0))
            assert lead_facts.y() == lead_word.y()
            assert lead_facts.x() == lead_text.x()
            assert lead_word.x() + lead.word.width() == lead_text.x() + lead.text_column.width()

            set_language("en")
            row.refresh_text()
            assert row.axis_start.text() == "0 s"
            assert row.axis_label.text() == tr("ui home axis") == "pitch over time"
            assert row.axis_duration.text() == "12.3 s"
            assert row.word.text() == tr("ui open take") == "Analyse"
        finally:
            row.close()
            lead.close()
    finally:
        set_language(original)


def test_week_line_uses_natural_widths_and_range_at_right(qapp, take, week):
    original = i18n.get_language()
    set_language("fr")
    line = WeekBlock("line")
    views: list[QWidget] = []
    try:
        line.set_week(week())
        for width in (640, 272):
            line.resize(width, 120)
            line.show()
            for _ in range(4):
                layout = line.layout()
                assert layout is not None
                layout.activate()
                qapp.processEvents()
            title_pos = line.title.mapTo(line, QPoint(0, 0))
            figures_pos = line.figures.mapTo(line, QPoint(0, 0))
            range_pos = line.range.mapTo(line, QPoint(0, 0))
            assert title_pos.x() == 0
            assert figures_pos.x() - (title_pos.x() + line.title.width()) == widgets.SPACE_RELATED
            assert figures_pos.x() + line.figures.width() <= range_pos.x()
            assert range_pos.x() + line.range.width() == width
            assert title_pos.x() + line.title.width() <= figures_pos.x()
            for label in (line.title, line.figures, line.range):
                assert label.mapTo(line, QPoint(0, 0)).x() >= 0
                assert label.mapTo(line, QPoint(0, 0)).x() + label.width() <= width
            layout = line.layout()
            assert layout is not None
            assert layout.count() == 4
            assert layout.itemAt(2).spacerItem() is not None
            assert layout.stretch(2) == 1

        for width in (640, 272):
            view = ColumnView(
                open_file=lambda: None,
                start_live=lambda: None,
                open_finder=lambda: None,
                open_settings=lambda: None,
                open_take=lambda _take: None,
            )
            views.append(view)
            view.set_archive(_archive_with_six(take, week))
            _settle_view(view, width, 780 if width == 640 else 2000, qapp)
            block = view.week_block
            for label in (block.title, block.figures, block.range):
                assert label.mapTo(block, QPoint(0, 0)).x() >= 0
                assert label.mapTo(block, QPoint(0, 0)).x() + label.width() <= block.width()
                assert label.height() >= label.heightForWidth(label.width())
            assert block.range.mapTo(block, QPoint(0, 0)).x() + block.range.width() == block.width()
    finally:
        line.close()
        for view in views:
            view.close()
        set_language(original)

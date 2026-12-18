"""The home page's three arrangements and their shared parts.

`StartView` is the first-run invitation, `ColumnView` is the single-column
arrangement below the wide threshold, and `SpreadView` is the two-column
arrangement at and above it. Each view builds its own widgets and owns no
archive read: `HomePage` passes the archive in and chooses which view shows.
The row (`TakeRow`), week summary (`WeekBlock`) and painted previews
(`TakePreview`) carry the archive's facts without decoding reports.
"""

from __future__ import annotations

import datetime as dt
from typing import Callable, Literal

from PyQt6.QtCore import (
    QDate,
    QDateTime,
    QEvent,
    QLocale,
    QSize,
    Qt,
    QTime,
)
from PyQt6.QtGui import (
    QColor,
    QEnterEvent,
    QFocusEvent,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QBoxLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core import takes
from ..core.i18n import (
    agreed_count,
    format_number,
    get_language,
    note_count,
    tr,
)
from . import widgets
from .take_preview import TakePreview

SPREAD_MIN_WIDTH = 1168
SPREAD_MEASURE = 1120
PREVIEW_HEIGHT = 140
LEAD_MINI = (136, 44)
COMPACT_MINI = (72, 28)
GUTTER = 24
ROW_GAP = 6
ROW_PADDING = 6
PRIVACY_MAX_WIDTH = 430

_ROW_MIN_HEIGHT = 24
# When the row is narrow, keep this much room for the wrapped facts before
# the analysis word yields width; the word keeps its natural width whenever
# both fit.
_FACTS_MIN_WIDTH = 36


def _caption_style(color: str | None = None) -> str:
    """A date, a hint or a footnote: the smallest type step."""
    return f"color: {color or widgets.TEXT_DIM}; font-size: {widgets.TYPE_CAPTION:g}pt;"


def _body_style(color: str | None = None) -> str:
    """Body copy, in the page ink unless another token is asked for."""
    return f"color: {color or widgets.TEXT}; font-size: {widgets.TYPE_BODY:g}pt;"


def _subtitle_style() -> str:
    """The deck under the headline: body size, one step down in colour."""
    return f"color: {widgets.TEXT_DIM}; font-size: {widgets.TYPE_BODY:g}pt;"


def _rule_style(color: str) -> str:
    """An inline rule style, rebuilt from the active palette on each theme."""
    return f"background: {color}; border: none;"


def _rule_frame(object_name: str, thickness: int, *, vertical: bool = False) -> QFrame:
    """One horizontal or vertical rule, painted by the active palette."""
    rule = QFrame()
    rule.setObjectName(object_name)
    rule.setFrameShape(QFrame.Shape.NoFrame)
    rule.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    rule.setStyleSheet(_rule_style(widgets.TEXT if thickness > 1 else widgets.BORDER_SOFT))
    if vertical:
        rule.setFixedWidth(thickness)
        rule.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
    else:
        rule.setFixedHeight(thickness)
    return rule


def _wrapping_policy(
    horizontal: QSizePolicy.Policy = QSizePolicy.Policy.Ignored,
) -> QSizePolicy:
    """A policy that lets a wrapped label share width and grow in height."""
    policy = QSizePolicy(horizontal, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    return policy


def _plain_label() -> QLabel:
    """A wrapped label that never takes focus or a fixed minimum width."""
    label = QLabel("")
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    label.setSizePolicy(_wrapping_policy())
    label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return label


def _clear_host(widget: QWidget) -> QWidget:
    """A layout host with transparent paper, no focus and no minimum width.

    The host stays mouse-live: `WA_TransparentForMouseEvents` on a container
    also hides its interactive children from Qt's hit-testing, so buttons and
    rows must keep receiving clicks. Only `TakeRow.text_column`, which holds
    passive labels, turns mouse-transparent.
    """
    widget.setAutoFillBackground(False)
    widget.setStyleSheet("background: transparent;")
    widget.setMinimumWidth(0)
    widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return widget


def _no_constraint(layout: QLayout) -> None:
    """Keep a layout's minimum size from rewriting its widget's minimum size."""
    layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)


def _locale() -> QLocale:
    """The locale of the active UI language."""
    language = get_language()
    return QLocale(
        QLocale.Language.French if language == "fr" else QLocale.Language.English
    )


def moment_text(moment: dt.datetime) -> str:
    """The take's date and clock in the reader's language.

    One formatter for the page, like `i18n.format_number` is for decimals: the
    month name and its abbreviation belong to the locale, not to a literal,
    and the pattern keeps the day before the month in French ("27 oct. 18:44")
    while English reads "27 Oct 18:44".
    """
    locale = _locale()
    stamp = QDateTime(
        QDate(moment.year, moment.month, moment.day),
        QTime(moment.hour, moment.minute),
    )
    return locale.toString(stamp, "d MMM HH:mm")


def day_text(day: dt.date) -> str:
    """The day and its abbreviated month in the reader's language."""
    locale = _locale()
    return locale.toString(QDate(day.year, day.month, day.day), "d MMM")


def week_range_text(week: takes.WeekSummary) -> str:
    """The Monday-to-Sunday range with an en dash between both days."""
    return f"{day_text(week.monday)} – {day_text(week.sunday)}"


def facts_text(take: takes.TakeSummary) -> str:
    """The take's notes, duration and optional tempo; never a key name."""
    notes = note_count(take.notes)
    duration = format_number(take.duration, 1)
    if take.bpm is not None:
        return tr("ui recent take facts bpm").format(
            notes=notes,
            duration=duration,
            bpm=format_number(take.bpm, 0),
        )
    return tr("ui recent take facts").format(notes=notes, duration=duration)


def week_duration_text(seconds: float) -> str:
    """A week's total duration rounded to the second, as minutes and seconds."""
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{format_number(minutes, 0)} min {format_number(secs, 0).zfill(2)}"


def _week_figures_text(week: takes.WeekSummary) -> str:
    """The week's takes, notes and total duration joined by middle dots."""
    return " · ".join(
        (
            agreed_count(week.takes, "unit take one", "unit take many"),
            note_count(week.notes),
            week_duration_text(week.seconds),
        )
    )


def _wrapped_label_height(label: QLabel, width: int) -> int:
    """A wrapped label's height at `width`, falling back to its font metrics."""
    if width <= 0 or not label.text():
        return 0
    label.ensurePolished()
    height = label.heightForWidth(width)
    if height > 0:
        return height
    metrics = label.fontMetrics()
    rect = metrics.boundingRect(
        0,
        0,
        width,
        1_000_000,
        Qt.TextFlag.TextWordWrap,
        label.text(),
    )
    return max(metrics.height(), rect.height())


class TakeRow(QPushButton):
    """One archived take as a flat button, with an underlined analysis word.

    The whole row owns the click, the focus ring and the accessible name; its
    labels and painted preview are transparent to the mouse and never take
    focus. Hover, press and the focus ring are painted here so the ring and
    the 1 px press sink never move the row's geometry.
    """

    def __init__(
        self,
        variant: Literal["preview", "lead", "compact"],
        *,
        on_open: Callable[[takes.TakeSummary], None] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.variant = variant
        self._on_open = on_open
        self._take: takes.TakeSummary | None = None
        self._actionable = False
        self._hovered = False
        self._layout: QBoxLayout

        self.setStyleSheet(widgets.take_row_style())
        self.setMinimumWidth(0)
        self.setMinimumHeight(_ROW_MIN_HEIGHT)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

        self.when = QLabel("")
        self.facts = QLabel("")
        self.word = QLabel("")
        self.text_column = _clear_host(QWidget(self))
        self.text_column.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
        )
        self.text_column.setSizePolicy(_wrapping_policy())

        for label in (self.when, self.facts):
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            label.setSizePolicy(_wrapping_policy())
            label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.word.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.word.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.word.setMinimumWidth(0)
        self.word.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.word.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._word_text = ""

        text_layout = QVBoxLayout(self.text_column)
        _no_constraint(text_layout)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(0)
        text_layout.addWidget(self.when)
        facts_line = QHBoxLayout()
        facts_line.setContentsMargins(0, 0, 0, 0)
        facts_line.setSpacing(widgets.SPACE_RELATED)
        facts_line.addWidget(self.facts, 1, Qt.AlignmentFlag.AlignTop)
        facts_line.addWidget(self.word, 0, Qt.AlignmentFlag.AlignTop)
        text_layout.addLayout(facts_line)

        self.axis_start: QLabel | None = None
        self.axis_label: QLabel | None = None
        self.axis_duration: QLabel | None = None

        if variant == "preview":
            self.preview = TakePreview("contour", height=PREVIEW_HEIGHT)
            layout = QVBoxLayout(self)
            _no_constraint(layout)
            layout.setContentsMargins(0, ROW_PADDING, 0, ROW_PADDING)
            layout.setSpacing(0)
            self._layout = layout
            layout.addWidget(self.preview)
            layout.addSpacing(widgets.SPACE_TIGHT)
            self.axis_start = QLabel("0 s")
            self.axis_label = QLabel("")
            self.axis_duration = QLabel("")
            for axis_label in (self.axis_start, self.axis_label, self.axis_duration):
                axis_label.setStyleSheet(_caption_style(widgets.TEXT_FAINT))
                axis_label.setMinimumWidth(0)
                axis_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                axis_label.setAttribute(
                    Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
                )
            self.axis_start.setAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            self.axis_label.setAlignment(
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
            )
            self.axis_duration.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            axis_row = QGridLayout()
            axis_row.setContentsMargins(0, 0, 0, 0)
            axis_row.setHorizontalSpacing(0)
            axis_row.setVerticalSpacing(0)
            axis_row.setColumnStretch(0, 1)
            axis_row.setColumnStretch(1, 1)
            axis_row.setColumnStretch(2, 1)
            axis_row.addWidget(self.axis_start, 0, 0)
            axis_row.addWidget(self.axis_label, 0, 1)
            axis_row.addWidget(self.axis_duration, 0, 2)
            layout.addLayout(axis_row)
            layout.addSpacing(widgets.SPACE_RELATED)
            layout.addWidget(self.text_column)
        else:
            if variant == "lead":
                self.preview = TakePreview(
                    "roll",
                    width=LEAD_MINI[0],
                    height=LEAD_MINI[1],
                    ink=widgets.TEXT,
                )
            else:
                self.preview = TakePreview(
                    "roll",
                    width=COMPACT_MINI[0],
                    height=COMPACT_MINI[1],
                    ink=widgets.TEXT_DIM,
                )
            layout = QHBoxLayout(self)
            _no_constraint(layout)
            layout.setContentsMargins(
                ROW_PADDING, ROW_PADDING, ROW_PADDING, ROW_PADDING
            )
            layout.setSpacing(widgets.SPACE_RELATED)
            self._layout = layout
            layout.addWidget(self.preview, 0, Qt.AlignmentFlag.AlignTop)
            layout.addWidget(self.text_column, 1)

        self.pressed.connect(self._on_pressed)
        self.released.connect(self._on_released)
        self.clicked.connect(self._activate)
        self.set_take(None)

    def _text_column_width(self, width: int) -> int:
        """The width left for the date and facts beside the fixed preview."""
        if self.variant == "preview":
            return max(0, width)
        return max(
            0,
            width - 2 * ROW_PADDING - self.preview.width() - widgets.SPACE_RELATED,
        )

    def _word_width(self) -> int:
        """The analysis word's full natural width after the style is polished.

        Measured from the full text through the font, not from the label's
        hint: a narrow row shows an elided word, and its hint must not feed
        back into the width decision.
        """
        if not self._actionable or not self._word_text:
            return 0
        self.word.ensurePolished()
        return self.word.fontMetrics().horizontalAdvance(self._word_text)

    def _facts_line_widths(self, text_width: int) -> tuple[int, int]:
        """The facts and word widths; the word yields when the column is narrow.

        At normal widths the word keeps its natural width and the facts take
        the rest. When both cannot fit, the word gives up just enough width
        for a small facts column instead of collapsing the facts to zero;
        `_sync_height` elides its label to that width with an ellipsis.
        """
        word_width = self._word_width()
        if word_width <= 0:
            return text_width, 0
        spacing = widgets.SPACE_RELATED
        natural_facts = text_width - word_width - spacing
        if natural_facts >= _FACTS_MIN_WIDTH:
            return natural_facts, word_width
        word_cap = max(0, text_width - spacing - _FACTS_MIN_WIDTH)
        word_width = min(word_width, word_cap)
        return max(0, text_width - spacing - word_width), word_width

    def _meta_height(self, text_width: int) -> int:
        """The date over the facts line: the facts wrap beside the fixed word."""
        facts_width, word_width = self._facts_line_widths(text_width)
        when_height = _wrapped_label_height(self.when, text_width)
        facts_height = _wrapped_label_height(self.facts, facts_width)
        word_height = 0
        if word_width > 0:
            self.word.ensurePolished()
            word_height = self.word.sizeHint().height()
        return when_height + max(facts_height, word_height)

    def _desired_height(self, width: int) -> int:
        """The row height for a width, including every wrapped line."""
        if width <= 0:
            width = self.width() if self.width() > 0 else 320
        text_width = self._text_column_width(width)
        if self.variant == "preview":
            axis_height = 0
            for axis_label in (self.axis_start, self.axis_label, self.axis_duration):
                if axis_label is not None:
                    axis_label.ensurePolished()
                    axis_height = max(axis_height, axis_label.sizeHint().height())
            return max(
                _ROW_MIN_HEIGHT,
                2 * ROW_PADDING
                + self.preview.height()
                + widgets.SPACE_TIGHT
                + axis_height
                + widgets.SPACE_RELATED
                + self._meta_height(text_width),
            )
        content = max(self.preview.height(), self._meta_height(text_width))
        return max(_ROW_MIN_HEIGHT, 2 * ROW_PADDING + content)

    def heightForWidth(self, width: int) -> int:
        """The row's height for a column width, including wrapped facts."""
        return self._desired_height(width)

    def sizeHint(self) -> QSize:
        """The layout's width hint and the height for the current width."""
        layout = self.layout()
        width = layout.sizeHint().width() if layout is not None else 160
        return QSize(width, self._desired_height(self.width()))

    def minimumSizeHint(self) -> QSize:
        """The layout's minimum width and the height for the current width."""
        layout = self.layout()
        width = layout.minimumSize().width() if layout is not None else 0
        return QSize(width, self._desired_height(self.width()))

    def hasHeightForWidth(self) -> bool:
        return True

    def _sync_height(self, width: int | None = None) -> None:
        """Pin the row height to its wrapped content at the current width.

        Qt asks the child layout for heightForWidth, whose wrapped QLabel
        hints can balloon or collapse inside a parent layout. Pinning the
        height keeps every line inside the row while the parent's stretch
        absorbs spare vertical paper.
        """
        current = self.width() if width is None else width
        if current <= 0:
            current = 320
        text_width = self._text_column_width(current)
        _, word_width = self._facts_line_widths(text_width)
        if self._actionable and self._word_text:
            shown = self.word.fontMetrics().elidedText(
                self._word_text,
                Qt.TextElideMode.ElideRight,
                word_width,
            )
        else:
            shown = self._word_text
        if self.word.text() != shown:
            self.word.setText(shown)
        desired = self._desired_height(current)
        if self.minimumHeight() != desired or self.maximumHeight() != desired:
            self.setFixedHeight(desired)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._sync_height(event.size().width())

    def _apply_sink(self, pressed: bool) -> None:
        """Move the content down 1 px on press, keeping the vertical sum."""
        left = right = 0 if self.variant == "preview" else ROW_PADDING
        top = ROW_PADDING + (1 if pressed else 0)
        bottom = ROW_PADDING - (1 if pressed else 0)
        self._layout.setContentsMargins(left, top, right, bottom)
        self._layout.setGeometry(self.rect())

    def _on_pressed(self) -> None:
        if self._actionable:
            self._apply_sink(True)

    def _on_released(self) -> None:
        if self._actionable:
            self._apply_sink(False)

    def _activate(self, checked: bool = False) -> None:
        if not self._actionable or self._take is None or self._on_open is None:
            return
        if self._take.audio is None:
            return
        self._on_open(self._take)

    def set_take(self, take: takes.TakeSummary | None) -> None:
        """Show this take, or hide the row when there is none."""
        self._take = take
        self._hovered = False
        self._apply_sink(False)
        if take is None:
            self._actionable = False
            self.setEnabled(False)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.word.setVisible(False)
            self.preview.set_points((), 0.0)
            self.setVisible(False)
        else:
            actionable = self._on_open is not None and take.audio is not None
            self._actionable = actionable
            self.preview.set_points(take.preview, take.duration)
            self.setEnabled(actionable)
            self.setFocusPolicy(
                Qt.FocusPolicy.StrongFocus if actionable else Qt.FocusPolicy.NoFocus
            )
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if actionable
                else Qt.CursorShape.ArrowCursor
            )
            self.word.setVisible(actionable)
            self.setVisible(True)
        self.refresh_text()
        self.refresh_theme()

    def refresh_text(self) -> None:
        """Recompute date, facts, word, axis and accessible name."""
        take = self._take
        if self.axis_label is not None:
            self.axis_label.setText(tr("ui home axis"))
        if self.axis_duration is not None:
            self.axis_duration.setText(
                format_number(take.duration, 1) + " s" if take is not None else ""
            )
        if take is None:
            self.when.setText("")
            self.facts.setText("")
            self._word_text = ""
            self.setAccessibleName("")
            self.setToolTip("")
            self._sync_height()
            return
        when = moment_text(take.moment)
        facts = facts_text(take)
        self.when.setText(when)
        self.facts.setText(facts)
        self._word_text = tr("ui open take")
        if self._actionable:
            label = tr("ui open take label").format(when=when, facts=facts)
            self.setAccessibleName(label)
            self.setToolTip(label)
        else:
            self.setAccessibleName("")
            self.setToolTip("")
        self._sync_height()

    def refresh_theme(self) -> None:
        """Re-read the active palette tokens for the labels and the preview."""
        self.when.setStyleSheet(_caption_style(widgets.TEXT_FAINT))
        self.facts.setStyleSheet(_body_style(widgets.TEXT))
        self.word.setStyleSheet(_body_style(widgets.TEXT_DIM))
        font = self.word.font()
        font.setUnderline(True)
        self.word.setFont(font)
        if self.variant == "preview":
            for axis_label in (self.axis_start, self.axis_label, self.axis_duration):
                if axis_label is not None:
                    axis_label.setStyleSheet(_caption_style(widgets.TEXT_FAINT))
        self.preview.refresh_theme()
        self._sync_height()
        self.update()

    def enterEvent(self, event: QEnterEvent) -> None:
        super().enterEvent(event)
        self._hovered = self._actionable
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        self._hovered = False
        self.update()

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Return and Enter activate the row; Space keeps QAbstractButton's path."""
        if self._actionable and event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
        ):
            event.accept()
            self.click()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            if self._actionable and (self._hovered or self.isDown()):
                painter.fillRect(self.rect(), QColor(widgets.BG_SUNKEN))
            if self._actionable and self.hasFocus():
                pen = QPen(QColor(widgets.TEXT), 2, Qt.PenStyle.DashLine)
                pen.setDashPattern([4.0, 3.0])
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        finally:
            painter.end()


class WeekBlock(QWidget):
    """The latest practice week: a line in column A or a block in column B."""

    def __init__(
        self,
        variant: Literal["line", "block"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.variant = variant
        self._week: takes.WeekSummary | None = None
        self.rule: QFrame | None = None
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.title = _plain_label()
        self.figures = _plain_label()
        self.range = _plain_label()

        if variant == "line":
            layout = QHBoxLayout(self)
            _no_constraint(layout)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(widgets.SPACE_RELATED)
            for label in (self.title, self.figures, self.range):
                label.setSizePolicy(
                    _wrapping_policy(QSizePolicy.Policy.Preferred)
                )
            layout.addWidget(self.title)
            layout.addWidget(self.figures)
            layout.addStretch(1)
            layout.addWidget(self.range)
            self.range.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
        else:
            layout = QVBoxLayout(self)
            _no_constraint(layout)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            self.rule = _rule_frame("hairline", 1)
            layout.addWidget(self.rule)
            layout.addSpacing(widgets.SPACE_SECTION)
            layout.addWidget(self.title)
            layout.addSpacing(widgets.SPACE_RELATED)
            layout.addWidget(self.figures)
            layout.addSpacing(widgets.SPACE_TIGHT)
            layout.addWidget(self.range)

        self.set_week(None)

    def set_week(self, week: takes.WeekSummary | None) -> None:
        """Show the week, or hide the whole block (rule included) when None."""
        self._week = week
        self.refresh_text()
        self.refresh_theme()
        self.setVisible(week is not None)

    def refresh_text(self) -> None:
        """Recompute the single week title, its figures and its range."""
        self.title.setText(tr("ui week latest"))
        week = self._week
        if week is None:
            self.figures.setText("")
            self.range.setText("")
            return
        self.figures.setText(_week_figures_text(week))
        self.range.setText(week_range_text(week))

    def refresh_theme(self) -> None:
        """Re-read the active palette tokens for the block's labels and rule."""
        size = widgets.TYPE_BODY if self.variant == "line" else widgets.TYPE_SECTION
        self.title.setStyleSheet(widgets.display_title_style(size))
        self.figures.setStyleSheet(_body_style(widgets.TEXT))
        self.range.setStyleSheet(_caption_style(widgets.TEXT_FAINT))
        if self.rule is not None:
            self.rule.setStyleSheet(_rule_style(widgets.BORDER_SOFT))
        self.update()


class _HomeView(QWidget):
    """Shared construction helpers for the three complete home arrangements."""

    masthead_rule: QFrame
    deck_rule: QFrame
    footer_rule: QFrame
    title: QLabel
    subtitle: QLabel
    btn_live: QPushButton
    btn_file: QPushButton
    btn_finder: QPushButton
    hint: QLabel
    btn_settings: QPushButton
    privacy: QLabel
    take_rows: list[TakeRow]

    def __init__(
        self,
        *,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
        open_settings: Callable[[], None],
        open_take: Callable[[takes.TakeSummary], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._open_file = open_file
        self._start_live = start_live
        self._open_finder = open_finder
        self._open_settings = open_settings
        self._open_take = open_take
        self._hairline_rules: list[QFrame] = []
        self.take_rows = []

    def _new_rule(self, thickness: int, *, vertical: bool = False) -> QFrame:
        name = "masthead" if thickness > 1 else "hairline"
        rule = _rule_frame(name, thickness, vertical=vertical)
        if thickness == 1:
            self._hairline_rules.append(rule)
        return rule

    def _refresh_rules(self) -> None:
        self.masthead_rule.setStyleSheet(_rule_style(widgets.TEXT))
        for rule in self._hairline_rules:
            rule.setStyleSheet(_rule_style(widgets.BORDER_SOFT))

    def _build_stacked_masthead(self, layout: QVBoxLayout) -> None:
        self.masthead_rule = self._new_rule(2)
        layout.addWidget(self.masthead_rule)
        layout.addSpacing(widgets.SPACE_SECTION)
        self.title = _plain_label()
        self.title.setStyleSheet(widgets.display_title_style(widgets.TYPE_DISPLAY))
        self.title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.title)
        layout.addSpacing(widgets.SPACE_TIGHT)
        self.subtitle = _plain_label()
        self.subtitle.setStyleSheet(_subtitle_style())
        self.subtitle.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        layout.addWidget(self.subtitle)
        layout.addSpacing(widgets.SPACE_RELATED)
        self.deck_rule = self._new_rule(1)
        layout.addWidget(self.deck_rule)
        layout.addSpacing(widgets.SPACE_SECTION)

    def _build_invitation(self, layout: QVBoxLayout) -> None:
        self.btn_live = QPushButton("")
        self.btn_live.setMinimumHeight(48)
        self.btn_live.setMinimumWidth(0)
        self.btn_live.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_live.setIconSize(QSize(18, 18))
        self.btn_live.setIcon(widgets.waveform_icon(widgets.PLATE_INK, widgets.TEXT_FAINT))
        self.btn_live.setStyleSheet(widgets.action_button_style(primary=True))
        self.btn_live.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.clicked.connect(self._start_live)

        self.btn_file = QPushButton("")
        self.btn_file.setStyleSheet(widgets.link_button_style(ink=True))
        self.btn_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_file.clicked.connect(self._open_file)

        self.btn_finder = QPushButton("")
        self.btn_finder.setStyleSheet(widgets.link_button_style(ink=True))
        self.btn_finder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_finder.clicked.connect(self._open_finder)

        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(widgets.SPACE_RELATED)
        actions_row.addWidget(self.btn_file)
        actions_row.addWidget(self.btn_finder)
        actions_row.addStretch(1)
        layout.addWidget(self.btn_live, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addSpacing(widgets.SPACE_RELATED)
        layout.addLayout(actions_row)
        layout.addSpacing(widgets.SPACE_SECTION)

    def _build_hint(self, layout: QVBoxLayout) -> None:
        self.hint = _plain_label()
        self.hint.setStyleSheet(_caption_style(widgets.TEXT_DIM))
        self.hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.hint)

    def _build_footer(self, layout: QVBoxLayout) -> None:
        self.footer_rule = self._new_rule(1)
        layout.addWidget(self.footer_rule)
        layout.addSpacing(widgets.SPACE_RELATED)
        self.btn_settings = QPushButton("")
        self.btn_settings.setStyleSheet(widgets.link_button_style())
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.clicked.connect(self._open_settings)
        self.privacy = _plain_label()
        self.privacy.setStyleSheet(_caption_style(widgets.TEXT_FAINT))
        self.privacy.setSizePolicy(
            _wrapping_policy(QSizePolicy.Policy.Preferred)
        )
        self.privacy.setMaximumWidth(PRIVACY_MAX_WIDTH)
        self.privacy.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(widgets.SPACE_RELATED)
        footer_row.addWidget(self.btn_settings, 0)
        footer_row.addWidget(
            self.privacy, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        layout.addLayout(footer_row)

    def _refresh_common_texts(self) -> None:
        self.title.setText(tr("ui home title"))
        self.subtitle.setText(tr("ui app subtitle"))
        self.btn_live.setText(tr("ui sing live"))
        self.btn_file.setText(tr("ui open file"))
        self.btn_finder.setText(tr("ui finder button"))
        self.hint.setText(tr("ui drop hint"))
        self.btn_settings.setText(tr("ui settings button"))
        self.privacy.setText(tr("ui home privacy"))

    def _refresh_common_theme(self) -> None:
        self._refresh_rules()
        self.title.setStyleSheet(widgets.display_title_style(widgets.TYPE_DISPLAY))
        self.subtitle.setStyleSheet(_subtitle_style())
        self.btn_live.setStyleSheet(widgets.action_button_style(primary=True))
        self.btn_live.setIcon(widgets.waveform_icon(widgets.PLATE_INK, widgets.TEXT_FAINT))
        self.btn_file.setStyleSheet(widgets.link_button_style(ink=True))
        self.btn_finder.setStyleSheet(widgets.link_button_style(ink=True))
        self.hint.setStyleSheet(_caption_style(widgets.TEXT_DIM))
        self.btn_settings.setStyleSheet(widgets.link_button_style())
        self.privacy.setStyleSheet(_caption_style(widgets.TEXT_FAINT))


class StartView(_HomeView):
    """The first-run page: the invitation and its footer, with no archive block."""

    def __init__(
        self,
        *,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
        open_settings: Callable[[], None],
        open_take: Callable[[takes.TakeSummary], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            open_file=open_file,
            start_live=start_live,
            open_finder=open_finder,
            open_settings=open_settings,
            open_take=open_take,
            parent=parent,
        )
        layout = QVBoxLayout(self)
        _no_constraint(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._layout = layout
        self._build_stacked_masthead(layout)
        self._build_invitation(layout)
        self._build_hint(layout)
        layout.addStretch(1)
        self._build_footer(layout)
        self.retranslate()

    def set_archive(self, archive: takes.HomeArchive) -> None:
        """The first-run page prints no archive block."""
        del archive

    def retranslate(self) -> None:
        self._refresh_common_texts()

    def refresh_theme(self) -> None:
        self._refresh_common_theme()
        self.update()


class ColumnView(_HomeView):
    """Column A: stacked masthead, invitation, latest take, five rows and week."""

    recent_title: QLabel
    practice_rule: QFrame
    week_block: WeekBlock
    lead_row: TakeRow
    rows: list[TakeRow]

    def __init__(
        self,
        *,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
        open_settings: Callable[[], None],
        open_take: Callable[[takes.TakeSummary], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            open_file=open_file,
            start_live=start_live,
            open_finder=open_finder,
            open_settings=open_settings,
            open_take=open_take,
            parent=parent,
        )
        layout = QVBoxLayout(self)
        _no_constraint(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._layout = layout
        self._build_stacked_masthead(layout)
        self._build_invitation(layout)
        self._build_hint(layout)
        layout.addSpacing(widgets.SPACE_SECTION)
        self.practice_rule = self._new_rule(1)
        layout.addWidget(self.practice_rule)
        layout.addSpacing(widgets.SPACE_SECTION)
        self.recent_title = _plain_label()
        self.recent_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        self.week_block = WeekBlock("line")
        self.lead_row = TakeRow("lead", on_open=self._open_take)
        self.rows = [TakeRow("compact", on_open=self._open_take) for _ in range(5)]
        block_layout = QVBoxLayout()
        block_layout.setContentsMargins(0, 0, 0, 0)
        block_layout.setSpacing(widgets.SPACE_RELATED)
        block_layout.addWidget(self.recent_title)
        block_layout.addWidget(self.week_block)
        rows_layout = QVBoxLayout()
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(ROW_GAP)
        rows_layout.addWidget(self.lead_row)
        for row in self.rows:
            rows_layout.addWidget(row)
        block_layout.addLayout(rows_layout)
        layout.addLayout(block_layout)
        self.take_rows = [self.lead_row, *self.rows]
        layout.addStretch(1)
        self._build_footer(layout)
        self.retranslate()
        self.set_archive(takes.HomeArchive(takes=(), week=None))

    def set_archive(self, archive: takes.HomeArchive) -> None:
        """Place the newest take on the lead row and the next five below it."""
        self.lead_row.set_take(archive.takes[0] if archive.takes else None)
        for index, row in enumerate(self.rows):
            take = archive.takes[index + 1] if index + 1 < len(archive.takes) else None
            row.set_take(take)
        self.week_block.set_week(archive.week)

    def retranslate(self) -> None:
        self._refresh_common_texts()
        self.recent_title.setText(tr("ui recent takes"))
        self.week_block.refresh_text()
        for row in self.take_rows:
            row.refresh_text()

    def refresh_theme(self) -> None:
        self._refresh_common_theme()
        self.recent_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        self.week_block.refresh_theme()
        for row in self.take_rows:
            row.refresh_theme()
        self.update()


class SpreadView(_HomeView):
    """Column B: masthead row, invitation and preview left, five rows and week right."""

    latest_title: QLabel
    recent_title: QLabel
    practice_rule: QFrame
    rows_block: QWidget
    week_slot: QWidget
    week_slot_layout: QVBoxLayout
    week_block: WeekBlock
    lead_row: TakeRow
    rows: list[TakeRow]
    left_column: QWidget
    right_column: QWidget
    gutter_rule: QFrame
    columns_layout: QHBoxLayout

    def __init__(
        self,
        *,
        open_file: Callable[[], None],
        start_live: Callable[[], None],
        open_finder: Callable[[], None],
        open_settings: Callable[[], None],
        open_take: Callable[[takes.TakeSummary], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            open_file=open_file,
            start_live=start_live,
            open_finder=open_finder,
            open_settings=open_settings,
            open_take=open_take,
            parent=parent,
        )
        layout = QVBoxLayout(self)
        _no_constraint(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._layout = layout
        self.masthead_rule = self._new_rule(2)
        layout.addWidget(self.masthead_rule)
        layout.addSpacing(widgets.SPACE_SECTION)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(widgets.SPACE_RELATED)
        self.title = _plain_label()
        self.title.setStyleSheet(widgets.display_title_style(widgets.TYPE_DISPLAY))
        self.title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.subtitle = _plain_label()
        self.subtitle.setStyleSheet(_subtitle_style())
        self.subtitle.setSizePolicy(
            _wrapping_policy(QSizePolicy.Policy.Preferred)
        )
        self.subtitle.setMaximumWidth(440)
        self.subtitle.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        header.addWidget(self.title, 1)
        header.addWidget(
            self.subtitle, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        layout.addLayout(header)
        layout.addSpacing(widgets.SPACE_SECTION)
        self.deck_rule = self._new_rule(1)
        layout.addWidget(self.deck_rule)
        layout.addSpacing(widgets.SPACE_SECTION)

        self.columns_layout = QHBoxLayout()
        self.columns_layout.setContentsMargins(0, 0, 0, 0)
        self.columns_layout.setSpacing(0)

        self.left_column = _clear_host(QWidget(self))
        self.left_column.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        left_layout = QVBoxLayout(self.left_column)
        _no_constraint(left_layout)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        self._build_invitation(left_layout)
        self._build_hint(left_layout)
        left_layout.addSpacing(widgets.SPACE_SECTION)
        self.practice_rule = self._new_rule(1)
        left_layout.addWidget(self.practice_rule)
        left_layout.addSpacing(widgets.SPACE_SECTION)
        self.latest_title = _plain_label()
        self.latest_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        left_layout.addWidget(self.latest_title)
        left_layout.addSpacing(widgets.SPACE_RELATED)
        self.lead_row = TakeRow("preview", on_open=self._open_take)
        left_layout.addWidget(self.lead_row)
        left_layout.addStretch(1)

        self.right_column = _clear_host(QWidget(self))
        self.right_column.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        right_layout = QVBoxLayout(self.right_column)
        _no_constraint(right_layout)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.rows_block = _clear_host(QWidget(self.right_column))
        rows_layout = QVBoxLayout(self.rows_block)
        _no_constraint(rows_layout)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(0)
        self.recent_title = _plain_label()
        self.recent_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        rows_layout.addWidget(self.recent_title)
        rows_layout.addSpacing(widgets.SPACE_RELATED)
        self.rows = [TakeRow("compact", on_open=self._open_take) for _ in range(5)]
        compact_rows = QVBoxLayout()
        compact_rows.setContentsMargins(0, 0, 0, 0)
        compact_rows.setSpacing(ROW_GAP)
        for row in self.rows:
            compact_rows.addWidget(row)
        rows_layout.addLayout(compact_rows)
        right_layout.addWidget(self.rows_block)

        self.week_slot = _clear_host(QWidget(self.right_column))
        self.week_slot.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        self.week_slot_layout = QVBoxLayout(self.week_slot)
        _no_constraint(self.week_slot_layout)
        self.week_slot_layout.setContentsMargins(0, 0, 0, 0)
        self.week_slot_layout.setSpacing(0)
        self.week_block = WeekBlock("block")
        right_layout.addWidget(self.week_slot, 1)

        self.columns_layout.addWidget(self.left_column, 535)
        self.columns_layout.addSpacing(GUTTER)
        self.gutter_rule = self._new_rule(1, vertical=True)
        self.columns_layout.addWidget(self.gutter_rule)
        self.columns_layout.addSpacing(GUTTER)
        self.columns_layout.addWidget(self.right_column, 536)
        layout.addLayout(self.columns_layout, 1)

        self.take_rows = [self.lead_row, *self.rows]
        self._build_footer(layout)
        self._arrange_week_slot(week_first=False)
        self.retranslate()
        self.set_archive(takes.HomeArchive(takes=(), week=None))

    def _arrange_week_slot(self, *, week_first: bool) -> None:
        """Put the week at the top for one take, or at the bottom below rows."""
        while self.week_slot_layout.count():
            self.week_slot_layout.takeAt(0)
        if week_first:
            self.week_slot_layout.addWidget(self.week_block)
            self.week_slot_layout.addStretch(1)
        else:
            self.week_slot_layout.addStretch(1)
            self.week_slot_layout.addWidget(self.week_block)

    def set_archive(self, archive: takes.HomeArchive) -> None:
        """Place the newest take left, the next five right, and the week."""
        self.lead_row.set_take(archive.takes[0] if archive.takes else None)
        for index, row in enumerate(self.rows):
            take = archive.takes[index + 1] if index + 1 < len(archive.takes) else None
            row.set_take(take)
        self.week_block.set_week(archive.week)
        self.rows_block.setVisible(len(archive.takes) > 1)
        self._arrange_week_slot(week_first=len(archive.takes) <= 1)

    def retranslate(self) -> None:
        self._refresh_common_texts()
        self.latest_title.setText(tr("ui latest take"))
        self.recent_title.setText(tr("ui recent takes"))
        self.week_block.refresh_text()
        for row in self.take_rows:
            row.refresh_text()

    def refresh_theme(self) -> None:
        self._refresh_common_theme()
        self.latest_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        self.recent_title.setStyleSheet(
            widgets.display_title_style(widgets.TYPE_SECTION)
        )
        self.week_block.refresh_theme()
        for row in self.take_rows:
            row.refresh_theme()
        self.update()

"""Painted previews for the home page: a pitch contour or a miniature roll.

The widget owns no data: `core.takes` reads the report and the home views
place the preview. It paints ink only, with no background, grid or fill, so
the page keeps its paper. Colours are read from `widgets` when painting, so
a theme switch reaches the same points without caching the old palette.
"""

from __future__ import annotations

from typing import Literal

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ..core import takes
from . import widgets

_CONTOUR_LINE_WIDTH = 1.6
_CONTOUR_DOT_RADIUS = 1.5
_ROLL_MIN_BAR_WIDTH = 1.2
_ROLL_BAR_HEIGHT_IN_SEMITONES = 0.8
_ROLL_MIN_BAR_HEIGHT = 1.5
_ROLL_CORNER_RADIUS = 1.5
_PITCH_FLOOR = 21
_PITCH_CEILING = 108
_PITCH_MARGIN = 2


class TakePreview(QWidget):
    """A take's notes painted as a pitch curve or a miniature piano roll.

    The miniature variants have a fixed size; the contour follows the width
    of its column while keeping a fixed height. With no points the widget
    paints nothing and leaves its space transparent. `ink` selects the roll
    colour; passing the active TEXT or TEXT_DIM token keeps the bars in step
    with later theme switches, while any other colour is painted literally.
    """

    def __init__(
        self,
        mode: Literal["contour", "roll"],
        *,
        height: int,
        width: int | None = None,
        ink: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._width = width
        self._height = height
        self._ink = ink
        self._ink_role = self._token_role(ink)
        self._points: tuple[takes.TakePoint, ...] = ()
        self._duration = 0.0

        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        if width is not None:
            self.setFixedSize(width, height)
        else:
            self.setFixedHeight(height)
            self.setMinimumWidth(0)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )

    @staticmethod
    def _token_role(ink: str | None) -> Literal["text", "text_dim"] | None:
        """Remember when the caller passed a live palette token, not a paint.

        The row passes `widgets.TEXT` or `widgets.TEXT_DIM` when it builds a
        miniature. Comparing against the active tokens at that moment lets
        `refresh_theme` repaint with the new palette instead of freezing the
        colour that happened to be active on construction.
        """
        if ink is None:
            return None
        value = ink.lower()
        if value == widgets.TEXT.lower():
            return "text"
        if value == widgets.TEXT_DIM.lower():
            return "text_dim"
        return None

    def set_points(self, points: tuple[takes.TakePoint, ...], duration: float) -> None:
        """Show these notes over this duration; repaint on the next frame."""
        self._points = tuple(points)
        self._duration = duration
        self.update()

    def refresh_theme(self) -> None:
        """Schedule a repaint; paintEvent reads the active palette tokens."""
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        if not self._points or self.width() <= 0 or self.height() <= 0:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self._mode == "contour":
                self._paint_contour(painter)
            else:
                self._paint_roll(painter)
        finally:
            painter.end()

    def _time_span(self) -> float:
        last_end = max(point.end_s for point in self._points)
        return max(float(self._duration), last_end, 1e-9)

    def _pitch_span(self) -> tuple[float, float]:
        """The vertical axis: two semitones of margin, bounded to 21-108."""
        pitches = [
            min(max(point.midi, _PITCH_FLOOR), _PITCH_CEILING)
            for point in self._points
        ]
        low = max(_PITCH_FLOOR, min(pitches) - _PITCH_MARGIN)
        high = min(_PITCH_CEILING, max(pitches) + _PITCH_MARGIN)
        if high <= low:
            high = min(_PITCH_CEILING, low + 2)
            low = max(_PITCH_FLOOR, high - 2)
        return float(low), float(high)

    def _paint_contour(self, painter: QPainter) -> None:
        width = float(self.width())
        height = float(self.height())
        span = self._time_span()
        low, high = self._pitch_span()
        coordinates: list[tuple[float, float]] = []
        for point in self._points:
            pitch = min(max(point.midi, _PITCH_FLOOR), _PITCH_CEILING)
            middle = (point.start_s + point.end_s) / 2.0
            x = width * (middle / span)
            y = height - ((pitch - low) / (high - low)) * height
            coordinates.append((x, y))

        if len(coordinates) > 1:
            painter.setPen(
                QPen(
                    QColor(widgets.TEXT),
                    _CONTOUR_LINE_WIDTH,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(
                QPolygonF([QPointF(x, y) for x, y in coordinates])
            )

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(widgets.TEXT_DIM))
        radius = _CONTOUR_DOT_RADIUS
        for x, y in coordinates:
            painter.drawEllipse(
                QRectF(x - radius, y - radius, 2.0 * radius, 2.0 * radius)
            )

    def _roll_ink(self) -> str:
        if self._ink_role == "text":
            return widgets.TEXT
        if self._ink_role == "text_dim":
            return widgets.TEXT_DIM
        return self._ink or widgets.TEXT_DIM

    def _paint_roll(self, painter: QPainter) -> None:
        width = float(self.width())
        height = float(self.height())
        span = self._time_span()
        low, high = self._pitch_span()
        pitch_span = high - low
        bar_height = max(
            _ROLL_MIN_BAR_HEIGHT,
            height / pitch_span * _ROLL_BAR_HEIGHT_IN_SEMITONES,
        )
        bar_height = min(bar_height, height)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._roll_ink()))
        for point in self._points:
            start_x = width * (point.start_s / span)
            if start_x >= width:
                continue
            bar_width = max(
                _ROLL_MIN_BAR_WIDTH,
                width * ((point.end_s - point.start_s) / span),
            )
            pitch = min(max(point.midi, _PITCH_FLOOR), _PITCH_CEILING)
            center_y = height - ((pitch - low) / pitch_span) * height
            top = max(0.0, min(height - bar_height, center_y - bar_height / 2.0))
            radius = min(_ROLL_CORNER_RADIUS, bar_width / 2.0, bar_height / 2.0)
            painter.drawRoundedRect(
                QRectF(start_x, top, bar_width, bar_height), radius, radius
            )

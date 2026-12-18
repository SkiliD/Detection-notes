"""GUI library: the shared palette, its stylesheet, and the helpers every view uses.

The views themselves live by family: `roll` (the note grid and its axes and
table), `keyboard` (the piano), `panels` (waveform, results, error banner) and
`meters` (accuracy, tuning, level, live readout). The palette stays HERE and
every view reads it through this module (`widgets.ACCENT`), never a copy.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QIcon, QPaintEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QLabel,
    QPushButton,
    QStatusBar,
    QWidget,
)

from ..core.i18n import (
    format_number,
    note_display_pair,
    tr,
)
from ..core.intonation import IN_TUNE_CENTS
from ..core.reading_diff import ReadingComparison
from .qt_stubs import plot_item


def intonation_lines(summary: dict) -> list[str]:
    """The intonation report as display lines (the shared rendering).

    The results panel and the live feedback both call this with a
    `intonation.summarize` dict — the same share, the same tendency
    wording, the same register leans — so the singer's take-so-far line
    and the per-take report can never disagree about the words or the
    scale. The caller supplies the evidence; this only translates it.
    """
    if summary["in_tune_share"] is None:
        return []
    lines = [tr("ui intonation share").format(share=round(100.0 * summary["in_tune_share"]))]
    tendency = summary["tendency"]
    if tendency == "even":
        direction = tr("ui intonation even")
    elif tendency == "sharp":
        direction = tr("ui intonation sharp").format(cents=summary["mean_cents"])
    elif tendency == "flat":
        direction = tr("ui intonation flat").format(cents=summary["mean_cents"])
    else:
        direction = None
    if direction is not None:
        lines.append(tr("ui intonation tendency").format(dir=direction))
    band_names = {
        "low": tr("ui register low"),
        "mid": tr("ui register mid"),
        "high": tr("ui register high"),
    }
    register = summary.get("by_register") or {}
    rows = [
        tr("ui register lean").format(band=band_names[band], cents=register[band]["mean_cents"])
        for band in ("low", "mid", "high")
        if register.get(band) is not None
    ]
    if rows:
        lines.append(tr("ui intonation registers").format(rows=" · ".join(rows)))
    # The same question asked of the take's two halves: a singer who starts
    # flat and ends sharp has a take-wide mean of zero, so the line above
    # says "steady" and only this one tells her where the drift lives.
    position = summary.get("by_position") or {}
    half_names = {"start": tr("ui position start"), "end": tr("ui position end")}
    rows = [
        tr("ui position lean").format(half=half_names[half], cents=position[half]["mean_cents"])
        for half in ("start", "end")
        if position.get(half) is not None
    ]
    if rows:
        lines.append(tr("ui intonation position").format(rows=" · ".join(rows)))
    # The position line names the two ends; when both back a trend, the drift
    # line gives its rate. It renders `summarize`'s robust slope and formats
    # the numbers — the measurement itself stays in the core.
    drift = summary.get("drift")
    if drift:
        lines.append(
            tr("ui intonation drift").format(
                slope=format_number(drift["slope_cents_per_s"], 1, sign=True),
                start=format_number(drift["start_cents"], 0, sign=True),
                end=format_number(drift["end_cents"], 0, sign=True),
            )
        )
    return lines


class WrappingStatusBar(QStatusBar):
    """The window's status line, showing the WHOLE message instead of clipping it.

    QStatusBar paints its temporary message on one line and lets the rest run
    past the right edge. A take-ready line carries the key's qualifiers and can
    outgrow a 900 px window, so this bar keeps the message in a word-wrapped
    label and grows by the lines the text needs. The native temporary message
    stays EMPTY: keeping it would paint a second, clipped copy behind the label.
    `currentMessage`, timeouts and `messageChanged` keep their public behaviour.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._message = ""
        self._clear_timer = QTimer(self)
        self._clear_timer.setSingleShot(True)
        self._clear_timer.timeout.connect(self.clearMessage)
        self.message_label = QLabel("", self)
        self.message_label.setObjectName("statusMessage")
        self.message_label.setWordWrap(True)
        self.message_label.setTextFormat(pg.QtCore.Qt.TextFormat.PlainText)
        # A permanent widget survives the bar's own temporary-message layout,
        # and the stretch gives it the whole width so wrapping starts where
        # the bar ends.
        self.addPermanentWidget(self.message_label, 1)

    def showMessage(self, message: str, timeout: int = 0) -> None:
        """Show a message in the label, never in Qt's one-line temp slot."""
        self._clear_timer.stop()
        changed = message != self._message
        self._message = message
        self.message_label.setText(message)
        self.message_label.updateGeometry()
        self.updateGeometry()
        if timeout > 0:
            self._clear_timer.start(timeout)
        if changed:
            self.messageChanged.emit(message)

    def clearMessage(self) -> None:
        """Clear the label and the message the window exposes."""
        self._clear_timer.stop()
        if not self._message:
            return
        self._message = ""
        self.message_label.clear()
        self.updateGeometry()
        self.messageChanged.emit("")

    def currentMessage(self) -> str:
        """The message the label is showing (the native slot is empty)."""
        return self._message


def flatten_sections(widget: QWidget) -> None:
    """A QGroupBox is a section, not a card: remove its native frame.

    The QSS draws the hairline; `border: none` alone does not remove the
    native QGroupBox frame in every style, so every page builder calls this
    one policy instead of repeating the loop.
    """
    for box in widget.findChildren(QGroupBox):
        box.setFlat(True)


class InkComboBox(QComboBox):
    """A combo whose only chrome is its field and one drawn chevron.

    The platform drop-down paints a square button over the field's soft
    corner (and, on this machine's style, a strip that reads as a scroll
    bar). Hiding that button and drawing one ink chevron keeps the field
    one object in both palettes; the 22 px drop-down area still opens it.
    """

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        super().paintEvent(event)
        from PyQt6.QtCore import QPointF, Qt
        from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(
                QPen(
                    QColor(TEXT if self.isEnabled() else TEXT_FAINT),
                    1.6,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            x = self.width() - 18
            y = self.height() / 2 - 2
            chevron = QPainterPath()
            chevron.moveTo(QPointF(x, y))
            chevron.lineTo(QPointF(x + 4, y + 4))
            chevron.lineTo(QPointF(x + 8, y))
            painter.drawPath(chevron)
        finally:
            painter.end()


def page_scroll(content: "pg.QtWidgets.QWidget") -> "pg.QtWidgets.QScrollArea":
    """Wrap a page's whole content in the app's ONE vertical scroll surface.

    A page that stacks sections (home, live, finder) must stay usable in a
    WINDOWED window, and a page's own minimum must not decide the window's
    height (a long unwrapped hint line can pin the window taller than a
    scaled laptop screen offers).

    The content keeps its own layout and stretches to fill the viewport
    when it fits (the live roll and staff must keep growing with the
    window); when it does not, this surface scrolls instead of clipping.
    The horizontal bar stays as a LAST resort rather than hidden: no
    control may become unreachable. The results page keeps its own two
    surfaces — its controls column scrolls independently of the roll.
    """
    flatten_sections(content)
    area = pg.QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(pg.QtWidgets.QScrollArea.Shape.NoFrame)
    area.setWidget(content)
    return area


# Confidence color ramp (terracotta -> warm sand), in the palette's own
# warm family: a confident note reads as parchment, a weak one as a warning,
# and the SELECTED note turns copper — never the other way round.
LOW_COLOR = (198, 118, 104)
HIGH_COLOR = (216, 199, 168)
SILENCE_COLOR = (138, 152, 172)
MATCH_COLOR = (169, 200, 179)
MISMATCH_COLOR = (216, 135, 124)
AMBER_COLOR = (217, 184, 120)
CENTER_CENTS = IN_TUNE_CENTS  # in tune (green) — the scale intonation.py owns
NEAR_CENTS = 25.0  # <= 25 cents: close (amber); beyond = red


def cents_deviation(midi_float: float) -> float:
    """Deviation of a continuous pitch from its nearest piano note, in cents."""
    return (midi_float - round(midi_float)) * 100.0


def tuning_color(cents: float | None) -> tuple[int, int, int]:
    """Green/amber/red for a cents deviation — the tuning meter's palette.

    Shared by the TuningMeter needle and the live piano key, so both
    feedbacks read the same scale.
    """
    if cents is None:
        return MISMATCH_COLOR
    a = abs(cents)
    if a <= CENTER_CENTS:
        return MATCH_COLOR
    if a <= NEAR_CENTS:
        return AMBER_COLOR
    return MISMATCH_COLOR


def tuning_advice(cents: float) -> str:
    """One-line intonation verdict for a cents deviation.

    The SAME scale `tuning_color` paints: on the note, watch it, or sit
    noticeably off. Shared so the report's global offset and the note
    finder's live reading can never disagree about what "in tune" means.
    """
    if abs(cents) <= CENTER_CENTS:
        return tr("ui tuning ok")
    direction = tr("ui tuning sharp") if cents > 0 else tr("ui tuning flat")
    if abs(cents) <= NEAR_CENTS:
        return tr("ui tuning slightly off").format(dir=direction)
    return tr("ui tuning off").format(dir=direction, cents=cents)


# Colors per note figure (keys match the figure names produced by figures.py)
FIGURE_COLORS = {
    "ronde": (240, 240, 160),
    "blanche": (120, 220, 220),
    "noire": (120, 180, 255),
    "croche": (170, 140, 255),
    "double-croche": (255, 140, 200),
    "triolet": (255, 190, 120),
    "pointée": (200, 200, 200),
}
UNCLASSIFIED_COLOR = (120, 120, 130)

# The live-vs-final comparison overlay: the FINAL reading drawn BESIDE the
# captured one (a translucent wash where the two readings agree, the solid
# accent where the offline pass moved the note, so the eye lands on the
# differences first). The copper accent follows the application palette;
# opacity separates the captured and finalized readings.
COMPARE_FILL = (217, 167, 108, 70)
COMPARE_MOVED_FILL = (217, 167, 108, 190)

# The re-analysis diff overlay: the previous reading stays blue, while the
# changed and near-rounding marks use high-contrast warm colors.
GHOST_FILL = (90, 130, 200, 60)
GHOST_CHANGED_FILL = (230, 160, 60, 200)
GHOST_NEAR_FILL = (230, 190, 60, 160)


def figure_color(figure: str | None) -> tuple:
    """Color for a figure name (fall back to a generic gray when unknown)."""
    if not figure:
        return UNCLASSIFIED_COLOR + (200,)
    if figure.startswith("triolet"):
        key = "triolet"
    elif figure.endswith("pointée"):
        key = "pointée"
    else:
        key = figure
    return FIGURE_COLORS.get(key, UNCLASSIFIED_COLOR) + (210,)


def reading_diff_rows(comparison: ReadingComparison) -> list[str]:
    """The before/after diff as text rows, one per non-stable pair/note.

    Shared by the results page's details view and the diff panel: both render
    the SAME rows, so a retranslation cannot diverge between them. The
    comparison object comes from `core.reading_diff`; this renders, never
    re-derives.
    """
    rows: list[str] = []
    for pair in comparison.pairs:
        if pair.status == "stable":
            continue
        reasons = ", ".join(tr(f"diff reason {reason}") for reason in pair.reasons) or "—"
        rows.append(
            tr("ui diff pair row").format(
                i=pair.before.index + 1,
                before=note_display_pair(pair.before.midi),
                after=note_display_pair(pair.after.midi),
                status=tr(f"diff status {pair.status}"),
                reasons=reasons,
            )
        )
    for note in comparison.missing:
        rows.append(
            tr("ui diff missing row").format(
                i=note.index + 1,
                before=note_display_pair(note.midi),
                status=tr("diff status missing"),
            )
        )
    for note in comparison.added:
        rows.append(
            tr("ui diff added row").format(
                i=note.index + 1,
                after=note_display_pair(note.midi),
                status=tr("diff status added"),
            )
        )
    return rows


def render_driver_effects(label: QLabel, flagged: bool) -> None:
    """Show the "driver may have processed this capture" note, or hide it.

    Shared verbatim by the calibration card, the finder page and the live
    page — one owner for the text key and the visibility rule.
    """
    label.setText(tr("ui input device effects") if flagged else "")
    label.setVisible(flagged)


def render_note_audition(
    label: QLabel, stop_button: QPushButton, fact: tuple[int, int, int] | None
) -> None:
    """Render the one-note audition readout, shared by the live and results pages.

    The page owns the two widgets and the `_note_audition` fact; the rendering
    is identical on both pages — visibility plus the localized label, with
    the stop action kept at its permanent place in the page's ONE focus
    order, so Qt skips it while hidden and showing/hiding never relinks the
    chain. A plain function, not a mixin: the pages' MRO stays QWidget-only.
    """
    label.setVisible(fact is not None)
    stop_button.setVisible(fact is not None)
    if fact is not None:
        index, midi, count = fact
        label.setText(
            tr("ui piano audition label").format(
                note=note_display_pair(midi), i=index + 1, n=count
            )
        )



def ink_plot(widget: pg.PlotWidget) -> None:
    """Give a plot's hand-painted words the ACTIVE theme's inks.

    pyqtgraph paints its tick strings and axis titles itself, from the
    `foreground` config option, whose default ('d') is a fixed grey (#969696)
    whatever the palette — measured 2.62:1 on the light page and 2.41:1 on its
    sunken surface, the same blind spot the web roll's canvas words had, because
    no stylesheet reaches them. Every plot that draws words runs through this
    one function, so a view cannot answer the question differently.
    """
    item = plot_item(widget)
    for name in ("left", "bottom"):
        axis = item.getAxis(name)
        axis.setPen(pg.mkPen(BORDER))
        axis.setTextPen(pg.mkPen(TEXT_DIM))












# --- the mic level bar, shared by the live page and the finder ---------------

LEVEL_GATE_COLOR = "#D8877C"  # the silence gate, drawn where it lives
# The level bar's full scale (block RMS): a sung voice close to the mic lands
# 0.05..0.3, so 0.20 keeps the useful range in the left two thirds and clipping
# a shout is honest.
LEVEL_FULL_SCALE = 0.20


def level_bar_style() -> str:
    """Frame the mic level meter with the current surface and border colors."""
    return f"background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 2px;"




# Typography carries most of the window's character: a humanist UI face for
# text and a serif for section titles, so the app reads like a printed score
# rather than a dashboard of cards. Families are resolved once against what
# the machine actually has (a wrist of candidates, one fallback), because a
# QSS naming a missing family silently exchanges it for the system default.
UI_FONT_CANDIDATES = (
    "Segoe UI",
    "Inter",
    "Aptos",
    "Helvetica Neue",
    "Noto Sans",
    "DejaVu Sans",
    "Arial",
)
DISPLAY_FONT_CANDIDATES = (
    "Georgia",
    "Iowan Old Style",
    "Palatino Linotype",
    "Charter",
    "Noto Serif",
    "DejaVu Serif",
    "Times New Roman",
)

THEMES = ("dark", "light")

# Four type sizes, and only four: a caption, body copy, a section title and
# the one display line. Every page and every inline style reads these
# constants, so a new label cannot add a fifth size by accident.
TYPE_CAPTION = 9.0
TYPE_BODY = 11.0
TYPE_SECTION = 16.0
TYPE_DISPLAY = 28.0
TYPE_SCALE = (TYPE_CAPTION, TYPE_BODY, TYPE_SECTION, TYPE_DISPLAY)

# Four spacing steps, and only four: tight inside a group, related between
# blocks, a section's air and the page's own pause. Layout code reads these,
# so a new gap cannot add a fifth value by accident; the window margin
# (`home_page.PAGE_MARGIN`) is the edge of the sheet, not a step.
SPACE_TIGHT = 6
SPACE_RELATED = 12
SPACE_SECTION = 18
SPACE_PAGE = 24
SPACE_SCALE = (SPACE_TIGHT, SPACE_RELATED, SPACE_SECTION, SPACE_PAGE)

# One soft corner for every control (and the one-filled plate): a modern
# object, not a 2 px rectangle. The cards and instrument strips keep their
# 2 px sheet edge; the docs state that split.
CONTROL_RADIUS = 8

# The plate is the page's ONE PLATE (the bright accent still marks the current
# choice and the take): its fill comes from the palette, its two deeper states
# and the ivory label that rides on all three are hand-picked and measured (an
# accent derivative went flat, and the light hover once read 3.58:1 against the
# page ink). Named here so the contrast test measures them instead of trusting
# a literal in the style.
PLATE_STATES = {
    "dark": {"hover": "#8A4F23", "pressed": "#743F1B"},
    "light": {"hover": "#8A4F23", "pressed": "#743F1B"},
}

# ONE source of truth for both palettes: the token constants below and
# `theme_colors()` both read it. `set_theme` re-assigns the constants on every
# switch (and once at import), so a literal written beside them drifts from
# the palette actually painted — the import-time defaults once read
# BG_SUNKEN #0C1421 while the dark palette paints #0D1218.
PALETTES = {
    "dark": {
        "accent": "#D9A76C",
        "plate": "#9C5D29",
        "plate_ink": "#FFF8EC",
        "bg_app": "#111827",
        "bg_card": "#202B3A",
        "bg_sunken": "#0D1218",
        "border": "#7A6749",
        "border_soft": "#3A332B",
        "text": "#F4EFE6",
        "text_dim": "#C9C2B3",
        "text_faint": "#A79E8C",
        "accent_soft": "#3B3226",
        "note_text": "#E9C99B",
        "key_white": "#F1EADB",
        "key_black": "#101924",
        "key_label": "#5A5347",
    },
    "light": {
        "accent": "#8A5A24",
        "plate": "#9C5D29",
        "plate_ink": "#FFF8EC",
        "bg_app": "#F5F1E8",
        "bg_card": "#FFFCF4",
        "bg_sunken": "#F1E7D5",
        "border": "#B0844F",
        "border_soft": "#E3D3B8",
        "text": "#241E17",
        "text_dim": "#544B40",
        "text_faint": "#6C6152",
        "accent_soft": "#F0E2CC",
        "note_text": "#7A4E1C",
        # a piano keyboard is ivory and ebony in BOTH themes: what changes
        # is the paper behind it, never the keys themselves
        "key_white": "#FBF7EF",
        "key_black": "#1C2430",
        "key_label": "#6A5F50",
    },
}


def theme_colors(name: str) -> dict[str, str]:
    """Return the semantic palette for one supported application theme."""
    if name not in THEMES:
        raise ValueError(f"unknown theme: {name}")
    return dict(PALETTES[name])


# Application-wide QSS: night-blue surfaces, ivory text, copper accent.
# The three semantic verdict colors (in tune / close / off) keep their own
# scale — a note's intonation is MEASURED, not decorative.
_DARK = PALETTES["dark"]
ACCENT = _DARK["accent"]
PLATE = _DARK["plate"]
PLATE_INK = _DARK["plate_ink"]
ERROR_BG = "#5c2522"
ERROR_TEXT = "#ffe5df"
ERROR_BORDER = "#E08D80"
BG_APP = _DARK["bg_app"]
BG_CARD = _DARK["bg_card"]
BG_SUNKEN = _DARK["bg_sunken"]
BORDER = _DARK["border"]
BORDER_SOFT = _DARK["border_soft"]
TEXT = _DARK["text"]
TEXT_DIM = _DARK["text_dim"]
TEXT_FAINT = _DARK["text_faint"]
ACCENT_SOFT = _DARK["accent_soft"]
NOTE_TEXT_COLOR = _DARK["note_text"]
KEY_WHITE = _DARK["key_white"]
KEY_BLACK = _DARK["key_black"]
KEY_LABEL = _DARK["key_label"]
# The splitter's grab target, in px. `setHandleWidth` owns the GEOMETRY: a QSS
# `width` alone shrank the handle to 5 px on a 12 px splitter (measured), so the
# rule below paints the surface this number sizes.
SPLITTER_HANDLE_WIDTH = 12
STYLESHEET = ""
HINT_STYLE = ""


_ACTIVE_THEME = "dark"
_UI_FONT_FAMILY: str | None = None
_DISPLAY_FONT_FAMILY: str | None = None


def ui_font_family() -> str:
    """The first installed UI face, resolved once a font database exists."""
    global _UI_FONT_FAMILY
    if _UI_FONT_FAMILY is None:
        _UI_FONT_FAMILY = _installed_family(UI_FONT_CANDIDATES)
    return _UI_FONT_FAMILY or UI_FONT_CANDIDATES[-1]


def display_font_family() -> str:
    """The first installed serif for section titles."""
    global _DISPLAY_FONT_FAMILY
    if _DISPLAY_FONT_FAMILY is None:
        _DISPLAY_FONT_FAMILY = _installed_family(DISPLAY_FONT_CANDIDATES)
    return _DISPLAY_FONT_FAMILY or DISPLAY_FONT_CANDIDATES[-1]


def _installed_family(candidates: tuple[str, ...]) -> str | None:
    """The first candidate the font database knows, or None before Qt exists.

    `widgets` builds its stylesheet at import time, before any QApplication
    exists. Answering None there (rather than caching the fallback) keeps the
    real resolution for the first rebuild, which `set_theme` runs at startup.
    """
    from PyQt6.QtGui import QFontDatabase
    from PyQt6.QtWidgets import QApplication

    if QApplication.instance() is None:
        return None
    installed = set(QFontDatabase.families())
    return next((name for name in candidates if name in installed), None)


def display_title_style(size_pt: float = TYPE_SECTION, color: str | None = None) -> str:
    """Style a page title in the serif face, at one of the four type sizes."""
    return (
        f'font-family: "{display_font_family()}";'
        f" font-size: {size_pt:g}pt; color: {color or TEXT};"
    )


def set_theme(name: str) -> None:
    """Select the color tokens used when Qt repaints the shared views."""
    global _ACTIVE_THEME
    if name not in THEMES:
        raise ValueError(f"unknown theme: {name}")
    _ACTIVE_THEME = name
    _apply_theme_tokens()


def current_theme() -> str:
    return _ACTIVE_THEME


def _apply_theme_tokens() -> None:
    """Refresh shared tokens and hand-drawn view colors for the active theme."""
    global ACCENT, PLATE, PLATE_INK, BG_APP, BG_CARD, BG_SUNKEN, BORDER, BORDER_SOFT
    global TEXT, TEXT_DIM, TEXT_FAINT, ACCENT_SOFT, NOTE_TEXT_COLOR
    global KEY_WHITE, KEY_BLACK, KEY_LABEL
    global GHOST_FILL, GHOST_CHANGED_FILL, GHOST_NEAR_FILL, STYLESHEET, HINT_STYLE
    from . import staff

    colors = theme_colors(_ACTIVE_THEME)
    ACCENT = colors["accent"]
    PLATE = colors["plate"]
    PLATE_INK = colors["plate_ink"]
    BG_APP = colors["bg_app"]
    BG_CARD = colors["bg_card"]
    BG_SUNKEN = colors["bg_sunken"]
    BORDER = colors["border"]
    BORDER_SOFT = colors["border_soft"]
    TEXT = colors["text"]
    TEXT_DIM = colors["text_dim"]
    TEXT_FAINT = colors["text_faint"]
    ACCENT_SOFT = colors["accent_soft"]
    NOTE_TEXT_COLOR = colors["note_text"]
    KEY_WHITE = colors["key_white"]
    KEY_BLACK = colors["key_black"]
    KEY_LABEL = colors["key_label"]
    if _ACTIVE_THEME == "light":
        GHOST_FILL = (90, 130, 200, 80)
        GHOST_CHANGED_FILL = (173, 105, 0, 210)
        GHOST_NEAR_FILL = (173, 130, 0, 180)
    else:
        GHOST_FILL = (90, 130, 200, 60)
        GHOST_CHANGED_FILL = (230, 160, 60, 200)
        GHOST_NEAR_FILL = (230, 190, 60, 160)
    staff.set_theme(_ACTIVE_THEME)
    # A hint is a sentence under the take, not a card inside it: no fill and
    # no rounded field, so it cannot compete with the task sections.
    HINT_STYLE = f"color: {TEXT_DIM}; font-size: {TYPE_CAPTION:g}pt;"
    STYLESHEET = _stylesheet()


def action_button_style(primary: bool = False) -> str:
    """Shared style for the take-off actions (primary = copper plate).

    The primary action is a compact, soft-cornered copper plate carrying an
    ivory label, not a gradient pill stretched across the measure: a button
    the hand reads as one object, not as a banner. The plain action is the
    same shape in the page's own card and ink.
    """
    if primary:
        plate = PLATE
        hover = PLATE_STATES[_ACTIVE_THEME]["hover"]
        pressed = PLATE_STATES[_ACTIVE_THEME]["pressed"]
        # A copper plate still needs an edge to sit on, but the rim is a
        # whisper: a heavy two-tone bevel on a 48 px plate reads as a toy.
        hi = _blend(plate, "#FFFFFF", 0.12)
        lo = _blend(plate, "#000000", 0.12)
        return (
            f"QPushButton {{ background: {plate}; color: {PLATE_INK};"
            f"  font-size: {TYPE_BODY:g}pt; font-weight: 500; padding: 10px 22px;"
            "  border: 2px solid transparent;"
            f"  border-top-color: {hi}; border-bottom-color: {lo};"
            f"  border-radius: {CONTROL_RADIUS}px; }}"
            f"QPushButton:hover {{ background: {hover}; border-color: {hover};"
            f"  color: {PLATE_INK}; }}"
            # The label sinks 1 px under the press: padding-top +1 and
            # padding-bottom -1, so the plate keeps its height and the
            # gesture is felt without moving anything around it.
            f"QPushButton:pressed {{ background: {pressed}; padding: 11px 22px 9px;"
            f"  border-top-color: {lo}; border-bottom-color: {hi}; }}"
            # the ring is the plate's own ink: a copper ring on a copper plate
            # would disappear at exactly the moment focus matters
            f"QPushButton:focus {{ border: 2px dashed {PLATE_INK}; }}"
            f"QPushButton:disabled {{ background: transparent; color: {TEXT_FAINT};"
            f"  border: 2px solid {BORDER_SOFT}; }}"
        )
    edge_high = _blend(BORDER_SOFT, TEXT, 0.16)
    edge_low = _blend(BORDER_SOFT, BG_APP, 0.5)
    return (
        f"QPushButton {{ font-size: {TYPE_BODY:g}pt; padding: 9px 22px;"
        f"  border: 1px solid {BORDER_SOFT}; border-top-color: {edge_high};"
        f"  border-bottom-color: {edge_low}; border-radius: 8px;"
        f"  background: {BG_CARD}; }}"
        f"QPushButton:hover {{ border-color: {TEXT}; color: {TEXT};"
        f"  background: {BG_SUNKEN}; }}"
        f"QPushButton:pressed {{ background: {BG_SUNKEN}; padding: 10px 22px 8px;"
        f"  border-top-color: {edge_low}; border-bottom-color: {edge_high}; }}"
        f"QPushButton:focus {{ border: 2px dashed {TEXT}; }}"
        f"QPushButton:disabled {{ color: {TEXT_FAINT}; border-color: {BORDER_SOFT};"
        f"  background: transparent; }}"
    )


def link_button_style(ink: bool = False) -> str:
    """Style a navigation or disclosure row as a quiet text link.

    Opening another file or unfolding the details is a way OUT of the
    current task, not a second action on it: a bordered button gave four
    full-width rows the same weight as the one the singer must press.

    `ink`: the home page's two take-offs lead INTO the task the plate asks
    for, so they wear the page's own ink instead of the footnote grey, and
    gain the line the page's links act through under the pointer; a way OUT
    keeps the dim word and steps to ink there.
    """
    rest = TEXT if ink else TEXT_DIM
    line = " text-decoration: underline;" if ink else ""
    return (
        "QPushButton { background: transparent; border: none; padding: 5px 2px;"
        f"  min-height: 24px; color: {rest}; font-size: {TYPE_BODY:g}pt; }}"
        f"QPushButton:hover {{ color: {TEXT};{line} }}"
        f"QPushButton:checked {{ color: {TEXT}; font-weight: 600; }}"
        f"QPushButton:focus {{ border: 2px dashed {TEXT}; }}"
        f"QPushButton:disabled {{ color: {TEXT_FAINT}; }}"
    )


def quiet_button_style() -> str:
    """Shared style for the dialog's secondary controls.

    Settings and follow-ups are not take-off actions, but they are still
    buttons: a soft filled field with an ink label reads as one object, while
    the plate keeps the only copper on the screen.
    """
    return (
        f"QPushButton {{ font-size: {TYPE_BODY:g}pt; font-weight: 500;"
        f"  padding: 8px 16px; border-radius: {CONTROL_RADIUS}px;"
        f" border: 1px solid {BORDER_SOFT}; background: {BG_CARD}; color: {TEXT}; }}"
        f"QPushButton:hover {{ border-color: {TEXT}; color: {TEXT};"
        f"  background: {BG_SUNKEN}; }}"
        # The same 1 px sink as the action buttons: a quiet control is still a
        # control, and the hand learns one press everywhere.
        f"QPushButton:pressed {{ padding: 9px 16px 7px; }}"
        # The ring pays for its extra edge out of the padding, so a quiet
        # control never grows (or shifts the row) when the keyboard reaches it.
        f"QPushButton:focus {{ border: 2px dashed {TEXT}; padding: 7px 15px; }}"
        f"QPushButton:disabled {{ color: {TEXT_FAINT}; background: transparent; }}"
    )


def take_row_style() -> str:
    """Flat take-row button: TakeRow paints its own hover, press and ring.

    The shared button sheet normally draws its own field, edge and press
    sink; the archive row instead paints those states itself so the focus
    ring and the 1 px sink never change the row's geometry.
    """
    return (
        "QPushButton { background: transparent; border: 0; padding: 0; text-align: left; } "
        "QPushButton:disabled { background: transparent; }"
    )


def waveform_icon(ink: str, disabled_ink: str | None = None) -> QIcon:
    """Draw the primary plate's voice mark from the palette's own ink.

    A microphone glyph needs a cradle, a stem and a foot inside 16 px, and at
    that size it reads as a trophy on one machine and a lamp on the next. The
    voice mark is three bars instead: the same drawing at every size, legible
    at 18 px, and quiet (TEXT_FAINT) when the plate is disabled.
    """
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap

    def draw(color: str) -> QPixmap:
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(
                QPen(
                    QColor(color),
                    7.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            for x, height in ((17, 14), (32, 30), (47, 20)):
                painter.drawLine(
                    QPointF(x, 32 - height / 2),
                    QPointF(x, 32 + height / 2),
                )
        finally:
            painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(draw(ink), QIcon.Mode.Normal)
    icon.addPixmap(draw(disabled_ink or ink), QIcon.Mode.Disabled)
    return icon


def theme_stylesheet() -> str:
    """The current complete stylesheet, rebuilt from the active palette."""
    return STYLESHEET


def _blend(color: str, toward: str, weight: float) -> str:
    """Blend `color` toward `toward` by `weight` (0..1).

    The controls' bevel is DERIVED from the palette instead of a pair of
    hand-picked greys: fixed edges looked right in one theme and turned into
    two foreign lines in the other. Deriving them also keeps the sheet free of
    gradients, which the flat shell refuses.
    """
    from PyQt6.QtGui import QColor

    start = QColor(color)
    end = QColor(toward)
    return QColor(
        round(start.red() + (end.red() - start.red()) * weight),
        round(start.green() + (end.green() - start.green()) * weight),
        round(start.blue() + (end.blue() - start.blue()) * weight),
    ).name()


def _stylesheet_base() -> str:
    """The window, labels and shared section rules every page sits on."""
    return f"""QMainWindow, QWidget {{
    background: {BG_APP}; color: {TEXT};
    font-family: "{ui_font_family()}"; font-size: {TYPE_BODY:g}pt;
}}
QLabel {{ color: {TEXT}; background: transparent; }}
/* Section rules: `#masthead` carries the weight of a page's top rule, and
   `#hairline` separates the blocks inside it. Named here so a theme switch
   repaints them with everything else. */
QFrame#masthead {{ background: {TEXT}; border: none; }}
QFrame#hairline {{ background: {BORDER_SOFT}; border: none; }}"""


def _stylesheet_buttons(edge_high: str, edge_low: str) -> str:
    """The shared button family: a flat bevel, press sink and focus ring."""
    return f"""/* Buttons are TACTILE without a gradient: a lit top edge, a grounded bottom
   edge, a warm copper wash on hover. That bevel INVERTS on :pressed, so the
   control sinks under the click instead of only changing colour; without it a
   flat rectangle reads as a picture of a button. */
QPushButton {{
    background: {BG_CARD}; color: {TEXT};
    border: 1px solid {BORDER_SOFT};
    border-top-color: {edge_high};
    border-bottom-color: {edge_low};
    border-radius: {CONTROL_RADIUS}px;
    padding: 6px 14px;
    font-weight: 500;
}}
QPushButton:hover {{ background: {BG_SUNKEN}; border-color: {TEXT}; }}
QPushButton:pressed {{
    background: {BG_SUNKEN};
    /* The label sinks 1 px: the padding moved, it never grew, so the button
       keeps its box and nothing around it moves. */
    padding: 7px 14px 5px;
    border-top-color: {edge_low};
    border-bottom-color: {edge_high};
}}
QPushButton:checked {{ background: {BG_SUNKEN}; border-color: {TEXT}; }}
QPushButton:focus {{ border: 2px dashed {TEXT}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; border-color: {BORDER_SOFT}; }}
QPushButton:flat {{ border: none; background: transparent; }}"""


def _stylesheet_sliders_and_checks() -> str:
    """Sliders and check boxes: the groove, the 24 px target and its ring."""
    return (
        f"""QSlider::groove:horizontal {{ height: 3px; background: {BG_SUNKEN}; """
        f"""border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {TEXT_DIM}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 12px; height: 12px; margin: -5px 0; border-radius: 6px;
    background: {TEXT}; border: 1px solid {BORDER};
}}
QSlider::handle:horizontal:hover {{ background: {TEXT_DIM}; }}
QCheckBox, QSpinBox {{ color: {TEXT}; background: transparent; }}
/* The click target is the whole label, not the 14 px indicator — the page's
   file input has the same shape (a hidden field, its label is the target). */
QCheckBox {{ min-height: 24px; }}
/* The ring's 2 px are reserved in BOTH states, so taking focus swaps a
   transparent edge for the dashed one instead of adding one: 20 px of body
   plus those two edges is the same 24 px target either way. */
QSlider {{ border: 2px solid transparent; min-height: 20px; }}
QCheckBox:hover {{ color: {TEXT}; }}"""
    )


def _stylesheet_fields_and_focus() -> str:
    """The shared focus ring plus combo boxes, line edits, text areas and spins."""
    return (
        f"""/* Every family that can take keyboard focus draws the SAME ring: 2 px of
   ink, dashed so it reads as focus rather than as the control's edge, and
   measured at 3:1 against the surface behind it (WCAG 1.4.11). A family that
   gains a focus rule here is one the Tab chain can never leave blind. */
QCheckBox:focus, QSlider:focus, QTableWidget:focus {{
    border: 2px dashed {TEXT};
}}
QComboBox {{ min-height: 26px; }}
QComboBox:focus {{ border: 2px dashed {TEXT}; }}
QComboBox:disabled {{ color: {TEXT_FAINT}; }}
QLineEdit {{
    background: {BG_SUNKEN}; color: {TEXT};
    border: 1px solid {BORDER_SOFT}; border-radius: {CONTROL_RADIUS}px; padding: 3px 6px;
}}
/* The ring pays for itself out of the padding (1 + 3 = 2 + 2), so the field
   keeps the same size hint: measured 137x25 in both states. */
QLineEdit:focus {{ border: 2px dashed {TEXT}; padding: 2px 5px; }}
QLineEdit:disabled {{ color: {TEXT_FAINT}; }}
QPlainTextEdit {{
    background: {BG_SUNKEN}; color: {TEXT};
    border: 1px solid {BORDER_SOFT}; border-radius: {CONTROL_RADIUS}px; padding: 3px 6px;
}}
/* The field's ring and the field's corner (2 px), without the field's padding
   swap: this widget lays its document out from the frame, and a focus rule that
   changes only the edge leaves the inner rect and the first glyph where they
   were — the measured 146x82 at (7, 4), ink at (12, 8) is what
   `test_the_text_area_keeps_its_inner_rect_under_the_ring` pins, in both
   palettes, so there is no padding to pay back. */
QPlainTextEdit:focus {{ border: 2px dashed {TEXT}; }}
QPlainTextEdit:disabled {{ color: {TEXT_FAINT}; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border-radius: 4px;
    border: 1px solid {BORDER}; background: transparent;
}}
QCheckBox::indicator:checked {{ background: {TEXT}; border-color: {TEXT}; }}
QSpinBox {{
    background: {BG_SUNKEN}; border: 1px solid {BORDER_SOFT}; border-radius: {CONTROL_RADIUS}px;
    padding: 2px 6px;
}}
QSpinBox:focus {{ border: 2px dashed {TEXT}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; """
        f"""background: transparent; border: none; }}"""
    )


def _stylesheet_sections_and_tables() -> str:
    """Group boxes, the notes table and its headers."""
    return f"""QGroupBox {{
    background: transparent; border: none;
    border-top: 1px solid {BORDER_SOFT};
    margin-top: 12px; padding: 10px 0 2px 0;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 0; padding: 0 12px 0 0;
    font-family: "{display_font_family()}"; font-size: {TYPE_SECTION:g}pt; color: {TEXT};
    background: transparent;
}}
QTableWidget {{
    background: transparent; alternate-background-color: {BG_SUNKEN};
    gridline-color: transparent; border: none;
    selection-background-color: {BG_SUNKEN}; selection-color: {TEXT};
}}
QTableWidget::item {{ border-bottom: 1px solid {BORDER_SOFT}; padding: 3px 6px; }}
QTableWidget::item:selected {{ border-bottom: 1px solid {TEXT}; color: {TEXT}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{
    background: transparent; color: {TEXT_FAINT}; border: none;
    border-bottom: 1px solid {BORDER}; padding: 4px 6px; font-size: {TYPE_CAPTION:g}pt;
}}"""


def _stylesheet_scrollbars_and_splitter() -> str:
    """The shell's thin scrollbars and the results body's drag divider."""
    return f"""QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px 1px; }}
QScrollBar::handle:vertical {{ background: {BORDER_SOFT}; border-radius: 2px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {TEXT_DIM}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 6px; margin: 1px 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER_SOFT}; border-radius: 2px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: {TEXT_DIM}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
/* The divider of the results body, in BOTH orientations (`_arrange_body`
   flips it on a narrow window). Left to the platform it painted a 2 px grip
   (`656a73`) on the page's own background, which reads as a seam, not as a
   handle; the rule paints the whole drag surface and lights it under the
   pointer, the same two states as the scroll bar's handle. */
QSplitter::handle {{
    width: {SPLITTER_HANDLE_WIDTH}px; background: {BORDER_SOFT};
}}
QSplitter::handle:hover {{ background: {TEXT_DIM}; }}"""


def _stylesheet_progress_and_surfaces(edge_high: str) -> str:
    """Progress bars and the framed drawn surfaces (roll, waveform)."""
    return f"""QProgressBar {{
    background: {BG_SUNKEN}; border: none; border-radius: {CONTROL_RADIUS}px;
    text-align: center; color: {TEXT_DIM}; height: 16px; font-size: {TYPE_CAPTION:g}pt;
}}
QProgressBar::chunk {{ background: {TEXT_DIM}; border-radius: {CONTROL_RADIUS}px; }}
/* The drawn surfaces (the roll, the waveform) are INSTRUMENTS: a fine warm
   frame sets them apart from the paper they lie on, with the same lit top
   edge as a control so they belong to the same object. */
QGraphicsView {{
    border: 1px solid {BORDER_SOFT};
    border-top-color: {edge_high};
    background: {BG_SUNKEN};
}}"""


def _stylesheet_status_and_tooltip() -> str:
    """The status bar and the shared tooltip."""
    return (
        f"""QStatusBar {{ color: {TEXT_FAINT}; background: {BG_APP}; """
        f"""border-top: 1px solid {BORDER}; }}
QStatusBar QLabel#statusMessage {{
    color: {TEXT_FAINT}; background: transparent; padding: 2px 4px;
}}
QToolTip {{
    background: {BG_CARD}; color: {TEXT}; border: 1px solid {BORDER_SOFT};
    border-radius: {CONTROL_RADIUS}px; padding: 6px 8px;
}}"""
    )


def _stylesheet() -> str:
    """Build the complete application stylesheet from the active tokens.

    The look is editorial rather than dashboard-like: no gradients and no
    rounded card around every block. Sections are separated by one hairline
    and titled in the serif face; standard controls keep a thin border and an
    8 px corner, and gain their depth from a two-tone bevel (a lit top edge over
    a grounded bottom edge) that inverts when pressed. The accent is spent on the
    current choice; the plate carries its own deep copper, so the eye lands
    where the singer must act.

    The sheet is assembled in cascade order from the named sections below; each
    section owns one widget family so a rule change can be found without
    scrolling through the whole sheet.
    """
    edge_high = _blend(BORDER_SOFT, TEXT, 0.16)
    edge_low = _blend(BORDER_SOFT, BG_APP, 0.5)
    sections = (
        _stylesheet_base(),
        _stylesheet_buttons(edge_high, edge_low),
        _stylesheet_sliders_and_checks(),
        _stylesheet_fields_and_focus(),
        _stylesheet_sections_and_tables(),
        _stylesheet_scrollbars_and_splitter(),
        _stylesheet_progress_and_surfaces(edge_high),
        _stylesheet_status_and_tooltip(),
    )
    return "\n" + "\n".join(sections) + "\n"


set_theme("dark")

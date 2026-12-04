"""A saved theme reaches every page at STARTUP, not only on a later switch.

Each page assembles its own stylesheet from the shared tokens. Two habits
broke that: a `from .widgets import ACCENT` copy freezes the palette the
module was imported with, and the window only ran the pages' `refresh_theme`
on a switch. A saved light theme therefore opened with the home page lit and
the live page's hint card still in the dark sheet drawn during construction
(measured: #0D1218 against the #F1E7D5 the tokens held).
"""

from __future__ import annotations

import importlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from v2m.gui import main_window as mw
from v2m.gui import widgets

# The palette names a page may READ through `widgets.` but never copy: a copy
# keeps the value it was imported with, so the page stops following the theme.
PALETTE_TOKENS = (
    "ACCENT",
    "ACCENT_SOFT",
    "BG_APP",
    "BG_CARD",
    "BG_SUNKEN",
    "BORDER",
    "BORDER_SOFT",
    "TEXT",
    "TEXT_DIM",
    "TEXT_FAINT",
    "NOTE_TEXT_COLOR",
    "KEY_WHITE",
    "KEY_BLACK",
    "KEY_LABEL",
    "HINT_CARD_STYLE",
    "STYLESHEET",
)


@pytest.fixture(autouse=True)
def _dark_afterwards():
    """Leave the suite on the default palette, whatever the window read."""
    yield
    widgets.set_theme("dark")


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_saved_theme_reaches_the_pages_the_window_builds(qapp, tmp_path, monkeypatch, theme):
    theme_file = tmp_path / "theme"
    theme_file.write_text(theme, encoding="utf-8")
    monkeypatch.setattr(mw, "THEME_FILE", theme_file)
    window = mw.MainWindow()
    try:
        colors = widgets.theme_colors(theme)
        other = widgets.theme_colors("light" if theme == "dark" else "dark")
        assert window._theme == theme
        assert widgets.current_theme() == theme

        # the live page: the hint card's sheet and its two accent labels
        hint = window.page_live.label_hint.styleSheet()
        assert colors["bg_sunken"] in hint
        assert other["bg_sunken"] not in hint
        assert colors["accent"] in window.page_live.label_beat.styleSheet()
        assert colors["accent"] in (window.page_live.live_indicator.label_note_count.styleSheet())

        # the home page's calibration card owns its own sheet
        card = window.page_home.calibration_card
        assert colors["bg_sunken"] in card.styleSheet()
        assert colors["text"] in card.prompt.styleSheet()
        assert other["text"] not in card.prompt.styleSheet()
    finally:
        window.close()


def test_a_built_window_refreshes_every_page(qapp, tmp_path, monkeypatch):
    """The startup path runs the pages' refresh, not only a theme switch."""
    theme_file = tmp_path / "theme"
    theme_file.write_text("light", encoding="utf-8")
    monkeypatch.setattr(mw, "THEME_FILE", theme_file)
    refreshed: list[list[object]] = []
    original = mw.MainWindow._refresh_page_theme

    def spy(self):  # noqa: ANN001 - the patched method's own signature
        refreshed.append([self.page_home, self.page_finder, self.page_live, self.page_results])
        original(self)

    monkeypatch.setattr(mw.MainWindow, "_refresh_page_theme", spy)
    window = mw.MainWindow()
    try:
        assert refreshed == [
            [window.page_home, window.page_finder, window.page_live, window.page_results]
        ]
    finally:
        window.close()


@pytest.mark.parametrize(
    "module_name",
    ["live_page", "calibration_card", "home_page", "finder_page", "results_page"],
)
def test_no_page_keeps_its_own_copy_of_a_palette_token(module_name):
    """A copied token is a frozen palette; pages read `widgets.` instead."""
    module = importlib.import_module(f"v2m.gui.{module_name}")
    copied = [name for name in PALETTE_TOKENS if name in vars(module)]
    assert copied == [], f"{module_name} froze {copied}"

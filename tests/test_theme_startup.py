"""A saved theme reaches every page at STARTUP, not only on a later switch.

Each page assembles its own stylesheet from the shared tokens. Two habits
broke that: a `from .widgets import ACCENT` copy freezes the palette the
module was imported with, and the window only ran the pages' `refresh_theme`
on a switch. A saved light theme therefore opened with the home page lit and
the live page's hint line still in the dark colours drawn during construction
(measured: #C9C2B3 against the #544B40 the tokens held).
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
    "HINT_STYLE",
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

        # the live page: the hint line's colour and its two ink readouts
        hint = window.page_live.label_hint.styleSheet()
        assert colors["text_dim"] in hint
        assert other["text_dim"] not in hint
        assert "background" not in hint
        assert colors["text"] in window.page_live.label_beat.styleSheet()
        assert colors["text"] in (window.page_live.live_indicator.label_note_count.styleSheet())

        # the home page's calibration card owns its own sheet
        card = window.page_home.calibration_card
        assert colors["bg_sunken"] in card.styleSheet()
        assert colors["text"] in card.prompt.styleSheet()
        assert other["text"] not in card.prompt.styleSheet()
    finally:
        window.close()


def test_a_theme_switch_runs_one_page_pass(qapp, monkeypatch):
    """Each page's palette pass runs ONCE: paints, then its local styles."""
    window = mw.MainWindow()
    try:
        calls: list[str] = []
        page = window.page_results
        monkeypatch.setattr(page, "retheme", lambda: calls.append("paint"))
        monkeypatch.setattr(page, "refresh_theme", lambda: calls.append("styles"))

        window._refresh_theme_views()

        assert calls == ["paint", "styles"]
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


def test_window_startup_refreshes_the_settings_theme_once(qapp, monkeypatch):
    from v2m.gui import main_window as mw
    from v2m.gui.settings_dialog import SettingsDialog

    calls: list[int] = []
    original = SettingsDialog.refresh_theme

    def spy(self):
        calls.append(1)
        original(self)

    monkeypatch.setattr(SettingsDialog, "refresh_theme", spy)
    window = mw.MainWindow()
    try:
        assert calls == [1]
    finally:
        window.close()


def test_a_standalone_settings_dialog_still_refreshes_on_init(qapp, monkeypatch):
    from v2m.gui.settings_dialog import SettingsDialog

    calls: list[int] = []
    original = SettingsDialog.refresh_theme

    def spy(self):
        calls.append(1)
        original(self)

    monkeypatch.setattr(SettingsDialog, "refresh_theme", spy)
    dialog = SettingsDialog(
        None,
        toggle_language=lambda: None,
        snapshot_factory=lambda: None,
        show_status=lambda *_args: None,
    )
    try:
        assert calls == [1]
    finally:
        dialog.close()

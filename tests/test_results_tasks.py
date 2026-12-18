"""The results page by TASK: listen, view, adjust, export.

The page used to be one undifferentiated column (play symbols, an export
block, five edit buttons, one "options" box mixing export settings with
the minimum-note threshold that drove the re-read). These tests pin the
organisation a singer follows:

- the controls sit in three named groups, each holding its own actions;
- the playback buttons NAME what they play (Piano / Voice / Together);
- the reading surface is a choice of three named views, one shown;
- the advanced settings start collapsed and split Export from
  Transcription, because "minimum note" re-reads the evidence;
- the export action says what it will write.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture
def page(qapp):
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        yield win.page_results
    finally:
        win.close()


def _inside(group, widget) -> bool:
    return group.isAncestorOf(widget)


# --------------------------------------------------------------------------- #
# The three task groups hold their own actions
# --------------------------------------------------------------------------- #


def test_a_failed_rest_pass_is_named_under_the_summary(page):
    """A reading that lost its rests says so, in the window's language."""
    from v2m.core import i18n
    from v2m.core.pipeline import AnalysisResult

    def reading(**extra):  # noqa: ANN003 - one constructor, one shape
        return AnalysisResult(
            source="/music/song.wav",
            duration_s=1.2,
            notes=[],
            tempo=None,
            key=None,
            pitch=None,
            **extra,
        )

    original = i18n.get_language()
    try:
        i18n.set_language("fr")
        page.set_result(reading(degraded=("rests",)))
        assert page.summary_card.isAncestorOf(page.label_degraded)
        assert not page.label_degraded.isHidden(), "the loss must be visible"
        french = page.label_degraded.text()
        assert "silences" in french and "\u26a0" in french, french

        i18n.set_language("en")
        page.retranslate()
        english = page.label_degraded.text()
        assert "Rest detection failed" in english and english != french, english

        page.set_result(reading())
        assert page.label_degraded.isHidden(), "a clean reading must stay silent"
    finally:
        i18n.set_language(original)


def test_the_controls_are_grouped_by_task(page):
    from v2m.core.i18n import tr

    assert page.group_listen.title() == tr("ui group listen")
    assert page.group_adjust.title() == tr("ui group adjust")
    assert page.group_export.title() == tr("ui group export")

    for widget in (page.btn_play, page.btn_voice, page.btn_both, page.slider_volume):
        assert _inside(page.group_listen, widget)
    for widget in (
        page.btn_undo,
        page.btn_redo,
        page.btn_replace_phrase,
        page.btn_audition_original,
        page.combo_edit_states,
    ):
        assert _inside(page.group_adjust, widget)
    for widget in (page.btn_export, page.chk_pdf, page.options_toggle):
        assert _inside(page.group_export, widget)
    # a control belongs to ONE group (the old single options box mixed them)
    assert not _inside(page.group_export, page.btn_undo)
    assert not _inside(page.group_adjust, page.spin_min_note)


def test_the_results_screen_shows_one_copper_plate(page):
    """The guide and the open export group never both wear copper.

    The note gives a screen ONE accent role; opening the export tools used
    to leave the guide's plate beside the export's, two copper actions at
    once. The tool plate is the screen's primary while the tools are open.
    """
    from PyQt6.QtWidgets import QPushButton

    from v2m.gui import widgets

    def plates() -> list[str]:
        return [
            button.text()
            for button in page.findChildren(QPushButton)
            if widgets.PLATE in button.styleSheet() and button.isVisibleTo(page)
        ]

    page.tools_toggle.setChecked(False)
    page._render_guidance()
    assert len(plates()) == 1, f"the review screen shows {plates()} as accents"
    page.tools_toggle.setChecked(True)
    page._render_guidance()
    assert len(plates()) == 1, f"the export step shows {plates()} as accents"


def test_rows_that_leave_the_task_read_as_links(page):
    """Leaving the take is a quiet row, not a second full-width button.

    Four bordered rows (export, all tools, details, another file) carried the
    same weight as the action the singer must press; the leaving rows are now
    text links, and the primary action stays the only plate.
    """
    for link in (
        page.btn_guide_skip,
        page.tools_toggle,
        page.details_toggle,
        page.btn_open,
        page.btn_audition_original,
    ):
        assert "border: none" in link.styleSheet(), link.text()
        assert "background: transparent" in link.styleSheet(), link.text()
    from v2m.gui import widgets

    for source in (page.btn_play, page.btn_voice, page.btn_both):
        assert source.isCheckable(), f"{source.text()} is not a source selector"
        assert widgets.ACCENT not in source.styleSheet(), (
            f"{source.text()} carries the primary copper plate: the screen then has two accents"
        )
        assert f"QPushButton:checked {{ background: {widgets.TEXT};" in source.styleSheet(), (
            f"{source.text()} checks in something other than the ink"
        )


def test_the_sounding_source_is_the_checked_one(page):
    """One source checked at a time, and stopped means none.

    The checked state is a reading of the take (which source is sounding), so
    it must follow the ONE writer, `sync_play_buttons`, not the last click.
    """
    sources = (page.btn_play, page.btn_voice, page.btn_both)
    for mode, expected in (
        ("piano", (True, False, False)),
        ("voice", (False, True, False)),
        ("both", (False, False, True)),
        (None, (False, False, False)),
    ):
        page.sync_play_buttons(mode)
        assert tuple(source.isChecked() for source in sources) == expected, mode


def test_a_source_that_cannot_start_is_not_left_checked(page):
    """A click the player never answers leaves no ink plate claiming it plays.

    With no take loaded the window's start returns before the sync, so only
    the click's own toggle would mark the source.
    """
    page.sync_play_buttons(None)
    page.btn_play.click()
    assert not page.btn_play.isChecked(), "a source that never started stays checked"
    assert not page.btn_voice.isChecked() and not page.btn_both.isChecked()


# --------------------------------------------------------------------------- #
# Listening: named sources, one writer for the state prefix
# --------------------------------------------------------------------------- #


def test_the_playback_actions_name_what_they_play(page):
    from v2m.core.i18n import tr

    page.sync_play_buttons(None)
    assert page.btn_play.text() == f"▶ {tr('ui play piano')}"
    assert page.btn_voice.text() == f"▶ {tr('ui play voice')}"
    assert page.btn_both.text() == f"▶ {tr('ui play both')}"
    # the words, not a symbol the user has to learn
    assert "🎙" not in page.btn_voice.text()
    assert "🎹" not in page.btn_both.text()

    page.sync_play_buttons("voice")
    assert page.btn_voice.text().startswith("■")
    assert page.btn_play.text().startswith("▶")
    assert tr("ui play voice") in page.btn_voice.text()


def test_a_language_switch_keeps_the_sounding_square(page):
    """One writer: the prefix is state, the label is language."""
    from v2m.core.i18n import set_language, tr

    page.sync_play_buttons("both")
    try:
        set_language("en")
        page.retranslate()
        assert page.btn_both.text() == f"■ {tr('ui play both')}"
        assert page.btn_play.text() == f"▶ {tr('ui play piano')}"
    finally:
        set_language("fr")
        page.retranslate()
    assert page.btn_both.text() == f"■ {tr('ui play both')}"


# --------------------------------------------------------------------------- #
# Viewing: one named surface at a time
# --------------------------------------------------------------------------- #


def test_the_view_switcher_shows_one_named_surface(page):
    from v2m.gui.results_page import VIEW_NOTES, VIEW_STAFF, VIEW_WAVE

    assert page.current_view() == VIEW_NOTES
    assert page.view_stack.currentWidget() is page.piano
    assert page.btn_view_notes.isChecked()
    assert not page.btn_view_staff.isChecked()

    page.set_view(VIEW_STAFF)
    assert page.view_stack.currentWidget() is page.staff
    assert page.btn_view_staff.isChecked()
    assert not page.btn_view_notes.isChecked()  # exclusive: one chip at a time

    page.set_view(VIEW_WAVE)
    assert page.view_stack.currentWidget() is page.waveform

    with pytest.raises(ValueError):
        page.set_view("spectrogram")


def test_the_notation_option_belongs_to_the_notes_view(page):
    from v2m.gui.results_page import VIEW_NOTES, VIEW_STAFF

    page.set_view(VIEW_NOTES)
    assert not page.notation_row.isHidden()
    page.set_view(VIEW_STAFF)
    assert page.notation_row.isHidden()
    page.set_view(VIEW_NOTES)
    assert not page.notation_row.isHidden()


def test_the_notation_option_shares_the_view_switcher_row(page):
    """The coloured-figures checkbox sits at the right end of the view chips'
    row, not on its own line above the roll."""
    left_layout = page.left_host.layout()
    views_layout = None
    for i in range(left_layout.count()):
        item = left_layout.itemAt(i)
        if item.layout() is not None and item.layout().indexOf(page.btn_view_notes) >= 0:
            views_layout = item.layout()
            break
    assert views_layout is not None, "the view chips left the reading surface"
    assert views_layout.indexOf(page.notation_row) >= 0, (
        "the notation checkbox has its own row instead of sharing the switcher's"
    )


# --------------------------------------------------------------------------- #
# Adjusting: the advanced settings split the two stages
# --------------------------------------------------------------------------- #


def test_the_advanced_settings_split_export_from_transcription(page):
    from v2m.core.i18n import tr

    assert page.options_host.isHidden()  # collapsed until asked for
    page.options_toggle.setChecked(True)
    assert not page.options_host.isHidden()
    assert page.options_toggle.text() == tr("ui hide advanced settings")
    page.options_toggle.setChecked(False)
    assert page.options_host.isHidden()
    assert page.options_toggle.text() == tr("ui advanced settings")

    assert page.grp_export_opts.title() == tr("ui export options")
    assert page.grp_transcription.title() == tr("ui opts transcription")
    # what changes the WRITTEN file
    assert _inside(page.grp_export_opts, page.chk_quantize)
    assert _inside(page.grp_export_opts, page.spin_transpose)
    # what RE-READS the evidence — the old box filed it as an export option
    assert _inside(page.grp_transcription, page.spin_min_note)
    assert _inside(page.grp_transcription, page.btn_reinterpret)
    assert _inside(page.grp_transcription, page.btn_full_reanalyze)
    assert not _inside(page.grp_export_opts, page.spin_min_note)


# --------------------------------------------------------------------------- #
# Exporting: the action says what it writes
# --------------------------------------------------------------------------- #


def test_archive_comparison_button_is_live_only_and_requires_archives(page, qapp):
    from v2m.core.i18n import tr
    from v2m.core.notes import Note
    from v2m.core.pipeline import AnalysisResult

    page.set_archive_comparison_available(True)
    page.set_result(
        AnalysisResult(
            source="song.wav",
            duration_s=1.0,
            notes=[Note(0.0, 0.4, 60, 0.9)],
            tempo=None,
            key=None,
        )
    )
    assert page.btn_compare_readings.isHidden()

    page.set_result(
        AnalysisResult(
            source="live",
            duration_s=1.0,
            notes=[Note(0.0, 0.4, 60, 0.9)],
            tempo=None,
            key=None,
        )
    )
    page.set_archive_comparison_available(True)
    assert not page.btn_compare_readings.isHidden()
    assert page.btn_compare_readings.text() == tr("ui compare archived readings")

    page.set_result(
        AnalysisResult(
            source="song.wav",
            duration_s=1.0,
            notes=[Note(0.0, 0.4, 60, 0.9)],
            tempo=None,
            key=None,
        )
    )
    assert page.btn_compare_readings.isHidden()
    assert not page._archive_comparison_available


def test_the_export_action_says_what_it_writes(page):
    from v2m.core.i18n import set_language, tr

    assert page.btn_export.text() == tr("ui export")
    tooltip = page.btn_export.toolTip()
    for written in ("MIDI", "MusicXML", "JSON"):
        assert written in tooltip, tooltip
    try:
        set_language("en")
        page.retranslate()
        assert page.btn_export.text() == "Export the transcription"
        page.options_toggle.setChecked(True)
        assert page.options_toggle.text() == "Hide settings"
    finally:
        set_language("fr")
        page.retranslate()


def test_pdf_tool_is_probed_when_the_results_page_becomes_active(qapp, monkeypatch):
    """Construction does not probe the PDF tool; activation sets the badge once."""
    from v2m.core import pdf_export
    from v2m.gui import main_window as mw

    calls: list[int] = []
    for tool, enabled in ((("MuseScore", "mscore"), True), (None, False)):
        calls.clear()

        def find(tool=tool):
            calls.append(1)
            return tool

        monkeypatch.setattr(pdf_export, "find_notation_tool", find)
        win = mw.MainWindow()
        try:
            assert calls == []
            win.stack.setCurrentWidget(win.page_results)
            assert calls == [1]
            assert win.page_results.chk_pdf.isEnabled() is enabled
            assert win.page_results.lbl_pdf_note.isHidden() is enabled
            win.stack.setCurrentWidget(win.page_live)
            win.stack.setCurrentWidget(win.page_results)
            assert calls == [1]
        finally:
            win.close()

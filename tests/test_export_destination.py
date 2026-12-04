"""The export destination policy, exercised without a modal.

`gui/export_destination.py` is Qt-free: the selector is injected, so these
tests drive the REAL policy (suggestion, remembered folder, filter/suffix
reconciliation) through a fake picker. The Qt adapter's own signature is
pinned by `test_gui_i18n`, which still patches the binding's static method.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from v2m.core.i18n import tr
from v2m.core.take_export import SELECTABLE_FORMATS, selected_destination
from v2m.gui import export_destination as ed


class _Picker:
    """A selector that records its request and answers once."""

    def __init__(self, answer: tuple[str, str] | None) -> None:
        self.answer = answer
        self.requests: list[ed.SaveRequest] = []

    def __call__(self, request: ed.SaveRequest) -> tuple[str, str] | None:
        self.requests.append(request)
        return self.answer


def _label(suffix: str) -> str:
    """The dialog label the policy builds for one suffix (current language)."""
    return next(label for label, candidate in ed.formats() if candidate == suffix)


def test_the_filters_are_the_core_formats_in_order_with_their_pattern():
    """One list of formats, and a label cannot name another extension."""
    available = ed.formats()
    assert tuple(suffix for _label, suffix in available) == SELECTABLE_FORMATS
    assert list(ed.FORMAT_KEYS) == list(SELECTABLE_FORMATS)
    for label, suffix in available:
        assert label.endswith(f"(*{suffix})"), (label, suffix)
    for suffix, key in ed.FORMAT_KEYS.items():
        # a missing key falls back to the key itself — ship no raw key
        assert tr(key) != key, (suffix, key)


def test_a_file_suggests_its_own_folder_and_stem():
    picker = _Picker(None)

    assert ed.choose_export_destination(picker, source="/music/chant.wav") is None

    request = picker.requests[0]
    assert request.caption == tr("ui save export")
    assert request.suggested == Path("/music/chant.mid")
    assert request.default_filter == ed.formats()[0][0]
    assert request.qt_filter.split(";;") == [label for label, _suffix in ed.formats()]


def test_a_live_take_suggests_the_current_folder_and_its_minted_stem():
    picker = _Picker(None)
    stem = Path("/takes/prises_live/live_20260101_120000")

    ed.choose_export_destination(
        picker, source="live", live_stem=stem, cwd=lambda: Path("/elsewhere")
    )

    assert picker.requests[0].suggested == Path("/elsewhere/live_20260101_120000.mid")


def test_a_live_export_refuses_to_suggest_without_its_stem():
    picker = _Picker(None)

    with pytest.raises(ValueError):
        ed.choose_export_destination(picker, source="live")

    assert picker.requests == []


def test_the_remembered_folder_replaces_the_suggestion_folder(tmp_path):
    remembered = tmp_path / "last-picked"
    remembered.mkdir()
    settings = tmp_path / "export-directory"
    settings.write_text(str(remembered), encoding="utf-8")
    picker = _Picker(None)

    ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=settings
    )

    assert picker.requests[0].suggested == remembered / "chant.mid"


def test_a_remembered_folder_that_vanished_is_no_preference(tmp_path):
    settings = tmp_path / "export-directory"
    settings.write_text(str(tmp_path / "gone"), encoding="utf-8")
    picker = _Picker(None)

    ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=settings
    )

    assert picker.requests[0].suggested == Path("/music/chant.mid")
    assert ed.remembered_directory(settings) is None


def test_the_chosen_filter_decides_the_suffix_and_is_remembered(tmp_path):
    settings = tmp_path / "export-directory"
    picker = _Picker(("/picked/song.wav", _label(".json")))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=settings
    )

    assert choice is not None
    assert choice == ed.ExportChoice(Path("/picked/song.json"), ".json")
    # the writer's own rule, not a second copy of it
    assert choice.path == selected_destination(Path("/picked/song.wav"), ".json")
    assert settings.read_text(encoding="utf-8") == str(Path("/picked"))


def test_an_unknown_filter_label_falls_back_to_the_typed_known_suffix(tmp_path):
    picker = _Picker(("/picked/song.csv", "Anything (*.*)"))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=tmp_path / "export-directory"
    )

    assert choice == ed.ExportChoice(Path("/picked/song.csv"), ".csv")


def test_an_unknown_filter_and_an_unknown_suffix_fall_back_to_the_default(tmp_path):
    """A dotted name keeps today's rule: the chosen format owns the extension."""
    picker = _Picker(("/picked/prise 1.2", ""))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=tmp_path / "export-directory"
    )

    assert choice == ed.ExportChoice(Path("/picked/prise 1.mid"), ".mid")


def test_a_name_without_suffix_receives_the_chosen_one(tmp_path):
    picker = _Picker(("/picked/song", _label(".mid")))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=tmp_path / "export-directory"
    )

    assert choice == ed.ExportChoice(Path("/picked/song.mid"), ".mid")


def test_a_typed_tilde_is_expanded(tmp_path):
    picker = _Picker(("~/picked/song.wav", _label(".json")))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=tmp_path / "export-directory"
    )

    assert choice == ed.ExportChoice(Path.home() / "picked" / "song.json", ".json")


def test_cancelling_returns_none_and_keeps_the_remembered_folder(tmp_path):
    settings = tmp_path / "export-directory"
    settings.write_text("/somewhere", encoding="utf-8")

    for answer in (None, ("", "")):
        assert (
            ed.choose_export_destination(
                _Picker(answer), source="/music/chant.wav", settings_file=settings
            )
            is None
        )

    assert settings.read_text(encoding="utf-8") == "/somewhere"


def test_an_unwritable_preference_never_costs_the_choice(tmp_path):
    """The preference file is a FOLDER here: read and write both fail, softly."""
    settings = tmp_path / "settings-is-a-folder"
    settings.mkdir()
    picker = _Picker(("/picked/song.wav", _label(".json")))

    choice = ed.choose_export_destination(
        picker, source="/music/chant.wav", settings_file=settings
    )

    assert choice == ed.ExportChoice(Path("/picked/song.json"), ".json")

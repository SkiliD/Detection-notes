"""Where an export goes: formats, remembered folder, chosen suffix.

The window used to carry this policy itself (four methods, one static
QFileDialog call), so the only way to exercise it was to monkeypatch the Qt
binding. The policy is separable: which formats exist, what to suggest, which
folder to reopen, which suffix a `(path, filter)` answer implies. The one
thing it cannot own is the modal, so the selector is INJECTED: the window
passes an adapter that closes over its QWidget parent and calls
`QFileDialog.getSaveFileName`; a test passes a function.

Qt-free by design, like `analysis_workflow` and `live_session_controller`:
these rules are exercised without a QApplication and without a dialog.

The suffix rule is NOT reimplemented here. `core.take_export
.selected_destination` is the one normalisation the writer applies too, so
the path the singer is shown and the receipt's `saved_path` cannot disagree.
The fallback chain (unknown filter label -> the typed suffix -> the default)
is dialog vocabulary and lives here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.i18n import tr
from ..core.take_export import SELECTABLE_FORMATS, selected_destination

# The dialog's visible pattern is COMPOSED from the suffix, never retyped in
# a translation: a label that names another extension than the one written
# was one translator edit away. Only the format's NAME is translated.
FORMAT_KEYS: dict[str, str] = {
    ".mid": "ui format midi",
    ".musicxml": "ui format musicxml",
    ".pdf": "ui format pdf",
    ".json": "ui format json",
    ".csv": "ui format csv",
}

EXPORT_DIRECTORY_FILE = Path.home() / ".v2m_export_dir"


@dataclass(frozen=True)
class SaveRequest:
    """Everything the dialog needs, built before the selector is asked."""

    caption: str
    suggested: Path
    filters: tuple[tuple[str, str], ...]
    default_filter: str

    @property
    def qt_filter(self) -> str:
        """The `;;`-joined filter string QFileDialog expects."""
        return ";;".join(label for label, _suffix in self.filters)


@dataclass(frozen=True)
class ExportChoice:
    """A destination the writer can use as-is: `path` ends with `suffix`."""

    path: Path
    suffix: str


# answers (selected path, selected filter label), exactly as QFileDialog does
SavePicker = Callable[[SaveRequest], tuple[str, str] | None]


def formats() -> list[tuple[str, str]]:
    """The writable formats as `(dialog label, suffix)`, in the core's order.

    Built on demand: `tr()` must run after the persisted language is
    restored, so this cannot be a module constant.
    """
    return [
        (f"{tr(FORMAT_KEYS[suffix])} (*{suffix})", suffix) for suffix in SELECTABLE_FORMATS
    ]


def _settings_path(settings_file: Path | None) -> Path:
    # read the module global at CALL time so a test can sandbox it
    return settings_file if settings_file is not None else EXPORT_DIRECTORY_FILE


def remembered_directory(settings_file: Path | None = None) -> Path | None:
    """The remembered destination while it still names a directory.

    A missing, empty, unreadable or vanished value is simply no preference:
    the dialog opens on the take's own folder instead.
    """
    try:
        saved = _settings_path(settings_file).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not saved:
        return None
    directory = Path(saved).expanduser()
    return directory if directory.is_dir() else None


def remember_directory(directory: Path, settings_file: Path | None = None) -> None:
    """Persist the selected folder without making settings a condition of export."""
    try:
        _settings_path(settings_file).write_text(str(directory), encoding="utf-8")
    except OSError:
        # The export itself must still work when the preference location is read-only.
        pass


def choose_export_destination(
    picker: SavePicker,
    *,
    source: str,
    live_stem: Path | None = None,
    cwd: Callable[[], Path] = Path.cwd,
    settings_file: Path | None = None,
) -> ExportChoice | None:
    """Ask for a destination and return it reconciled, or None on cancel.

    `source` is the result's own `source` string. A file analysis suggests its
    own folder and stem; a bare input name yields `Path(".")`, which the
    dialog resolves against the process's folder, exactly as before. A live
    take suggests the current folder and the stem the controller already
    minted (`live_stem`), because its archive lives under `prises_live/` and
    Save As copies OUTSIDE it.

    The remembered folder overrides the suggestion's folder when it still
    exists. The chosen filter decides the suffix; when the dialog answers with
    a label this build does not know (a native dialog's spelling), the suffix
    the singer typed decides instead, then the default.
    """
    if source == "live":
        if live_stem is None:
            raise ValueError("a live export suggests its take's stem")
        initial_dir = cwd()
        default_name = live_stem.name
    else:
        source_path = Path(source)
        initial_dir = source_path.parent
        default_name = source_path.stem
    remembered = remembered_directory(settings_file)
    if remembered is not None:
        initial_dir = remembered
    available = formats()
    default_filter, default_suffix = available[0]
    request = SaveRequest(
        caption=tr("ui save export"),
        suggested=initial_dir / f"{default_name}{default_suffix}",
        filters=tuple(available),
        default_filter=default_filter,
    )
    answer = picker(request)
    if answer is None:
        return None
    selected, selected_filter = answer
    if not selected:
        return None
    target = Path(selected).expanduser()
    suffix = dict(available).get(selected_filter)
    if suffix is None:
        suffix = next(
            (candidate for _label, candidate in available if target.suffix.lower() == candidate),
            default_suffix,
        )
    choice = ExportChoice(selected_destination(target, suffix), suffix)
    remember_directory(choice.path.parent, settings_file)
    return choice

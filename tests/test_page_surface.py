"""Pages own a NAMED surface; the window never reaches into their widgets (ADR 0039).

Each page declares its production surface once as `SURFACE` on its class
(the public methods other modules may call). This module reads those
declarations back and refuses three regressions in both directions:

- a reach-through: an attribute read on a page root (`page_home`,
  `page_live`, `page_results`, `page_finder`) or on the producer's
  `self._page` that is not on the declared surface — `page_live.clicks.start`
  is refused on `clicks`, without reading the rest of the chain;
- a dead name: a declared surface name that no production module reads;
- a non-method or private name: the surface is made of public methods only,
  never a widget, a ClickPlayer or a calibration card.

The reader scans only `src/v2m/gui` (never tests, which read page widgets
directly as their test surface) and skips the four page modules themselves.
Each verdict is also given an in-memory mutation below, so the guard proves
it bites without writing a file.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from v2m.core.i18n import set_language, tr

ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "v2m" / "gui"

# Module file -> (class name, page root attribute).
PAGE_MODULES = {
    "home_page.py": ("HomePage", "page_home"),
    "live_page.py": ("LivePage", "page_live"),
    "results_page.py": ("ResultsPage", "page_results"),
    "finder_page.py": ("FinderPage", "page_finder"),
}
PAGE_CLASSES = {root: class_name for class_name, root in PAGE_MODULES.values()}
PAGE_ROOTS = frozenset(PAGE_CLASSES)
SURFACE_HEADER = "SURFACE: ClassVar[frozenset[str]] = frozenset(\n"
SURFACE_OPEN = SURFACE_HEADER + "        {\n"


def _file_sources() -> dict[str, str]:
    """Every GUI module's text: the subject the page surfaces speak about."""
    return {path.name: path.read_text(encoding="utf-8") for path in GUI.glob("*.py")}


def _mutated(module: str, old: str, new: str) -> dict[str, str]:
    """One module's text edited in memory; no file on disk changes."""
    sources = _file_sources()
    assert old in sources[module], f"the mutation's target moved: {old!r} is not in {module}"
    sources[module] = sources[module].replace(old, new, 1)
    return sources


def _surface_from_source(source: str, class_name: str) -> frozenset[str]:
    """One page class's `SURFACE` literal, read from its module text."""
    tree = ast.parse(source)
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    for node in cls.body:
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target = node.target.id
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target = node.targets[0].id
        if target != "SURFACE":
            continue
        value = node.value
        assert (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "frozenset"
            and len(value.args) == 1
        )
        items = ast.literal_eval(value.args[0])
        assert isinstance(items, (set, frozenset))
        assert all(isinstance(item, str) for item in items)
        return frozenset(items)
    raise AssertionError(f"{class_name} declares no SURFACE")


def _declared_surfaces(sources: dict[str, str]) -> dict[str, frozenset[str]]:
    """Every page's declared surface, keyed by page root."""
    surfaces: dict[str, frozenset[str]] = {}
    for module, (class_name, page) in PAGE_MODULES.items():
        surfaces[page] = _surface_from_source(sources[module], class_name)
    return surfaces


def _split_chain(node: ast.expr) -> tuple[str, list[str]] | None:
    """A base name and its attribute names, outer to inner; None otherwise."""
    attrs: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        attrs.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return current.id, attrs


def _page_root_of_value(expr: ast.expr) -> str | None:
    """The page root an expression names directly, for a local alias."""
    split = _split_chain(expr)
    if split is None:
        return None
    base, attrs = split
    if base == "self" and attrs == ["_page"]:
        return "page_live"
    if len(attrs) == 1 and attrs[0] in PAGE_ROOTS:
        return attrs[0]
    return None


def _page_reads(source: str) -> set[tuple[str, str]]:
    """(page root, first attribute after it) for every page chain in `source`."""
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            root = _page_root_of_value(node.value)
            if root is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = root
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            root = _page_root_of_value(node.value)
            if root is not None:
                aliases[node.target.id] = root

    reads: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        split = _split_chain(node)
        if split is None:
            continue
        base, attrs = split
        if base in PAGE_ROOTS:
            reads.add((base, attrs[-1]))
            continue
        if base in aliases and attrs:
            reads.add((aliases[base], attrs[-1]))
            continue
        for index, attr in enumerate(attrs):
            if attr in PAGE_ROOTS and index >= 1:
                reads.add((attr, attrs[index - 1]))
            elif base == "self" and attr == "_page" and index == len(attrs) - 1 and index >= 1:
                reads.add(("page_live", attrs[index - 1]))
    return reads


def _observed(sources: dict[str, str]) -> dict[str, set[str]]:
    """The surface names production actually reads, page by page."""
    observed: dict[str, set[str]] = {page: set() for page in PAGE_ROOTS}
    for module, source in sources.items():
        if module in PAGE_MODULES:
            continue
        for page, attr in _page_reads(source):
            observed[page].add(attr)
    return observed


def _violations(sources: dict[str, str]) -> list[tuple[str, str, str]]:
    """(module, page, attr) for every undeclared attribute read on a page."""
    surfaces = _declared_surfaces(sources)
    found: set[tuple[str, str, str]] = set()
    for module, source in sorted(sources.items()):
        if module in PAGE_MODULES:
            continue
        for page, attr in _page_reads(source):
            if attr not in surfaces[page]:
                found.add((module, page, attr))
    return sorted(found)


def _dead_names(sources: dict[str, str]) -> list[tuple[str, str]]:
    """(page, name) for every declared surface name no production reads."""
    surfaces = _declared_surfaces(sources)
    observed = _observed(sources)
    dead: list[tuple[str, str]] = []
    for page in sorted(surfaces):
        for name in sorted(surfaces[page] - observed[page]):
            dead.append((page, name))
    return dead


def _illegal_names(sources: dict[str, str]) -> list[tuple[str, str]]:
    """(page, name) for every surface entry that is private or not a method."""
    from v2m.gui.finder_page import FinderPage
    from v2m.gui.home_page import HomePage
    from v2m.gui.live_page import LivePage
    from v2m.gui.results_page import ResultsPage

    classes = {
        "page_home": HomePage,
        "page_live": LivePage,
        "page_results": ResultsPage,
        "page_finder": FinderPage,
    }
    surfaces = _declared_surfaces(sources)
    bad: list[tuple[str, str]] = []
    for page, names in sorted(surfaces.items()):
        cls = classes[page]
        for name in sorted(names):
            if name.startswith("_") or not callable(getattr(cls, name, None)):
                bad.append((page, name))
    return bad


# --- the guard on the real sources -----------------------------------------


def test_the_declared_surface_is_exactly_what_production_reads():
    sources = _file_sources()
    violations = _violations(sources)
    assert violations == [], (
        f"production reaches past the named page surface: {violations}. "
        "Add a named verb on the page and declare it in SURFACE, or drop the reach-through."
    )
    dead = _dead_names(sources)
    assert dead == [], (
        f"SURFACE declares names no production module reads any more: {dead}. "
        "Drop them from the page's SURFACE in the same change."
    )


def test_every_surface_name_is_a_public_method():
    bad = _illegal_names(_file_sources())
    assert bad == [], (
        f"a page SURFACE may only declare public methods, got {bad}. "
        "A widget, a ClickPlayer or a calibration card belongs behind a verb."
    )


# --- the guard bites, proven in memory -------------------------------------


def test_a_widget_reach_through_is_refused():
    sources = _mutated(
        "main_window.py",
        "    def show_result(self, res, signal: np.ndarray | None = None) -> None:\n",
        "    def show_result(self, res, signal: np.ndarray | None = None) -> None:\n"
        '        self.page_results.label_play_pos.setText("x")\n',
    )

    assert ("main_window.py", "page_results", "label_play_pos") in _violations(sources)


def test_a_declared_name_that_is_never_read_is_dead():
    sources = _mutated(
        "live_page.py",
        SURFACE_OPEN,
        SURFACE_OPEN + '            "never_read",\n',
    )

    assert ("page_live", "never_read") in _dead_names(sources)


def test_a_widget_name_added_to_the_surface_is_refused():
    sources = _mutated(
        "live_page.py",
        SURFACE_OPEN,
        SURFACE_OPEN + '            "label_status",\n',
    )

    assert ("page_live", "label_status") in _illegal_names(sources)


def test_a_private_name_added_to_the_surface_is_refused():
    sources = _mutated(
        "live_page.py",
        SURFACE_OPEN,
        SURFACE_OPEN + '            "_hidden",\n',
    )

    assert ("page_live", "_hidden") in _illegal_names(sources)


# --- behavior of the verbs that replaced the reach-throughs -----------------


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from v2m.gui import main_window as mw

    monkeypatch.setattr(mw, "THEME_FILE", tmp_path / "theme")
    win = mw.MainWindow()
    yield win
    win.close()
    set_language("fr")


def test_bind_accuracy_seek_replaces_the_previous_callback(window):
    page = window.page_live
    first: list[float] = []
    second: list[float] = []
    page.bind_accuracy_seek(first.append)
    page.bind_accuracy_seek(second.append)
    page.accuracy_plot.pointClicked.emit(1.25)
    assert first == []
    assert second == [1.25]


def test_refresh_expected_speaks_the_active_language_for_note_and_none(window):
    from types import SimpleNamespace

    from v2m.core.i18n import note_display_pair

    page = window.page_live
    window.result = SimpleNamespace(notes=[SimpleNamespace(start=0.0, end=0.5, midi=60)])
    try:
        set_language("fr")
        page.refresh_expected(0.25)
        french = page.label_expected.text()
        assert french == tr("ui expected note").format(note=note_display_pair(60))
        set_language("en")
        page.refresh_expected(0.25)
        english = page.label_expected.text()
        assert english == tr("ui expected note").format(note=note_display_pair(60))
        assert french != english
        page.refresh_expected(1.0)
        assert page.label_expected.text() == tr("ui expected none")
    finally:
        set_language("fr")

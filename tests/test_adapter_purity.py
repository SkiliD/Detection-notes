"""The guard of the facts/presentation structure: adapters consume.

The decisive split of the architecture passes: core owns the musical
FACTS (bpm, meter, figures, grid), the GUI and the CLI own only the
PRESENTATION and consume published facts (`note_closed` carries the
labeled note and the grid). Adapters never re-derive a musical fact: the
CLI consumes the labels and grid published by the live take, the GUI tick reads
the same grid, and the metronome consumes the detected meter. In particular,
`detect_meter` expects analysis notes with a `strength` field, not `LiveNote`s.

The check is an AST, not a grep: aliases (`import x as y`) and module
path calls (`x.detect_meter(...)`) are seen like direct imports. Representative
adapter snippets verify that the checker rejects forbidden imports and calls.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

DETECTION_ENTRIES = {"estimate_bpm_live", "detect_meter", "label_notes"}
ROOT = Path(__file__).parents[1]
# The GUI package, plus the CLI module — the CLI live adapter
# (`LiveSession`) lives in cli.py (v2m/live.py deleted): the guard
# follows the adapters where they live.
ADAPTER_FILES = [
    *sorted((ROOT / "src" / "v2m" / "gui").glob("*.py")),
    ROOT / "src" / "v2m" / "cli.py",
]


def _violations(source: str) -> list[str]:
    """Imports and calls of a detection entry, aliases included.

    The import alone already counts: an adapter keeping the entry up its
    sleeve is the smell to refuse, even without a call today.
    """
    tree = ast.parse(source)
    bound = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in DETECTION_ENTRIES
    }
    found = list(bound)  # the import itself is already the violation
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in DETECTION_ENTRIES:
            found.append(func.attr)  # module-path call: x.detect_meter(...)
        elif isinstance(func, ast.Name) and (func.id in bound or func.id in DETECTION_ENTRIES):
            found.append(func.id)  # call of an imported alias (or the bare name)
    return found


def test_adapters_import_no_detection_entry():
    """GUI and CLI contain NEITHER an import NOR a call of the detection entries."""
    missing = [p for p in ADAPTER_FILES if not p.exists()]
    assert not missing, f"the guard scans a file that no longer exists: {missing}"
    offenders = []
    for path in ADAPTER_FILES:
        found = _violations(path.read_text(encoding="utf-8"))
        if found:
            offenders.append(f"{path.name}: {sorted(set(found))}")
    assert not offenders, (
        "an adapter re-derives a fact (core owns the policy) : "
        + "; ".join(offenders)
    )


@pytest.mark.parametrize(
    "snippet",
    [
        "from v2m.core.tempo import estimate_bpm_live\nestimate_bpm_live(notes)\n",
        "from v2m.core.tempo import estimate_bpm_live as ebl\nebl(notes)\n",
        "from ..core.meter import detect_meter\nmeter = detect_meter(notes, bpm)\n",
        "import v2m.core.meter as m\nm.detect_meter(notes, bpm)\n",
        "from v2m.core.figures import label_notes\nlabel_notes(notes, grid)\n",
        # the deleted adapter must not come back to life: an import of the
        # detection entries FROM the old v2m.live path is the same smell
        "from v2m.live import estimate_bpm_live\nestimate_bpm_live(notes)\n",
    ],
    ids=["cli-direct", "cli-alias", "gui-direct", "gui-module-path", "gui-labels",
         "live-module-must-not-come-back"],
)
def test_the_guard_rejects_adapter_fact_derivation(snippet):
    """Representative detection imports and calls are refused in adapters."""
    assert _violations(snippet), "the checker must reject this snippet"


# --------------------------------------------------------------------------- #
# The page surface: a window-side module reaches a NAMED verb, never a private
# --------------------------------------------------------------------------- #

WINDOW_SIDE = [
    ROOT / "src" / "v2m" / "gui" / "main_window.py",
    ROOT / "src" / "v2m" / "gui" / "live_producer.py",
    ROOT / "src" / "v2m" / "gui" / "live_capture.py",
]


def _private_page_reads(source: str) -> list[str]:
    """Private members of a page, reached from a window-side expression.

    ADR 0039 gives a page a NAMED surface. The window read
    `page_results._selected_note_indices` three times and the producer read
    `_page._set_input_state`; both are named verbs now, so the read has no
    private spelling left to hide behind.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Attribute) or not node.attr.startswith("_"):
            continue
        owner = getattr(node.value, "attr", None) or getattr(node.value, "id", "")
        if owner.startswith("page_") or owner == "_page":
            found.append(f"{owner}.{node.attr}")
    return found


def test_window_side_modules_never_read_a_private_page_member():
    """The window and the live cycle use page verbs, never page internals."""
    offenders = []
    for path in WINDOW_SIDE:
        assert path.exists(), f"the guard scans a file that no longer exists: {path}"
        found = _private_page_reads(path.read_text(encoding="utf-8"))
        if found:
            offenders.append(f"{path.name}: {sorted(set(found))}")
    assert not offenders, (
        "a window-side module reached into a page's privates (name the verb): "
        + "; ".join(offenders)
    )


@pytest.mark.parametrize(
    "snippet",
    [
        "indices = win.page_results._selected_note_indices()\n",
        "self._page._set_input_state('ui mic waiting')\n",
    ],
    ids=["window-private-selection", "cycle-private-status"],
)
def test_the_page_surface_guard_bites(snippet):
    """Both spellings the leak used are refused by the checker."""
    assert _private_page_reads(snippet), "the checker must reject this snippet"


# --------------------------------------------------------------------------- #
# The window's public callback verbs: every one has a caller
# --------------------------------------------------------------------------- #


def _unreferenced_callback_verbs(source: str, corpus: str) -> list[str]:
    """Public `on_*` methods of `MainWindow` nothing outside their def names.

    `on_toggle_finder` was a second name for `FinderPage.toggle`, and no caller
    existed: on a 134-method window that is surface a reader has to rule out
    before trusting the rest. The page keeps the verb; the window keeps none.
    """
    tree = ast.parse(source)
    main_window = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow"
    )
    dead: list[str] = []
    for node in main_window.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("on_"):
            continue
        if len(re.findall(rf"\b{re.escape(node.name)}\b", corpus)) <= 1:
            dead.append(node.name)
    return dead


def test_every_public_callback_verb_of_the_window_has_a_caller():
    """A callback verb nobody connects is surface without a subject."""
    window = (ROOT / "src" / "v2m" / "gui" / "main_window.py").read_text(encoding="utf-8")
    corpus = "\n".join(
        p.read_text(encoding="utf-8")
        for base in (ROOT / "src", ROOT / "tests")
        for p in base.rglob("*.py")
    )
    dead = _unreferenced_callback_verbs(window, corpus)
    assert not dead, f"window callbacks nobody calls: {dead}"


def test_the_dead_verb_guard_bites():
    snippet = "class MainWindow:\n    def on_orphan(self):\n        pass\n"
    assert _unreferenced_callback_verbs(snippet, snippet) == ["on_orphan"]

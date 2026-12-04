"""The capture cycle's reach into the window is FROZEN (ADR 0045).

`LiveTakeSession` is handed the whole window, so what it reads there is
the price of the cycle having left `main_window.py`. The price is DECLARED
once, in `gui/live_host.LiveHost`; this module reads that declaration back
and refuses a read the declaration does not grant. The list therefore
lives in one place only, and pyright reads the same one — an undeclared
member is an attribute error while writing, this file is the second,
independent reader of the same fact (a rename that keeps both lists in
step is still caught here; a name added to the declaration and never read
is caught here too).

The surface is frozen in TWO halves by its leading underscore, because the
two halves are different kinds of fact: the public members are the
application's own vocabulary a command must use (pages, workflow, take
controller, the slots `start` and `apply_analysis` fill), and the private
ones are the window's own machinery reached from outside it — the DEBT of
the capture cycle. Only the second is countable as debt, so only it has
its own test.

The reader finds the window by its own alias (`w = self._window`) inside
any GUI function, so it survives moving a method between modules. That
is what makes the mechanism test meaningful: `gui/live_capture.py` runs
a capture and applies nothing, so its reach must be EMPTY. A mechanism
that starts reading `page_live` has taken a command back from the
producer, and this module refuses it even when the name is already on
the frozen list.

Each verdict is also given a MUTATION here, in memory — an undeclared
read added to `start`, a grant renamed everywhere, a mechanism that
reaches for a page. The same helpers that judge the real sources judge
the edited text, so the suite proves the guards bite instead of leaving
that proof to a manual demonstration.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from v2m.gui.live_host import LiveHost

ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "v2m" / "gui"
MECHANISM = GUI / "live_capture.py"
PRODUCER = GUI / "live_producer.py"

# Frozen 2026-11-24 with the split, then declared as a Protocol. The two
# halves are a partition of the ONE declaration, never a second list.
DECLARED = frozenset(LiveHost.__annotations__)
PUBLIC_SURFACE = frozenset(name for name in DECLARED if not name.startswith("_"))
PRIVATE_SURFACE = DECLARED - PUBLIC_SURFACE
HOST_SURFACE = DECLARED


def _is_window(expr: ast.expr) -> bool:
    """`self._window` — the host the cycle was handed."""
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr == "_window"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
    )


def _window_reads(source: str) -> set[str]:
    """Attributes read on the window, aliases (`w = self._window`) included."""
    tree = ast.parse(source)
    found: set[str] = set()
    for fn in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        aliases = {
            target.id
            for node in ast.walk(fn)
            if isinstance(node, ast.Assign) and _is_window(node.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(fn):
            if not isinstance(node, ast.Attribute):
                continue
            reads_the_window = _is_window(node.value) or (
                isinstance(node.value, ast.Name) and node.value.id in aliases
            )
            if reads_the_window:
                found.add(node.attr)
    return found


def _file_sources() -> dict[str, str]:
    """Every GUI module's text: the subject the frozen list speaks about."""
    return {path.name: path.read_text(encoding="utf-8") for path in GUI.glob("*.py")}


def _reads_by_module(sources: dict[str, str]) -> dict[str, set[str]]:
    """What each module reads on a window, module by module."""
    seen: dict[str, set[str]] = {}
    for name, source in sorted(sources.items()):
        reads = _window_reads(source)
        if reads:
            seen[name] = reads
    return seen


def _observed(sources: dict[str, str]) -> tuple[dict[str, set[str]], set[str]]:
    """The per-module reads and their union, for any set of module texts."""
    seen = _reads_by_module(sources)
    return seen, (set().union(*seen.values()) if seen else set())


def _growth(sources: dict[str, str]) -> tuple[dict[str, set[str]], list[str]]:
    """The verdict: which members the cycle reads without a grant."""
    seen, union = _observed(sources)
    return seen, sorted(union - HOST_SURFACE)


def _dead_grants(sources: dict[str, str]) -> list[str]:
    """The verdict: which declared members no module reads any more."""
    _seen, union = _observed(sources)
    return sorted(HOST_SURFACE - union)


def _private_reach(sources: dict[str, str]) -> set[str]:
    """The verdict: the window's own machinery the cycle reaches into."""
    _seen, union = _observed(sources)
    return {name for name in union if name.startswith("_")}


def _mutated(module: str, old: str, new: str, *, everywhere: bool = False) -> dict[str, str]:
    """One module's text edited in memory; no file on disk changes."""
    sources = _file_sources()
    assert old in sources[module], f"the mutation's target moved: {old!r} is not in {module}"
    sources[module] = (
        sources[module].replace(old, new)
        if everywhere
        else sources[module].replace(old, new, 1)
    )
    return sources


def test_the_cycle_s_surface_on_the_window_is_the_declared_list():
    """A grown list is a new ownership decision, not an accident."""
    sources = _file_sources()
    seen, grew = _growth(sources)
    where = {
        name: sorted(reads & set(grew)) for name, reads in seen.items() if reads & set(grew)
    }
    assert not grew, (
        f"the capture cycle reached for new window members {grew} ({where}). "
        "If the fact belongs to the capture, keep it in gui/live_capture.py; "
        "if it is an application effect, grant it on LiveHost deliberately."
    )
    dead = _dead_grants(sources)
    assert not dead, (
        f"LiveHost still lists {dead}, which no module reads any more: "
        "the grant shrank, so drop the names there in the same change."
    )


def test_the_private_reach_is_the_named_debt_and_nothing_else():
    """The private members are DEBT: each one declared, and the list EXACT.

    The public names are vocabulary a command has to use; the private ones
    are the window's machinery opened to it. Deriving the halves from one
    declaration keeps the debt countable and still refuses, in ONE
    assertion, a new `w._…` read and a stale name kept after its use went
    away — the two ways this list rots.
    """
    reach = _private_reach(_file_sources())
    assert reach == PRIVATE_SURFACE, (
        "the cycle's private reach moved: "
        f"new={sorted(reach - PRIVATE_SURFACE)}, "
        f"gone={sorted(PRIVATE_SURFACE - reach)}. "
        "A private member is a debt of the capture cycle: declare it on "
        "LiveHost (and record it in the plan) in the change that takes it, "
        "or give the fact a public command on the window instead."
    )


def test_the_session_types_its_window_with_the_declaration():
    """A `_window` left untyped is `Any`: pyright would check nothing.

    This is the half the AST reader above cannot see — it reads READS, and
    the promise being kept is that the reads are checked against `LiveHost`
    at type-check time, which only holds while both the parameter and the
    stored host carry that type.
    """
    tree = ast.parse(PRODUCER.read_text(encoding="utf-8"))
    session = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LiveTakeSession"
    )
    init = next(
        node
        for node in session.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    annotation = init.args.args[-1].annotation
    assert annotation is not None and ast.unparse(annotation) == "LiveHost", (
        "LiveTakeSession.__init__ must take `window: LiveHost`, or pyright "
        "cannot refuse an undeclared member"
    )
    stored = [
        ast.unparse(node.annotation)
        for node in ast.walk(init)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Attribute)
        and node.target.attr == "_window"
    ]
    assert stored == ["LiveHost"], (
        f"`self._window` must be annotated `LiveHost`, found {stored or 'no annotation'}"
    )


def test_a_live_reading_is_published_through_one_window_verb():
    """Publication is a VERB, never writes on the window's fields.

    The grant stays short only while this holds: `apply_analysis` publishes
    the finished reading through `publish_live_reading`, and the session
    writes neither the window's decoded cache nor a publication field. The
    automatic baseline needs no verb at all: it lives in the take's render
    state, which `begin` replaces wholesale.
    """
    tree = ast.parse(PRODUCER.read_text(encoding="utf-8"))
    session = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LiveTakeSession"
    )
    called = {
        node.func.attr
        for node in ast.walk(session)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "publish_live_reading" in called, (
        "the finished reading must reach the window through its own verb"
    )
    written = {
        node.targets[0].attr
        for node in ast.walk(session)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
    }
    publication = {"_signal_cache"}
    assert not written & publication, (
        f"the session writes the window's publication internals {sorted(written & publication)}; "
        "hand the finished reading to `publish_live_reading` instead"
    )


def test_the_capture_mechanism_never_reaches_for_the_window():
    """`gui/live_capture.py` runs a capture; it does not apply one."""
    assert _window_reads(MECHANISM.read_text(encoding="utf-8")) == set()


def test_an_undeclared_read_is_growth():
    """`start` reaching for `export_results` is refused, not merely absent."""
    sources = _mutated(
        "live_producer.py",
        "        if not gate.proceed:\n            return\n",
        "        w.export_results()\n        if not gate.proceed:\n            return\n",
    )

    seen, grew = _growth(sources)

    assert grew == ["export_results"], f"the grown surface must be refused, got {grew}"
    assert seen["live_producer.py"] & {"export_results"}, (
        "the verdict must name the module that reached for it"
    )


def test_a_grant_renamed_everywhere_is_a_dead_surface():
    """A declaration nobody reads any more is drift, not a leftover grant."""
    sources = _mutated("live_producer.py", "statusBar", "status_line", everywhere=True)

    assert "statusBar" in _dead_grants(sources), (
        "a renamed read must leave its grant visible as dead, or the list rots silently"
    )


def test_a_mechanism_that_reads_a_page_breaks_its_empty_surface():
    """The mechanism's surface is proven EMPTY, not assumed empty."""
    sources = _mutated(
        "live_capture.py",
        "    def begin(self, record_audio: bool) -> LiveRenderState:\n",
        "    def begin(self, record_audio: bool) -> LiveRenderState:\n"
        "        self._window.page_live\n",
    )

    assert _window_reads(sources["live_capture.py"]) == {"page_live"}, (
        "a capture fact that needs the window must be refused where it is written"
    )


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        (
            "def start(self):\n    w = self._window\n    w.stack.setCurrentWidget(1)\n",
            {"stack"},
        ),
        (
            "def stop(self):\n    self._window.statusBar().showMessage('x')\n",
            {"statusBar"},
        ),
        (
            # a look-alike local is not the window: the alias must come from it
            "def other(self):\n    w = object()\n    w.stack\n",
            set(),
        ),
    ],
    ids=["alias", "direct", "look-alike"],
)
def test_the_reader_sees_only_the_window_s_own_reads(snippet, expected):
    """The guard must bite on both spellings and stay quiet on a stranger."""
    assert _window_reads(snippet) == expected

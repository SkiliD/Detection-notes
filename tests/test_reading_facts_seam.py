"""One reading, two readers: the seam that keeps them from drifting.

`pipeline.interpret_observation` (a fresh take) and `edits.refresh_result_facts`
(a retouched one) must derive the SAME facts from the same notes — key,
chords, grid, figures, meter, rests. The regression this guards: a retouched
take silently lost the `breath` the analysis had heard, because its rebuild
called the derivation primitives directly and without evidence.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from v2m.core import edits, pipeline, reading_facts

# The derivation primitives. `core.reading_facts` owns them; a reader calling
# one itself is exactly how the two paths drifted apart.
OWNED = (
    "detect_key",
    "snap_to_key",
    "detect_chords",
    "detect_chord_segments",
    "detect_chord_progression",
    "label_notes",
    "detect_meter",
    "detect_rests",
)


@pytest.mark.parametrize("module", [pipeline, edits], ids=["pipeline", "edits"])
def test_a_reader_imports_no_derivation_primitive(module):
    leaked = [name for name in OWNED if hasattr(module, name)]
    assert leaked == [], f"{module.__name__} derives facts itself: {leaked}"


@pytest.mark.parametrize("module", [pipeline, edits], ids=["pipeline", "edits"])
def test_a_reader_calls_the_reading_exactly_once(module):
    tree = ast.parse(inspect.getsource(module))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "facts_from_notes"
    ]
    assert len(calls) == 1


def test_the_reading_itself_owns_every_primitive():
    for name in OWNED:
        assert hasattr(reading_facts, name), name

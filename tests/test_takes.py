"""One take's export prefix, Qt-free: `core.takes.export_stem_prefix`."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def live_root(tmp_path, monkeypatch):
    from v2m.core import takes

    root = tmp_path / "prises_live"
    monkeypatch.setattr(takes, "LIVE_TAKES_DIR", root)
    return root


def test_a_live_take_gets_its_own_folder_under_the_takes_root(live_root):
    from v2m.core.takes import export_stem_prefix

    prefix = export_stem_prefix("live", "live_20260101_120000")
    assert prefix == live_root / "live_20260101_120000" / "live_20260101_120000"


def test_a_file_source_keeps_its_stem_without_the_suffix(live_root):
    from v2m.core.takes import export_stem_prefix

    assert export_stem_prefix("chant.wav", "chant.wav") == Path("chant")


def test_the_report_name_appends_json_to_the_prefix_it_is_given():
    """`report_path` is `<prefix>.json`, folder included."""
    from v2m.core.takes import report_path

    prefix = Path("prises_live") / "live_20261004_120000" / "live_20261004_120000"
    assert report_path(prefix) == prefix.with_suffix(".json")
    assert report_path("chant") == Path("chant.json")


def test_no_reader_hand_builds_a_report_name():
    """`<stem>.json` is spelled by `report_path` and nowhere else.

    A computed suffix — an f-string or a `+ ".json"` — is how independent
    spellings drift; every writer and reader asks the artifact owner.
    """
    import ast

    root = Path(__file__).resolve().parents[1]
    core = root / "src" / "v2m" / "core"
    modules = [
        core / name
        for name in (
            "takes.py",
            "report.py",
            "verify.py",
            "coherence.py",
            "reading_archives.py",
            "phrase.py",
        )
    ] + [root / "scripts" / name for name in ("reinterpret.py", "compare_takes.py")]
    offenders: list[str] = []
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            tail = None
            if isinstance(node, ast.JoinedStr) and node.values:
                tail = node.values[-1]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                tail = node.right
            if isinstance(tail, ast.Constant) and tail.value == ".json":
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []


def test_a_file_source_never_lands_under_the_live_root(live_root):
    from v2m.core.takes import export_stem_prefix

    prefix = export_stem_prefix("sub/chant.wav", "sub/chant.wav")
    assert prefix == Path("sub/chant")
    assert live_root not in prefix.parents

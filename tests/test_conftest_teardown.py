"""The test teardown flushes deferred deletes for one receiver only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import sip
from PyQt6.QtCore import QObject

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import conftest  # noqa: E402


def test_flush_deferred_deletes_does_not_run_another_receivers_delete(qapp):
    """A receiver's flush must leave every other receiver's delete queued.

    The autouse teardown uses this helper on each hidden top-level widget. If
    it flushes every posted delete instead, it destroys widgets that belong to
    another test before that test has finished with them.
    """
    first = QObject()
    second = QObject()
    destroyed: list[str] = []
    first.destroyed.connect(lambda: destroyed.append("first"))
    second.destroyed.connect(lambda: destroyed.append("second"))

    try:
        first.deleteLater()
        second.deleteLater()

        conftest._flush_deferred_deletes(first)

        assert destroyed == ["first"]
        assert sip.isdeleted(first)
        assert not sip.isdeleted(second), "another receiver's DeferredDelete ran"

        conftest._flush_deferred_deletes(second)

        assert destroyed == ["first", "second"]
        assert sip.isdeleted(second)
    finally:
        for receiver in (first, second):
            if not sip.isdeleted(receiver):
                conftest._flush_deferred_deletes(receiver)

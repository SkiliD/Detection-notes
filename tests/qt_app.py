"""The suite's one QApplication helper.

Qt allows a single QApplication per process. Every GUI test module used to
carry its own three-line copy, so a platform change (offscreen, another Qt
build) was 35 edits; the module-scoped `qapp` fixture in conftest.py now
hands the same instance to every test that asks for it.
"""

from __future__ import annotations


def qt_app():
    """The process's QApplication, created on first use."""
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])

"""The `qt_stubs` bridges are behaviour-preserving, and this file is the proof.

Each helper exists to satisfy a stub, never to change what Qt does: `signal`
must build a real class-level signal, `widget_parent` must hand back exactly
the object it was given, and the three widget bridges must return the object
the widget already owns rather than a copy, a wrapper or `None`. A bridge that
returns `None` still satisfies pyright — which is why the type gate cannot see
it — so every fact below is read on a real widget at runtime.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pyqtgraph as pg
from PyQt6.QtCore import QObject, pyqtBoundSignal
from PyQt6.QtWidgets import QMainWindow, QStatusBar, QWidget

from v2m.gui.qt_stubs import (
    graphics_scene,
    plot_item,
    signal,
    status_bar,
    widget_parent,
)


def test_a_signal_built_through_the_bridge_connects_and_emits(qapp):
    """`signal(int)` must be the same class-level signal, not a silent no-op.

    The bridge spells `pyqtSignal` with an `arguments` keyword so the 6.12 stub
    accepts it; the binding then derives argument names from that keyword. If
    the types were dropped on the way, the declaration would still parse and
    still connect, but `emit(42)` would raise — so the emission is the fact.
    """

    class Emitter(QObject):
        changed = signal(int)

    received: list[int] = []
    emitter = Emitter()
    emitter.changed.connect(received.append)
    emitter.changed.emit(42)
    assert received == [42]
    assert isinstance(emitter.changed, pyqtBoundSignal)


def test_the_parent_bridge_hands_back_the_object_it_was_given(qapp):
    """`widget_parent` is a type seam only: identity must survive it.

    `QWidget.__init__` types its parent `typing.Self` in the 6.12 stub, so the
    classes call this bridge to hand their own `QWidget | None` parameter to the
    base. A bridge that returned a fresh wrapper would still typecheck and would
    silently drop the parent Qt was asked to adopt the child into.
    """
    parent = QWidget()
    try:
        assert widget_parent(parent) is parent
        assert widget_parent(None) is None
    finally:
        parent.deleteLater()


def test_plot_item_is_the_widgets_own_item(qapp):
    """The bridge must return the item `getPlotItem()` already holds."""
    widget = pg.PlotWidget()
    try:
        item = plot_item(widget)
        assert item is widget.getPlotItem()
        assert isinstance(item, pg.PlotItem)
        # the members the Protocol promises are the ones that were called
        item.setXRange(0.0, 1.0)
        item.hideButtons()
    finally:
        widget.deleteLater()


def test_status_bar_is_the_windows_bar(qapp):
    """The bar is created on first access and is the one the window returns."""
    window = QMainWindow()
    try:
        bar = status_bar(window)
        assert bar is window.statusBar()
        assert isinstance(bar, QStatusBar)
    finally:
        window.close()


def test_graphics_scene_is_the_views_scene_and_carries_the_click_signal(qapp):
    """A built view owns its scene, and the scene carries pyqtgraph's signal.

    `QGraphicsView.scene()` is typed optional although pyqtgraph's view builds
    its scene in `__init__`; `sigMouseClicked` lives on the scene at runtime and
    is absent from `QGraphicsScene`'s stub. Both are checked by emitting, since
    a scene that merely has the attribute would still connect to nothing.
    """
    view = pg.GraphicsView()
    try:
        scene = graphics_scene(view)
        assert scene is view.scene()
        clicked: list[object] = []
        scene.sigMouseClicked.connect(clicked.append)
        scene.sigMouseClicked.emit("click")
        assert clicked == ["click"]
    finally:
        view.deleteLater()

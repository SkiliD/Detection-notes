"""The Qt and pyqtgraph stub gaps, bridged in one place.

Each helper below narrows a fact the binding already guarantees but its stub
types as optional, or spells a call the stub refuses on its own; none of them
changes behaviour.

* `signal(*types)` — PyQt6 6.12's stub declares
  `pyqtSignal.__init__(..., arguments: Sequence[str])` with NO default, so the
  ordinary class-level `changed = pyqtSignal(int)` reads as a missing argument.
  The argument names passed here are the ones the binding derives itself, so
  the signal is the same object it always was, spelled so both the 6.11 and the
  6.12 stub accept it.
* `status_bar(window)` — `QMainWindow.statusBar()` is typed
  `QStatusBar | None` although the binding creates the bar on first call.
* `plot_item(widget)` — pyqtgraph 0.14 types `PlotWidget.getPlotItem()` as
  `PlotItem | None`, the item's `vb` as `ViewBox | None`, and its `PlotItem`
  stub omits the members the item forwards to that ViewBox (`setXLink`,
  `setXRange`, `setMouseEnabled`, `hideButtons`...). `PlotItem` below is the
  surface this project calls, with none of it optional.
* `graphics_scene(view)` — pyqtgraph's scene declares `sigMouseClicked` at
  runtime and `QGraphicsScene`'s stub does not; `QGraphicsView.scene()` is
  typed optional although a built view owns its scene.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, cast

import pyqtgraph as pg
from PyQt6.QtCore import pyqtBoundSignal, pyqtSignal
from PyQt6.QtWidgets import QGraphicsView, QMainWindow, QStatusBar, QWidget


class PlotItem(Protocol):
    """The PlotItem surface this project calls, none of it optional.

    A Protocol rather than a subclass: the runtime object is pyqtgraph's own
    `PlotItem`, and declaring the used subset here keeps the stub's defects out
    of every call site without pretending the real class changed.
    """

    vb: pg.ViewBox

    def getAxis(self, name: str) -> pg.AxisItem: ...
    def setLabel(
        self, axis: str, text: str = ..., *, units: str = ..., color: str = ...
    ) -> None: ...
    def setTitle(self, *args: object, **kwargs: object) -> None: ...
    def showGrid(self, *args: object, **kwargs: object) -> None: ...
    def hideAxis(self, name: str) -> None: ...
    def hideButtons(self) -> None: ...
    def setMenuEnabled(self, enabled: bool) -> None: ...
    def setMouseEnabled(self, x: bool = ..., y: bool = ...) -> None: ...
    def setXLink(self, other: object) -> None: ...
    def setYLink(self, other: object) -> None: ...
    def setXRange(self, *args: object, **kwargs: object) -> None: ...
    def setYRange(self, *args: object, **kwargs: object) -> None: ...


class Scene(Protocol):
    """The scene members pyqtgraph adds to `QGraphicsScene` at runtime."""

    sigMouseClicked: pyqtBoundSignal


# The two stubs disagree on the one keyword that makes them agree: 6.12
# declares `arguments` REQUIRED, 6.11 does not declare it at all, and the
# binding accepts it in both (it names the arguments for the stubs; the
# unnamed form derives the same names). One cast serves either version.
_signal_factory = cast("Callable[..., pyqtSignal]", pyqtSignal)


def signal(*types: type) -> pyqtSignal:
    """A class-level signal, spelled so both PyQt6 stubs accept it."""
    return _signal_factory(*types, arguments=[f"arg{i}" for i in range(len(types))])


def widget_parent(parent: QWidget | None) -> Any:
    """A parent argument for a `super().__init__()` the 6.12 stub refuses.

    PyQt6 6.12 types `QWidget.__init__`'s parent as `typing.Self`, so a widget
    whose own parameter is an ordinary `QWidget | None` cannot hand it to its
    base. Qt's constructor accepts any QWidget; the `Any` here is the seam for
    that one call, not a narrowing of the class's own parameter.
    """
    return parent


def status_bar(window: QMainWindow) -> QStatusBar:
    """The window's status bar, which Qt creates on the first call."""
    bar = window.statusBar()
    assert bar is not None, "QMainWindow builds its status bar on first access"
    return bar


def plot_item(widget: pg.PlotWidget) -> PlotItem:
    """The PlotItem a PlotWidget was built with, never the stub's `| None`."""
    item = widget.getPlotItem()
    assert item is not None, "a PlotWidget always owns its PlotItem"
    return cast(PlotItem, item)


def graphics_scene(view: QGraphicsView) -> Scene:
    """The scene a built view owns, with the signals pyqtgraph adds to it."""
    scene = view.scene()
    assert scene is not None, "a built view always owns its scene"
    return cast(Scene, scene)

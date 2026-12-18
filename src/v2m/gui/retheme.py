"""One repaint pass over the hand-drawn widgets a palette switch re-inks.

`widgets.set_theme` replaces the shared tokens and the application
stylesheet, but the widgets that PAINT their own words and colours sit
outside both: rolls, waveform, staff, keys, meters. Each page owns the
widgets it built, so each page names this pass for its own subtree
(`retheme` → `retheme_tree(self)`) and the window composes pages only.

The widget-type ladder lives here, once: a new painted widget is added at
this seam, and every page and test that crosses it gains the repaint.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from . import staff, widgets
from .keyboard import PianoView
from .meters import AccuracyPlot, LiveIndicator, TuningMeter
from .panels import WaveformView
from .roll import PianoRoll


def retheme_tree(root: QWidget) -> None:
    """Re-ink every painted widget under `root` from the current palette."""
    for widget in root.findChildren(QWidget):
        if isinstance(widget, PianoRoll):
            widget.retheme()
        elif isinstance(widget, WaveformView):
            widget.setBackground(widgets.BG_APP)
            widgets.ink_plot(widget)
        elif isinstance(widget, staff.StaffView):
            widget.update()
        elif isinstance(widget, PianoView):
            widget.update()
        elif isinstance(widget, TuningMeter):
            widget.update()
        elif isinstance(widget, AccuracyPlot):
            widget.update()
        elif isinstance(widget, LiveIndicator):
            widget.set_theme()


__all__ = ["retheme_tree"]

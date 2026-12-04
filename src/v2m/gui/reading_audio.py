"""Which samples belong to the reading on screen, answered once.

A result can point at three legitimate stores: the decoded file audio kept
for the waveform, the live take's own signal, and the live take's AUTOMATIC
baseline (the first completed reading, kept unchanged for export). The stores
stay with their owners; this module owns the RULE that chooses between them
and the decoded-file cache.

It is Qt-free on purpose: "a live reading never reads the file cache, a
corrected export takes the baseline" is a data rule, and a test can pin it
without a window, an event loop or a QApplication.

The live signal and its baseline are READ from the `LiveRenderState` passed
in, never copied here: `gui.live_take_facts` remains their one owner
(ADR 0045), and a new take replaces that object whole.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..core.pipeline import AnalysisResult
    from .live_take_facts import LiveRenderState


def _nonempty(signal: np.ndarray | None) -> np.ndarray | None:
    """The signal when it carries at least one sample, else None.

    An empty buffer is not a waveform and not an export source: every
    reader here already had to ask `len(signal) > 0` (or forgot to), so the
    resolver answers the question once.
    """
    if signal is None or len(signal) == 0:
        return None
    return signal


class ReadingAudio:
    """The audio behind the displayed reading and its export.

    `cache_file` is the only writer of the decoded-file store; the window
    calls it once per analysis (and once per restored edit state), and
    `clear` on every new take. The live stores are passed to `displayed`
    and `export` as the take's own facts, so no copy of the take's signal
    can outlive the `LiveRenderState` that owns it.
    """

    def __init__(self) -> None:
        self._files: dict[str, np.ndarray] = {}

    def cache_file(self, source: str, samples: np.ndarray | None) -> None:
        """Remember (or forget) the decoded audio of one file source."""
        if samples is None:
            self._files.pop(source, None)
            return
        self._files[source] = samples

    def file_signal(self, source: str) -> np.ndarray | None:
        """The samples already decoded for a file source, or None."""
        return self._files.get(source)

    def clear(self) -> None:
        """Drop every decoded file (a new take replaces the old one)."""
        self._files.clear()

    def displayed(
        self,
        result: AnalysisResult | None,
        live: LiveRenderState,
        explicit: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """The samples the results page should draw for `result`.

        An explicit signal wins: callers that just produced the audio (a
        fresh analysis, a restored edit state) already hold the exact
        buffer and must not make the resolver re-derive it. Otherwise a
        live result reads the take's signal, and a file result reads the
        cache keyed by its source.
        """
        if explicit is not None:
            return _nonempty(explicit)
        if result is None:
            return None
        if result.source == "live":
            return _nonempty(live.signal)
        return _nonempty(self._files.get(result.source))

    def export(
        self,
        result: AnalysisResult | None,
        live: LiveRenderState,
        *,
        corrected: bool,
    ) -> np.ndarray | None:
        """The signal `write_take` should archive for this export.

        Only a live take exports its own audio. A corrected reading exports
        the AUTOMATIC baseline when it still exists: the edits no longer
        describe the recorded performance, and the first completed reading
        is the one the recording actually supports. A file analysis owns its
        audio at the input path, so it hands the writer no copy (the writer
        already knows not to duplicate it).
        """
        if result is None or result.source != "live":
            return None
        if corrected and live.automatic_signal is not None:
            return live.automatic_signal
        return live.signal


__all__ = ["ReadingAudio"]

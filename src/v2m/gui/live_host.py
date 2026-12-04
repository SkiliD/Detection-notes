"""The window, as the live capture cycle is allowed to see it (ADR 0045).

`LiveTakeSession` is handed the whole window, so its reach into it is the
price the cycle paid to leave `main_window.py`. This module states that
price ONCE, as a `Protocol`: the members the commands may touch.

Publication is a VERB here (`publish_live_reading`), not a pile of writes:
a decided reading reaches the window as one finished outcome, and the
window applies its own internals (prepared sources, decoded cache, the
detached baseline, the results page). That is what keeps the grant short —
the alternative is the session writing the window's machinery field by
field, which is the debt this module counts.

The declaration is the authority, and it is read in both directions:

- pyright checks every `w.…` in the commands against it, so a member the
  window never granted is refused WHILE WRITING, not by a test run;
- `tests/test_live_host_surface.py` reads this same class and refuses a
  window read that is not declared here, and a name declared here that no
  module reads any more. One list, two readers — never a copy in the test.

The two halves are different kinds of fact, so they stay distinguishable
by their leading underscore: a public member is the application's own
vocabulary a command must use (pages, the take's published state, the
collaborators it consults, the verbs it calls), a private one is the
window's own machinery opened to it — the countable DEBT.

A collaborator the session already holds by construction — its page, its
workflow, its take controller — is NOT declared here: the constructor
types it, and reaching it through the window would be a second route to
one object.

The verbs are declared as `Callable` attributes rather than methods so
that the whole surface is one `__annotations__` mapping: a method would
live in the class `__dict__` and the two readers would have to agree on a
second rule for what counts as declared. Their signatures are therefore
permissive (`...`) where a call site passes keywords; the types that
carry meaning here are the data members, which is what the session acts
on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol

from ..core.edits import EditHistory
from ..core.metronome import Metronome
from ..core.pipeline import AnalysisResult
from .audition_controller import AuditionController
from .live_capture import LiveThread
from .live_outcome import LiveOutcome

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QStackedWidget, QStatusBar

    from .home_page import HomePage
    from .panels import ErrorBanner
    from .results_page import ResultsPage
    from .workers import FullReanalysisThread, ReplayWorker


class LiveHost(Protocol):
    """The window as the capture cycle sees it: exactly the granted surface."""

    # -- the pages a command drives, and the stack that shows them ---------
    page_home: HomePage
    page_results: ResultsPage
    stack: QStackedWidget
    error_banner: ErrorBanner

    # -- the take's application state, read after publication --------------
    result: AnalysisResult | None

    # -- the collaborators a command consults, never re-derives ------------
    auditions: AuditionController
    edits: EditHistory
    metronome: Metronome | None

    # -- the application verbs a command calls to stay consistent ----------
    new_input_thread: Callable[[], LiveThread]
    publish_live_reading: Callable[[LiveOutcome], None]
    statusBar: Callable[[], QStatusBar | None]
    # the calibration card's two application verbs: close it (its capture
    # must not compete with a live take) and feed its hold from a live pitch
    close_calibration: Callable[[], None]
    remember_calibration_pitch: Callable[[float], None]

    # -- DEBT: the window's own machinery, reached from outside it ---------

    # the endpoint of this capture: the fallback is published, and the label
    # `start` reads before a resolve belongs to the PREVIOUS capture
    input_device_fell_back: bool
    _active_input_label: str

    # keeping the results page consistent: edits, auditions, the expected note
    _sync_edit_history: Callable[[], None]
    _apply_audition_transition: Callable[..., None]
    _refresh_expected_note: Callable[[float], None]

    # the deferred replay: its worker and the verb that pumps its queue
    _replay_worker: ReplayWorker | None
    _pump_replay_queue: Callable[[], None]

    # the full re-analysis that gates Start, and the phrase replacement
    _full_reanalysis_thread: FullReanalysisThread | None
    _abandon_pending_replacement: Callable[[], None]
    _finish_phrase_replacement: Callable[..., None]

    _follow_detected_bpm: Callable[[float], None]


__all__ = ["LiveHost"]

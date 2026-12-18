"""The live grid policy: one place that decides what the take is playing.

The policy is a fact about a list of closed notes — estimate a BPM from the
notes so far, take their accents as the meter, label the figures on that
grid, snap the note that just closed toward the take's key — so it lives
here, free of any capture, take or event:

    publish(notes, now_s, *, current) -> LiveGridPublish

`current` is the grid the caller was already showing: when the tempo does
not read yet (one note has no gap to measure), the publication returns it
unchanged, so a caller never publishes a grid it did not build.

Two mutations are the policy's whole licence, both applied BEFORE the
caller publishes the event, so every adapter consumes a ready note and a
ready meter:

- `label_notes` writes each note's figure on the grid;
- `snap_to_key` moves the label of the note that just CLOSED, and only that
  one — published labels and measured deviations stay stable when the
  take's detected key changes. This is the live twin of pipeline's
  `snap_to_key`: the offline pass absorbs its global tuning offset BEFORE
  rounding when the estimator trusts it (a near-cut offset is withheld),
  while the live segmenter rounds its running median raw, and the same
  plateau read by two roundings is the dominant family of live/final diffs
  (the ±1 labels measured on the real takes). Snapping toward the key's
  degree as soon as the evidence can read one closes that gap where the
  singer watches it, so the live counter and the final JSON tell the same
  story. `LiveNote` carries the residual deviation as `dev` — the snap's
  dev_attr twin of `Note.deviation` — and the snap only MOVES labels: the
  mistune it read stays on the note.
"""

from __future__ import annotations

from dataclasses import dataclass

from .figures import label_notes
from .grid import BeatGrid
from .keys import detect_key, snap_to_key
from .liveseg import LiveNote
from .meter import detect_meter
from .tempo import estimate_bpm_live


@dataclass(frozen=True)
class LiveGridPublish:
    """One publication of the live grid.

    `grid` is the grid to keep showing (the caller's own when the tempo did
    not read), `snapped` how many labels THIS note moved (0 or 1), `note`
    the note that closed and `time_s` the moment it was published at.
    """

    grid: BeatGrid
    snapped: int
    note: LiveNote | None
    time_s: float


def publish(notes: list[LiveNote], now_s: float, *, current: BeatGrid) -> LiveGridPublish:
    """Decide the take's live grid after a note closed, and leave its marks.

    The approximate BPM comes from the notes so far; the dotted-pulse
    reading, if any, is already corrected inside `estimate_bpm_live`, so
    the meter is tested at the tempo the grid actually uses. `with_meter`
    accepts the detector's None (no conclusion yet): the grid falls back on
    the default 4/4 by itself.
    """
    grid = current
    bpm = estimate_bpm_live(notes)
    if bpm:
        grid = BeatGrid(bpm).with_meter(detect_meter(notes, bpm))
        label_notes(notes, grid)

    snapped = 0
    if notes:
        key = detect_key(notes)
        snapped = snap_to_key(notes[-1:], key.best, dev_attr="dev")

    return LiveGridPublish(
        grid=grid,
        snapped=snapped,
        note=notes[-1] if notes else None,
        time_s=now_s,
    )

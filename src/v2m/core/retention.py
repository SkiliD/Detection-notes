"""Disk retention for take folders and their derived caches.

The budget concern, separate from the coherence aggregation that carries
sessions, journal and trends: the importers (`write_take` at export time,
`v2m weekly` at recap time) want trimming, not cohort analysis. Two
sweeps, both best-effort — a trim failure never costs the take that
triggered it. The journal keeps every pruned take's audit, so pruning
rewrites nothing the trend depends on.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .takes import EVIDENCE_SUFFIX, parse_take_name

# A take folder exceeding this many MB is trimmed: the OLDEST takes are
# deleted first, whole folders (an artifact alone is useless — the WAV is
# what a later replay or verify reads). The evidence cache (.observation.npz)
# is the FIRST thing dropped per take: it is a derived artifact, its cost
# is only time. -1 disables the retention entirely.
RETENTION_MAX_MB = 800


def _bytes_by_take(root: Path, take_dirs: list[Path]) -> tuple[int, dict[str, int]]:
    """One pass under `root`: bytes OUTSIDE the take folders, and bytes per take.

    One `scandir` walk with one `stat` per entry (`rglob` + `is_file` + `stat`
    cost two). The trim used to re-measure the whole root after EVERY deletion
    — O(k·N) directory scans for k removed takes — and threw the sizes she had
    just walked away. Unreadable entries count as unknown, never as failure.
    """
    names = {d.name for d in take_dirs}
    sizes: dict[str, int] = dict.fromkeys(names, 0)
    other = 0
    pending = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as scanned:
                batch = list(scanned)
        except OSError:
            continue  # read-only media: the bytes are unknown, the tool never fails
        for entry in batch:
            try:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                size = entry.stat(follow_symlinks=False).st_size
                top = Path(entry.path).relative_to(root).parts[0]
            except OSError:
                continue
            if top in names:
                sizes[top] += size
            else:
                other += size
    return other, sizes


def prune_observations(root: Path) -> int:
    """Delete the evidence caches whose take folder no longer exists.

    A `.observation.npz` is only readable NEXT to its WAV (`matches_take`
    validates the audio's size+mtime): an orphan cache — the take folder
    deleted by hand — is pure disk waste. Returns the number of files
    removed. Best-effort by design: an unreadable folder costs nothing.
    """
    removed = 0
    for cache in root.rglob(f"*{EVIDENCE_SUFFIX}"):
        stem = cache.name[: -len(EVIDENCE_SUFFIX)]
        # the cache is only usable NEXT to its WAV (`matches_take` validates
        # the audio's size+mtime): a cache whose WAV sibling is gone — the
        # take folder deleted by hand — is pure disk waste
        if not (cache.parent / (stem + ".wav")).exists():
            try:
                cache.unlink()
                removed += 1
            except OSError:
                pass  # read-only media: the waste stays, the tool never fails
    return removed


def prune_takes(root: Path, max_mb: int = RETENTION_MAX_MB) -> list[str]:
    """Trim `root` under `max_mb` by deleting the OLDEST take folders whole.

    The journal keeps every deleted take's audit (the trend survives —
    that is its whole point), so pruning rewrites NOTHING the coherence
    view depends on; the deleted take's WAV is what is gone (a replay of
    it becomes impossible, its week's history stays). Returns the deleted
    stems. -1 disables. Deletion is DELIBERATE here (disk space is the
    request) but narrow: only take folders recognized by the name grammar,
    never the journal, never anything at the root.
    """
    if max_mb is None or max_mb < 0:
        return []
    # A fresh install has no take folder yet — `prises_live/` appears with the
    # first export, and `v2m weekly` asks here before that: `iterdir()` on a
    # missing folder raised FileNotFoundError, so the first recap a user runs
    # died in a traceback instead of reporting that there is no data yet.
    if not root.is_dir():
        return []
    pruned: list[str] = []
    take_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and parse_take_name(d.name)),
        key=lambda d: d.name,
    )
    budget = max_mb * 1024 * 1024
    other, sizes = _bytes_by_take(root, take_dirs)
    total = other + sum(sizes.values())
    for victim in take_dirs:  # oldest first (the timestamp name sorts chronologically)
        if total <= budget:
            break
        try:
            shutil.rmtree(victim)
        except OSError:
            # locked or unreadable: its bytes stay counted and the next oldest
            # is tried — a trim never costs the take that triggered it
            continue
        total -= sizes[victim.name]
        pruned.append(victim.name)
    if pruned:
        # whole folders were removed: rmtree already took their caches —
        # the sweep only catches orphans a HAND deletion left behind
        prune_observations(root)
    return pruned

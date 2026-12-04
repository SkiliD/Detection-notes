"""The one rule for the audio behind a reading, with no window and no Qt.

The three stores are legitimate and stay owned by their modules: the decoded
file cache, the live take's signal and its automatic baseline. These tests pin
the RESOLUTION rule the window used to copy into four places: a live result
reads the take, a file result reads the cache, an explicit fresh buffer wins,
and a corrected live export takes the baseline.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from v2m.gui.live_take_facts import LiveRenderState
from v2m.gui.reading_audio import ReadingAudio


def _result(source: str):
    """A result as the resolver reads it: its source is the only field used."""
    return types.SimpleNamespace(source=source)


def _signal(value: float, n: int = 4) -> np.ndarray:
    return np.full(n, value, dtype=np.float32)


def test_a_file_reading_reads_its_decoded_cache():
    audio = ReadingAudio()
    audio.cache_file("take.wav", _signal(0.25))

    assert audio.displayed(_result("take.wav"), LiveRenderState()) is not None
    signal = audio.displayed(_result("take.wav"), LiveRenderState())
    assert signal is not None and signal[0] == pytest.approx(0.25)


def test_a_live_reading_reads_the_take_and_never_the_file_cache():
    audio = ReadingAudio()
    audio.cache_file("live", _signal(0.75))
    live = LiveRenderState()
    live.signal = _signal(0.5)

    signal = audio.displayed(_result("live"), live)

    assert signal is not None and signal[0] == pytest.approx(0.5)


def test_a_changed_live_signal_is_read_without_re_registering_it():
    audio = ReadingAudio()
    live = LiveRenderState()
    live.signal = _signal(0.1)

    assert audio.displayed(_result("live"), live) is not None
    live.signal = _signal(0.9)
    signal = audio.displayed(_result("live"), live)

    assert signal is not None and signal[0] == pytest.approx(0.9)


def test_an_explicit_fresh_signal_wins_over_both_stores():
    audio = ReadingAudio()
    audio.cache_file("live", _signal(0.2))
    live = LiveRenderState()
    live.signal = _signal(0.3)
    fresh = _signal(0.8)

    signal = audio.displayed(_result("live"), live, fresh)

    assert signal is fresh


def test_an_empty_or_missing_signal_is_none():
    audio = ReadingAudio()
    live = LiveRenderState()
    live.signal = np.array([], dtype=np.float32)

    assert audio.displayed(_result("live"), live) is None
    assert audio.displayed(_result("missing.wav"), live) is None
    assert audio.displayed(None, live) is None
    assert audio.displayed(_result("live"), live, np.array([], dtype=np.float32)) is None


def test_a_missing_result_is_none():
    assert ReadingAudio().displayed(None, LiveRenderState()) is None


def test_clear_drops_only_the_decoded_files():
    audio = ReadingAudio()
    audio.cache_file("a.wav", _signal(0.1))
    live = LiveRenderState()
    live.signal = _signal(0.2)

    audio.clear()

    assert audio.file_signal("a.wav") is None
    assert audio.displayed(_result("live"), live) is not None


def test_caching_none_forgets_one_source():
    audio = ReadingAudio()
    audio.cache_file("a.wav", _signal(0.1))

    audio.cache_file("a.wav", None)

    assert audio.file_signal("a.wav") is None


def test_a_corrected_live_export_takes_the_automatic_baseline():
    audio = ReadingAudio()
    live = LiveRenderState()
    live.signal = _signal(0.9)
    live.automatic_signal = _signal(0.1)

    assert audio.export(_result("live"), live, corrected=True) is live.automatic_signal


def test_a_corrected_export_without_a_baseline_keeps_the_live_signal():
    audio = ReadingAudio()
    live = LiveRenderState()
    live.signal = _signal(0.9)

    assert audio.export(_result("live"), live, corrected=True) is live.signal


def test_an_uncorrected_live_export_keeps_the_live_signal():
    audio = ReadingAudio()
    live = LiveRenderState()
    live.signal = _signal(0.9)
    live.automatic_signal = _signal(0.1)

    assert audio.export(_result("live"), live, corrected=False) is live.signal


def test_a_file_export_never_copies_the_decoded_audio():
    """A file analysis owns its audio at the input path; the writer copies none."""
    audio = ReadingAudio()
    audio.cache_file("take.wav", _signal(0.4))

    assert audio.export(_result("take.wav"), LiveRenderState(), corrected=False) is None
    assert audio.export(None, LiveRenderState(), corrected=True) is None

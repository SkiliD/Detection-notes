"""Calibration flow end-to-end: the fake mic SINGS, the card advances.

The pitches travel the REAL capture -> segmenter -> `pitchFrame` chain;
only the stream is fake. Pins the wiring: open the card, hold a note,
the round advances; the verdict reads the gates; save persists, forget
clears; noise never writes the file. (Core-level gates: test_mic_cal.)
Runs in-process like test_live_gui.py.
"""

from __future__ import annotations

import math
import threading
import time
import types

import numpy as np
import pytest

from v2m.core import audio_io
from v2m.core.i18n import format_number, tr

pytestmark = pytest.mark.slow


class HeldMic:
    """A fake `sd.InputStream` that SINGS, one part at a time.

    `sing(hz, cents)` queues a held tone and `fade(hz_from, hz_to)` a REAL
    crossfade between two tones — both summed sample by sample, the shape a
    chord change puts in one analysis window. Silence in between, so a round
    advances only on a held note.
    """

    instances: list = []

    def __init__(self, samplerate, channels, blocksize, callback, **kwargs):  # noqa: ANN001
        self.rate = samplerate
        self.block = blocksize
        self.callback = callback
        self._parts: list[tuple] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        HeldMic.instances.append(self)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        quiet = np.zeros(self.block, np.float32).reshape(-1, 1)
        while not self._stop.is_set():
            if self._parts:
                kind, first, second, seconds = self._parts.pop(0)
                if kind == "tone":
                    self._emit(first, second, seconds)  # first = hz, second = cents
                else:
                    self._fade(first, second, seconds)  # first/second = the tones
            else:
                self.callback(quiet, self.block, None, None)
                time.sleep(0.005)

    def _push(self, tone: np.ndarray) -> None:
        for i in range(0, len(tone), self.block):
            if self._stop.is_set():
                return
            blk = tone[i : i + self.block]
            if len(blk) < self.block:
                blk = np.pad(blk, (0, self.block - len(blk)))
            self.callback(blk.reshape(-1, 1), self.block, None, None)
            time.sleep(0.005)

    def _emit(self, hz: float, cents: float, seconds: float) -> None:
        n = int(self.rate * seconds)
        t = np.arange(n) / self.rate
        f = hz * (2.0 ** (cents / 1200.0))
        self._push((0.35 * np.sin(2 * np.pi * f * t)).astype(np.float32))

    def _fade(self, hz_from: float, hz_to: float, seconds: float) -> None:
        n = int(self.rate * seconds)
        t = np.arange(n) / self.rate
        ramp = t / seconds
        blended = (1.0 - ramp) * np.sin(2 * np.pi * hz_from * t) + ramp * np.sin(
            2 * np.pi * hz_to * t
        )
        self._push((0.35 * blended).astype(np.float32))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)

    def close(self) -> None:
        pass

    def sing(self, hz: float, cents: float = 0.0, seconds: float = 1.0) -> None:
        """Queue one held tone the collector will hear."""
        self._parts.append(("tone", hz, cents, seconds))

    def fade(self, hz_from: float, hz_to: float, seconds: float = 0.15) -> None:
        """Queue a continuous change between two tones, summed in one window."""
        self._parts.append(("fade", hz_from, hz_to, seconds))


def _fake_sd(monkeypatch) -> None:
    """Patch `sd.InputStream` with the singing fake."""
    import sounddevice as sd

    HeldMic.instances = []
    monkeypatch.setattr(sd, "InputStream", HeldMic)


class DeafMic:
    """A fake `sd.InputStream` whose start() fails (no device, busy...)."""

    def __init__(self, samplerate, channels, blocksize, callback, **kwargs):  # noqa: ANN001
        self.callback = callback

    def start(self) -> None:
        raise RuntimeError("device unavailable")

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


def _note_of(hz: float) -> str:
    """The asked note the way the card names it."""
    from v2m.core.i18n import note_display
    from v2m.core.music import hz_to_midi

    return note_display(int(round(hz_to_midi(hz))))


def _mic_of(win):
    """The fake stream the live take opened."""
    assert HeldMic.instances, "the fake mic never reached the capture"
    return HeldMic.instances[-1]


def _pump_until(app, predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _speed_up_collector(win) -> None:
    """Check the card's same thresholds on a faster timer cadence.

    Production checks every 400 ms; the 1 s fake tones finish in about
    0.2 s of wall time. A 20 ms cadence lets the unchanged hold and
    freshness thresholds be read before the tone ends.
    """
    win._calibration_timer.setInterval(20)


@pytest.fixture
def isolated_cal(tmp_path, monkeypatch):
    """The calibration file points at tmp."""
    from v2m.core import mic_cal

    cal = tmp_path / "cal.json"
    monkeypatch.setattr(mic_cal, "CAL_FILE", cal)
    yield cal


def test_calibration_flow_names_the_offset_and_persists(qapp, monkeypatch, isolated_cal):
    """A held, consistent voice names the device offset; saving persists it."""
    import sounddevice  # noqa: F401  (the patch target must be importable)

    from v2m.core import mic_cal
    from v2m.core import take_export as te
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    OFFSET = -22.0  # a device reading ~22 cents flat
    exported: list[tuple] = []
    monkeypatch.setattr(te, "export_result", lambda res, stem, **kw: exported.append((res, stem)))
    _fake_sd(monkeypatch)

    win = mw.MainWindow()
    _speed_up_collector(win)
    try:
        # the card is a HOME widget: show the window for real visibility
        win.show()
        # the collector rides a live capture
        win.on_start_live()
        live = win.live_session.thread
        assert live is not None
        assert _pump_until(
            qapp,
            lambda: HeldMic.instances and live.elapsed() >= 0.4,
            timeout=30,
        ), "the fake mic delivered nothing to the live capture"
        mic = _mic_of(win)

        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()  # opens the card + arms the collector
        assert win.page_home.calibration_card.isVisible()
        assert win._calibration_timer.isActive(), "an open card must arm the collector"

        card = win.page_home.calibration_card
        targets: list[float] = []
        for round_index in range(mic_cal.ROUNDS):
            # the test sings the card's own target, which the card READS OUT
            target = card.run.target
            targets.append(target)
            assert card.prompt.text() == tr("ui calibrate target").format(
                n=round_index + 1, total=mic_cal.ROUNDS, note=_note_of(target)
            ), f"round {round_index + 1} does not name its note"
            mic.sing(target, cents=OFFSET)
            assert _pump_until(
                qapp,
                lambda r=round_index: card.run.round == r + 1,
                timeout=30,
            ), f"round {round_index + 1} did not advance on the held note"

        # the verdict names the offset; saving opens up
        assert card.prompt.text() == tr("ui calibrate found").format(
            cents=format_number(OFFSET, 1, sign=True)
        )
        # ...and the SENTENCE the singer reads, written out: recomposing it
        # above pins the wiring, never the comma a French window prints.
        assert card.prompt.text() == (
            "Écart mesuré : -22,0 cents — enregistrez-le comme référence "
            "pour les prochaines prises."
        )
        assert card.btn_save.isVisible(), "a recordable verdict offers saving"
        assert mic_cal.read() is None, "nothing persists before the explicit save"

        card.btn_save.click()
        saved = mic_cal.read()
        assert saved is not None, "save must write the calibration file"
        assert saved["offset_cents"] == pytest.approx(OFFSET, abs=1.0)
        assert saved["n_used"] == mic_cal.ROUNDS
        assert saved["targets_hz"] == pytest.approx([round(t, 1) for t in targets], abs=0.1)
        assert card.btn_save.isHidden(), "the save action is spent once persisted"
        assert card.prompt.text() == tr("ui calibrate saved now")

        # the verdict stays a display fact (ADR 0032)
        assert card.verdict.text() == tr("ui calibrate context")

        # the opt-out clears the file
        card.btn_forget.click()
        assert not isolated_cal.exists(), "Forget must delete the calibration"
        assert card.prompt.text() == tr("ui calibrate forgotten")
        assert card.progress.text() == ""
    finally:
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)
        win.close()
    assert not exported, "a calibration run must leave nothing exported"


def test_the_card_opens_its_own_mic_without_a_take(qapp, monkeypatch, isolated_cal):
    """The card opens the microphone ITSELF, and releases it on close.

    With no live take, opening the card must open a capture; closing it
    (the card's own Fermer) must give the device back.
    """
    import sounddevice  # noqa: F401  (the patch target must be importable)

    from v2m.core import mic_cal
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    OFFSET = -18.0
    _fake_sd(monkeypatch)

    win = mw.MainWindow()
    _speed_up_collector(win)
    try:
        win.show()
        win.stack.setCurrentWidget(win.page_home)
        # NO live take: the card is the only thing asking for the mic
        win.page_home.btn_calibrate.click()
        card = win.page_home.calibration_card
        assert card.isVisible()

        assert _pump_until(
            qapp,
            lambda: bool(HeldMic.instances) and win._calibration_mic.thread is not None,
            timeout=30,
        ), "the card never opened a capture of its own"
        live = win._calibration_mic.thread
        assert live is not None and live.isRunning()
        assert _pump_until(qapp, lambda: live.elapsed() >= 0.4, timeout=30), (
            "the card's capture delivered nothing"
        )
        mic = _mic_of(win)

        for round_index in range(mic_cal.ROUNDS):
            mic.sing(card.run.target, cents=OFFSET)
            assert _pump_until(qapp, lambda r=round_index: card.run.round == r + 1, timeout=30), (
                f"round {round_index + 1} did not advance without a take"
            )

        assert card.prompt.text() == tr("ui calibrate found").format(
            cents=format_number(OFFSET, 1, sign=True)
        )
        # the rendered French sentence too: a comma that stops being written
        # must fail here rather than only in the recomposition above.
        assert card.prompt.text() == (
            "Écart mesuré : -18,0 cents — enregistrez-le comme référence "
            "pour les prochaines prises."
        )
        assert card.btn_save.isVisible()
        # the card SHOWED what it heard (a dead mic and a wrong note must
        # not look the same)
        assert card.heard_line.isVisible()

        # closing the card releases the device and stops the tick
        card.btn_stop.click()
        assert not card.isVisible()
        assert win._calibration_mic.thread is None, "the card's capture must be dropped"
        assert not win._calibration_timer.isActive()
        assert not live.isRunning()
    finally:
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)
        win.close()


def test_saved_input_selection_is_shared_by_capture_flows(qapp, monkeypatch, tmp_path):
    """Finder, calibration and live takes resolve the same persisted endpoint."""
    from v2m.core import i18n
    from v2m.gui import main_window as mw

    preference = tmp_path / "input-device.json"
    monkeypatch.setattr(mw, "INPUT_DEVICE_FILE", preference)
    monkeypatch.setattr(i18n, "LANG_FILE", tmp_path / "lang")
    monkeypatch.setattr(
        audio_io,
        "input_devices",
        lambda: [
            audio_io.InputDevice(4, "WASAPI\x1fUSB Mic", "USB Mic", "WASAPI"),
            audio_io.InputDevice(5, "WASAPI\x1fBuilt-in", "Built-in", "WASAPI"),
        ],
    )
    HeldMic.instances = []
    monkeypatch.setattr(
        audio_io,
        "sd",
        types.SimpleNamespace(
            InputStream=HeldMic,
            default=types.SimpleNamespace(device=(0, -1)),
        ),
    )

    win = mw.MainWindow()
    try:
        win.show()
        win.page_home.settings_dialog.select_input_device(
            win.page_home.input_device.findData("WASAPI\x1fUSB Mic")
        )
        assert preference.read_text(encoding="utf-8") == '"WASAPI\\u001fUSB Mic"'
        thread = win.new_input_thread()
        assert thread.device == 4
        assert thread.device_name == "USB Mic — WASAPI"

        win.page_home.btn_calibrate.click()
        assert win._calibration_mic.thread is not None
        assert win._calibration_mic.thread.device == 4
        assert win._calibration_timer.isActive()
        assert "USB Mic" not in win.page_live.label_input_device.text()
        assert win.page_home.calibration_card.prompt.text().startswith("Ronde 1/")
        from v2m.core.i18n import set_language

        set_language("en")
        win.retranslate()
        assert win.page_home.calibration_card.prompt.text().startswith("Round 1/")
        assert "Next capture: USB Mic — WASAPI" in win.page_home.input_device_status.text()
        assert "USB Mic" not in win.page_live.label_input_device.text()
        set_language("fr")
        win.retranslate()
        win.on_start_live()
        assert win.page_live.label_input_device.text() == tr("ui input device active").format(
            device="USB Mic — WASAPI"
        )
        assert win._calibration_mic.thread is None
        assert not win._calibration_timer.isActive()
        assert win.page_home.calibration_card.isHidden()
        assert win.live_session.thread is not None and win.live_session.thread.device == 4

        # The active take keeps naming its open endpoint; a changed choice is
        # shown on Home as the endpoint that the next capture will open.
        win.page_home.settings_dialog.select_input_device(
            win.page_home.input_device.findData("WASAPI\x1fBuilt-in")
        )
        assert win.page_live.label_input_device.text() == tr("ui input device active").format(
            device="USB Mic — WASAPI"
        )
        assert win.page_home.input_device_status.text() == tr("ui input device next").format(
            device="Built-in — WASAPI"
        )
        win.live_session.thread.stop()
        win.live_session.thread.wait(3000)

        win.on_open_finder()
        assert win.page_finder.thread is not None
        assert win.page_finder.thread.device == 5
        win.on_close_finder()

        win.page_home.btn_calibrate.click()
        assert win._calibration_mic.thread is not None
        assert win._calibration_mic.thread.device == 5
        win.page_home.calibration_card.reset()
        assert win._calibration_mic.thread is None
    finally:
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)
        if win.page_finder.thread is not None and win.page_finder.thread.isRunning():
            win.page_finder.thread.stop()
            win.page_finder.thread.wait(3000)
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)
        win._calibration_timer.stop()
        win.close()


def test_a_dead_mic_is_said_on_the_card(qapp, monkeypatch, isolated_cal):
    """A capture that never opens must SAY so (never a frozen prompt)."""
    import sounddevice as sd

    from v2m.core import mic_cal
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    monkeypatch.setattr(sd, "InputStream", DeafMic)

    win = mw.MainWindow()
    try:
        win.show()
        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()
        card = win.page_home.calibration_card

        assert _pump_until(qapp, lambda: card.error_line.isVisible(), timeout=30), (
            "a microphone that never opened stayed invisible"
        )
        # The card names the cause the way the page does — the driver's own
        # "device unavailable" is the sentence for an endpoint another
        # application holds, not a transport string on screen.
        assert card.error_line.text() == tr("ui mic busy")
        assert card.prompt.text() == tr("ui calibrate target").format(
            n=1, total=mic_cal.ROUNDS, note=_note_of(card.run.target)
        )
    finally:
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)


def test_a_single_frame_is_not_a_held_note(qapp, monkeypatch, isolated_cal):
    """A round counts a pitch only once the note has HELD, and while it lasts.

    A fresh frame is displayed but not graded; a pitch that stopped being
    reported is neither graded nor named on the card.
    """
    from v2m.core import mic_cal
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        win.show()
        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()
        card = win.page_home.calibration_card
        assert card.run.round == 0
        target = card.run.target

        # one frame, however fresh, is not evidence of a held note
        win.remember_calibration_pitch(target)
        win._calibration_feed_tick()
        assert card.run.round == 0, "a single frame must not advance a round"
        assert card.heard_line.text() == tr("ui calibrate heard").format(
            note=_note_of(target)
        ), "a fresh pitch must be shown before it has held"

        # the same pitch still there after the hold: the round counts
        time.sleep(mic_cal.CALIBRATION_HOLD_S + 0.05)
        win.remember_calibration_pitch(target)
        win._calibration_feed_tick()
        assert card.run.round == 1, "a held note must advance its round"

        # ...and one that ARRIVED long ago: the note is over, no round.
        # The NEXT target is fed, so the target gate cannot refuse it; only
        # its age can.
        win.remember_calibration_pitch(card.run.target)
        time.sleep(mic_cal.CALIBRATION_FRESH_S + 0.05)
        win._calibration_feed_tick()
        assert card.run.round == 1, "a released note must not be graded"
        assert card.heard_line.text() == tr("ui calibrate silent"), (
            "a released note must not be reported as heard"
        )
    finally:
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)


def test_a_real_crossfade_between_two_tones_never_sets_a_round(qapp, monkeypatch, isolated_cal):
    """The guard holds on a SIGNAL, not on an injected pitch.

    The fake mic crossfades between two real tones sample by sample — a chord
    change summed in one analysis window, the shape a singer produces moving
    between two notes — and nothing bypasses the capture -> segmenter ->
    `pitchFrame` chain. The window that straddles the change blends both tones,
    so the frames just before the new tone read far from the round's target;
    a round may only take the tone the singer then HOLDS, and its value must
    be that tone's own reading.
    """
    import sounddevice  # noqa: F401  (the patch target must be importable)

    from v2m.gui import main_window as mw

    OFFSET = -22.0  # the device's own reading
    AWAY_CENTS = -200.0  # the note before the target: two semitones below
    _fake_sd(monkeypatch)

    win = mw.MainWindow()
    _speed_up_collector(win)
    try:
        win.show()
        win.on_start_live()
        live = win.live_session.thread
        assert live is not None
        assert _pump_until(
            qapp, lambda: bool(HeldMic.instances) and live.elapsed() >= 0.4, timeout=30
        ), "the fake mic delivered nothing to the live capture"
        mic = _mic_of(win)

        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()  # opens the card + arms the collector
        card = win.page_home.calibration_card
        mic.sing(card.run.target, cents=OFFSET)
        assert _pump_until(qapp, lambda: card.run.round == 1, timeout=30), (
            "a held tone must set the first round"
        )

        # the passage: a note two semitones below, then a continuous change
        # into the target the card asks for, then that target held
        target = card.run.target
        away = target * 2.0 ** (AWAY_CENTS / 1200.0)
        mic.sing(away, seconds=0.6)
        mic.fade(away, target, seconds=0.15)
        mic.sing(target, cents=OFFSET)

        # sample the module's fresh-pitch fact while the passage plays: the
        # fake mic emits faster than real time, so the card's 400 ms display
        # tick can miss the away tone entirely
        hold = win._calibration_hold
        seen_away = False
        rounds_at_target = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and card.run.round < 2:
            qapp.processEvents()
            hz = hold.heard(time.monotonic())
            if hz is not None and math.isfinite(hz) and hz > 0:
                cents = 1200.0 * math.log2(hz / target)
                if cents < AWAY_CENTS / 2.0:
                    seen_away = True
                if rounds_at_target is None and abs(cents - OFFSET) < 10.0:
                    rounds_at_target = card.run.round
            time.sleep(0.01)
        assert seen_away, "the crossfade never reached the card: nothing was sung"
        assert rounds_at_target == 1, "a round was set on a frame of the change itself"
        assert card.run.round == 2, "the held tone must set the second round"
        heard = 1200.0 * math.log2(card.run.heard[-1] / target)
        assert heard == pytest.approx(OFFSET, abs=5.0), (
            f"the second round was charged {heard:+.1f} cents, not the held tone's {OFFSET:+.1f}"
        )
    finally:
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)


def test_a_150_ms_crossfade_reads_minus_36_42_cents_on_its_seam_frame():
    """The 150 ms crossfade's seam frame is a MEASUREMENT the suite holds.

    A voice moving between two notes sums both tones in one analysis window, and
    the window that straddles the change reads neither note: on a passage from a
    tone 122 c flat to one 22 c flat, that frame reads far inside the band while
    both held tones read their own cents. ADR 0040 cites -36.42 c for the 150 ms
    crossfade, and that number came from a throwaway probe no clone carries.

    WHICH 23 ms window straddles the fade depends on the alignment between the
    block grid and the fade, and the window slides in ~6 ms hops: the value
    sweeps roughly -47 .. -28 c as the passage's alignment slides, so the offset
    below is the alignment the figure was measured at. Real-time capture cannot
    hold that alignment — a dropped hop takes the straddling window away and the
    nearest frame then read -41.80 c in 3 of 5 measured runs — so the passage is
    fed to `LivePitchStream` block by block instead: the same pitch chain the
    card reads (YIN, the silence gate, the segmenter), without a device clock
    deciding which hops survive.
    """
    from v2m.core import audio_io
    from v2m.core.liveseg import LivePitchStream

    BASE = 440.0
    OLD = BASE * 2.0 ** (-122.0 / 1200.0)
    NEW = BASE * 2.0 ** (-22.0 / 1200.0)
    SEAM_CENTS = -36.42
    TOLERANCE_CENTS = 0.5
    RATE = 44_100  # the figure was measured at this rate
    BLOCK = 1024  # the capture's own block size
    FADE_S = 0.15
    # the passage starts this many samples into the buffer: the alignment that
    # puts the straddling window where -36.42 c was measured
    OFFSET = 800

    def tone(hz: float, seconds: float) -> np.ndarray:
        t = np.arange(int(RATE * seconds)) / RATE
        return 0.35 * np.sin(2 * np.pi * hz * t)

    def crossfade() -> np.ndarray:
        t = np.arange(int(RATE * FADE_S)) / RATE
        ramp = t / FADE_S
        return 0.35 * (
            (1.0 - ramp) * np.sin(2 * np.pi * OLD * t)
            + ramp * np.sin(2 * np.pi * NEW * t)
        )

    signal = np.concatenate([tone(OLD, 1.0), crossfade(), tone(NEW, 1.6)])[OFFSET:]
    signal = signal.astype(np.float32)

    stream = LivePitchStream(RATE, gate_rms=audio_io.GATE_RMS)
    frames: list[tuple[float, float]] = []
    for start in range(0, len(signal) - BLOCK + 1, BLOCK):
        _, emitted = stream.feed(signal[start : start + BLOCK], (start + BLOCK) / RATE)
        frames.extend(emitted)

    values = [
        (t, 1200.0 * math.log2(hz / BASE))
        for t, hz in frames
        if math.isfinite(hz) and hz > 0
    ]
    assert values, (
        f"the {FADE_S * 1000:.0f} ms fade produced no frame at all: "
        f"{SEAM_CENTS:+.2f} c cannot be checked"
    )
    instant, measured = min(values, key=lambda item: abs(item[1] - SEAM_CENTS))
    gap = measured - SEAM_CENTS
    assert abs(gap) <= TOLERANCE_CENTS, (
        f"the {FADE_S * 1000:.0f} ms fade has no frame within "
        f"{TOLERANCE_CENTS:.1f} c of {SEAM_CENTS:+.2f}: closest is "
        f"{measured:+.2f} c at t={instant:.3f} s, gap {gap:+.2f} c"
    )


def test_the_frame_between_two_tones_never_sets_a_round(qapp, monkeypatch, isolated_cal):
    """The splice frame of a note change must never be graded.

    The change restarts the hold, so a frame from the blend cannot inherit
    the old note's hold; the held new tone then counts.
    """
    from v2m.core import mic_cal
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    win = mw.MainWindow()
    try:
        win.show()
        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()
        card = win.page_home.calibration_card
        target = card.run.target
        assert card.run.round == 0

        old_note = target * 2 ** (-122.0 / 1200.0)  # the previous round's tone
        splice = target * 2 ** (-36.42 / 1200.0)  # measured crossfade frame
        held = target * 2 ** (-22.0 / 1200.0)  # the note the singer holds

        win.remember_calibration_pitch(old_note)
        # let the old note hold before the change: without the jump reset, the
        # seam frame would inherit that hold and count at once
        time.sleep(mic_cal.CALIBRATION_HOLD_S + 0.05)
        win.remember_calibration_pitch(splice)  # the change: ONE frame
        win._calibration_feed_tick()
        assert card.run.round == 0, "a seam frame must not charge the round"
        assert card.heard_line.text() == tr("ui calibrate heard").format(
            note=_note_of(splice)
        ), "the seam frame must be shown, just not graded"

        win.remember_calibration_pitch(held)  # the new tone, still sounding
        win._calibration_feed_tick()
        assert card.run.round == 0, "the seam restarted the hold clock"

        time.sleep(mic_cal.CALIBRATION_HOLD_S + 0.05)
        win.remember_calibration_pitch(held)
        win._calibration_feed_tick()
        assert card.run.round == 1, "the held tone must advance the round"
        assert card.run.heard[-1] == pytest.approx(held, rel=1e-6), (
            "the round must carry the tone, not the seam's blend"
        )
    finally:
        if win._calibration_mic.thread is not None and win._calibration_mic.thread.isRunning():
            win._calibration_mic.thread.stop()
            win._calibration_mic.thread.wait(3000)
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)


def test_calibration_never_measures_the_singer(qapp, monkeypatch, isolated_cal):
    """A scattered run (flat/sharp alternating) offers NOTHING to save."""
    import sounddevice  # noqa: F401

    from v2m.core import mic_cal
    from v2m.core.i18n import tr
    from v2m.gui import main_window as mw

    _fake_sd(monkeypatch)

    win = mw.MainWindow()
    _speed_up_collector(win)
    try:
        win.show()
        win.on_start_live()
        live = win.live_session.thread
        assert live is not None
        assert _pump_until(
            qapp,
            lambda: HeldMic.instances and live.elapsed() >= 0.4,
            timeout=30,
        ), "the fake mic delivered nothing to the live capture"
        mic = _mic_of(win)

        win.stack.setCurrentWidget(win.page_home)
        win.page_home.btn_calibrate.click()
        card = win.page_home.calibration_card

        for round_index in range(mic_cal.ROUNDS):
            mic.sing(
                card.run.target,
                cents=(18.0 if round_index % 2 else -18.0),
            )
            assert _pump_until(
                qapp,
                lambda r=round_index: card.run.round == r + 1,
                timeout=30,
            ), f"scattered round {round_index + 1} did not advance"

        assert card.prompt.text() == tr("ui calibrate none"), (
            "an alternating voice names no device habit"
        )
        assert not card.btn_save.isVisible(), "noise must never offer a save"
        assert mic_cal.read() is None and not isolated_cal.exists(), (
            "a scattered run must not persist anything"
        )
        assert (
            tr("ui calibrate counts").format(used=mic_cal.ROUNDS, skipped=0) in card.progress.text()
        ), "every round landed on its target, so none is skipped"
    finally:
        if win.live_session.thread is not None and win.live_session.thread.isRunning():
            win.live_session.thread.stop()
            win.live_session.thread.wait(3000)


def test_a_finished_verdict_follows_a_language_switch(qapp, isolated_cal):
    """The verdict, the saved state and the forgotten state all re-render.

    A finished run has no armed target, so a language switch must render
    the endpoint rather than a round. Save stays spent, and Forget stays
    visible as a state.
    """
    from v2m.core.i18n import set_language
    from v2m.gui.calibration_card import CalibrationCard

    OFFSET = 20.0
    card = CalibrationCard(None)
    try:
        card.start()
        for target in list(card.run.targets):
            assert card.feed(target * 2.0 ** (OFFSET / 1200.0))
        found = tr("ui calibrate found").format(
            cents=format_number(OFFSET, 1, sign=True)
        )
        assert card.prompt.text() == found
        assert not card.btn_save.isHidden()

        set_language("en")
        card.retranslate()
        assert card.prompt.text() == tr("ui calibrate found").format(
            cents=format_number(OFFSET, 1, sign=True)
        )
        assert card.verdict.text() == tr("ui calibrate context")
        assert not card.btn_save.isHidden()

        card.btn_save.click()
        assert card.prompt.text() == tr("ui calibrate saved now")
        set_language("fr")
        card.retranslate()
        assert card.prompt.text() == tr("ui calibrate saved now")
        assert card.btn_save.isHidden(), "a spent save must not return"

        card.btn_forget.click()
        assert card.prompt.text() == tr("ui calibrate forgotten")
        set_language("en")
        card.retranslate()
        assert card.prompt.text() == tr("ui calibrate forgotten")
        assert card.verdict.isHidden()
    finally:
        set_language("fr")
        card.deleteLater()


def test_the_live_lines_follow_a_language_switch(qapp):
    """The heard pitch and a capture refusal re-render, never stay frozen."""
    from v2m.core import capture_failure
    from v2m.core.i18n import note_display, set_language
    from v2m.gui.calibration_card import CalibrationCard

    card = CalibrationCard(None)
    try:
        card.start()
        card.set_heard(440.0)
        assert card.heard_line.text() == tr("ui calibrate heard").format(
            note=note_display(69)
        )

        set_language("en")
        card.retranslate()
        assert card.heard_line.text() == tr("ui calibrate heard").format(
            note=note_display(69)
        )

        card.set_error("Access is denied", capture_failure.BLOCKED)
        assert card.error_line.text() == tr(capture_failure.BLOCKED)
        set_language("fr")
        card.retranslate()
        assert card.error_line.text() == tr(capture_failure.BLOCKED)
    finally:
        set_language("fr")
        card.deleteLater()

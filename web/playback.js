// The listening half of the page: render the take, start the two sources, move
// the playhead from the AUDIO clock, seek, and keep the voice/piano balance.
// The graph and its state live here so a stop, a seek and a slider move cannot
// disagree about which sources are sounding.
//
// The controller supplies the take, the roll/table and one `page` of status
// services; this module owns the playback AudioContext, its gain nodes and the
// clock.

import { startedContext } from "./audio.js";
import { BALANCE_DEFAULT, balanceGains, normalizeVoice, peakOf } from "./mix.js";
import { demoLoopsAfterSeek, demoRepeats } from "./demo.js";
import { logPlaybackFailure } from "./errors.js";
import { timeAtX } from "./playhead.js";
import { renderNotes } from "./piano.js";
import { BALANCE_KEY, MODE_KEY, resumeMode } from "./prefs.js";
import { formatClock } from "./readout.js";
import { midiToName } from "./segmenter.js";

const $ = (id) => document.getElementById(id);

export function createPlayback({ take, roll, table, page, remember }) {
  const {
    t,
    setStatus,
    setReadout,
    renderReadout,
    updateDemoLabel,
    getLang,
    isBusy = () => false,
  } = page;
  let listening = null; // null | "piano" | "mix"
  // One restart at a time: `seekTo` is async (the output graph may have to
  // start), so a second seek arriving meanwhile would stop the first take again
  // and race its start. Held arrows and a click during a restart are dropped.
  let seeking = false;
  let player = null; // the longer source: it decides when the take ends
  let voicePlayer = null;
  let playbackContext = null;
  let voiceGainNode = null;
  let pianoGainNode = null;
  let limiter = null;
  let peaks = { voice: 0, piano: 0 };
  let balance = BALANCE_DEFAULT; // 0 = piano alone, 1 = voice alone

  function updateListenLabels() {
    $("listen").textContent = t(listening === "piano" ? "listen_stop" : "listen");
    $("voice").textContent = t(listening === "mix" ? "listen_stop" : "listen_voice");
  }

  function applyBalance(smoothing = 0.02) {
    if (!voiceGainNode && !pianoGainNode) return;
    const gains = balanceGains(balance, peaks);
    const now = playbackContext ? playbackContext.currentTime : 0;
    for (const [node, value] of [
      [voiceGainNode, gains.voice],
      [pianoGainNode, gains.piano],
    ]) {
      if (!node) continue;
      if (smoothing > 0) node.gain.setTargetAtTime(value, now, smoothing);
      else node.gain.value = value;
    }
  }

  function updateClock(position) {
    $("clock-pos").textContent = formatClock(position, getLang());
    $("clock-total").textContent = formatClock(take.duration, getLang());
    $("clock").hidden = false;
    // The roll is a seek slider while a take exists: the second on the clock is
    // the value a screen reader reads when an arrow moves it.
    const rollElement = $("roll");
    if (rollElement.hasAttribute("role")) {
      // `aria-valuenow` is a MACHINE number: assistive tech parses a dot value,
      // never the page's separator. `aria-valuetext` carries the readable one.
      rollElement.setAttribute("aria-valuenow", Math.min(position, take.duration).toFixed(1));
      rollElement.setAttribute("aria-valuetext", formatClock(position, getLang()));
    }
  }

  function stop() {
    // Any stop ends the demo loop: the loop is a playback decision, and no
    // caller of a stop expects sound to come back a second later.
    take.looping = false;
    for (const source of [player, voicePlayer]) {
      if (!source) continue;
      source.onended = null;
      try {
        source.stop();
      } catch {
        // already stopped: the buffer ended on its own
      }
    }
    player = null;
    voicePlayer = null;
    voiceGainNode = null;
    pianoGainNode = null;
    limiter = null;
    if (playbackContext) {
      playbackContext.close();
      playbackContext = null;
    }
    listening = null;
    table.setPlayingIndex(-1);
    take.clearPlayback();
    // The mix listen built a concatenated view of the blocks. The buffers
    // already hold what they play, so keeping this view would hold the take
    // twice until the next export; a later listen rebuilds it on demand.
    take.releaseSamples();
    $("clock").hidden = true;
    // The readout keys on the clock: a stopped listen takes the note with it,
    // so nothing is left reading a take that no longer sounds.
    renderReadout();
    updateListenLabels();
    updateDemoLabel();
  }

  async function start(mode, offset = 0) {
    const notes = take.notes;
    const voice = mode === "mix" ? take.samples() : null;
    if (!notes.length || listening || (mode === "mix" && !voice)) return;
    if (isBusy()) return;
    listening = mode;
    take.mode = mode;
    remember(MODE_KEY, mode);
    updateListenLabels();
    setStatus("preparing");
    // Let the status paint: rendering a long take is one synchronous pass
    // (six partials per note), which would otherwise freeze a silent page.
    await new Promise((resolve) => setTimeout(resolve, 0));
    // A stop during the paint must not start a take the singer already ended.
    if (listening !== mode) return;
    // The step a throw came from: set BEFORE the call it names, so the line
    // reports what was running rather than the last thing that succeeded.
    let stage = "render";
    try {
      // The piano is rendered at the RECORDING's rate when both are played:
      // resampling one side would shift its timing against the other.
      const sr = voice ? take.sr : 44100;
      const piano = renderNotes(notes, { sr });
      const normalized = voice ? normalizeVoice(voice) : null;
      const voiceSamples = normalized ? normalized.samples : null;
      const duration = Math.max(piano.length, voiceSamples ? voiceSamples.length : 0) / sr;
      // A click in the roll starts the SAME buffer part-way: the take is not
      // re-rendered per seek, and the playhead resumes where the gesture is.
      const startAt = Math.max(0, Math.min(offset, Math.max(0, duration - 0.001)));
      stage = "audio engine";
      playbackContext = new AudioContext();
      // A browser with no output device leaves `resume()` pending for good, and
      // an unbounded await leaves the page on its preparing-playback sentence
      // with nothing playing. `startedContext` bounds that wait for the capture
      // path; the playback graph takes the SAME bound, and the catch below turns
      // it into the page's own playback sentence.
      if (!(await startedContext(playbackContext))) {
        throw new Error("the bound expired before the output started");
      }

      stage = "wiring";
      // Two sources, one limiter. The limiter replaces the whole-sum scaling a
      // baked mix could do: live faders cannot know the sum, so peaks that would
      // have clipped are tamed instead — below its threshold the graph is a wire.
      limiter = playbackContext.createDynamicsCompressor();
      limiter.threshold.value = -3;
      limiter.knee.value = 0;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.2;
      limiter.connect(playbackContext.destination);

      const sourceFor = (samples) => {
        const buffer = playbackContext.createBuffer(1, Math.max(1, samples.length), sr);
        buffer.copyToChannel(samples, 0);
        const source = playbackContext.createBufferSource();
        source.buffer = buffer;
        return source;
      };

      pianoGainNode = playbackContext.createGain();
      pianoGainNode.connect(limiter);
      player = sourceFor(piano);
      player.connect(pianoGainNode);
      if (voiceSamples) {
        voiceGainNode = playbackContext.createGain();
        voiceGainNode.connect(limiter);
        voicePlayer = sourceFor(voiceSamples);
        voicePlayer.connect(voiceGainNode);
      }
      peaks = { voice: normalized ? normalized.peak : 0, piano: peakOf(piano) };
      applyBalance(0); // the take starts at the balance the slider shows

      const longest = voiceSamples && voiceSamples.length > piano.length ? voicePlayer : player;
      longest.onended = () => {
        if (!listening) return; // an explicit stop already cleaned up
        const again = demoRepeats({ looping: take.looping, mode, notes });
        stop();
        if (again) {
          // Start the same take from its first second: a loop the singer has to
          // restart by hand is not a loop.
          take.looping = true;
          updateDemoLabel();
          start("mix", 0);
          return;
        }
        setStatus("listened");
      };
      stage = "start";
      player.start(0, startAt);
      if (voicePlayer) voicePlayer.start(0, startAt);
      // The take's duration is the slider's range, and the clock is offset by
      // the seek: one call publishes both facts.
      take.beginPlayback({
        duration,
        startAt,
        startedAt: playbackContext.currentTime - startAt,
      });
      updateSeekSurface();
      updateClock(startAt);
      requestAnimationFrame(tickPlayhead);
      setStatus("playing");
    } catch (error) {
      // Read the graph BEFORE `stop` closes it: the whole point of the line is
      // the state a bug report cannot see from a screenshot.
      const state = playbackContext ? playbackContext.state : "none";
      stop();
      setStatus("error_play");
      logPlaybackFailure(stage, error, state);
    }
  }

  function tickPlayhead() {
    if (listening === null || playbackContext === null) return;
    const { seconds, index } = take.advance(playbackContext.currentTime);
    const notes = take.notes;
    setReadout(index >= 0 ? midiToName(notes[index].midi) : "", "");
    updateClock(seconds);
    table.setPlayingIndex(index);
    roll.draw();
    if (seconds < take.duration) requestAnimationFrame(tickPlayhead);
  }

  /**
   * The roll's Tab stop and slider value, kept with the take it describes.
   *
   * With no notes there is nothing to hear, so the canvas keeps no tabindex and
   * no role: a slider that seeks nothing is the kind of control the page refuses
   * elsewhere (a reset with no take is disabled, not merely useless).
   */
  function updateSeekSurface() {
    const notes = take.notes;
    const canvas = $("roll");
    if (!notes.length) {
      for (const name of [
        "tabindex",
        "role",
        "aria-valuemin",
        "aria-valuemax",
        "aria-valuenow",
        "aria-valuetext",
      ]) {
        canvas.removeAttribute(name);
      }
      return;
    }
    const end = take.duration || notes[notes.length - 1].end;
    canvas.setAttribute("tabindex", "0");
    canvas.setAttribute("role", "slider");
    canvas.setAttribute("aria-valuemin", "0");
    canvas.setAttribute("aria-valuemax", end.toFixed(1));
    canvas.setAttribute("aria-valuenow", (take.playhead ?? 0).toFixed(1));
    canvas.setAttribute("aria-valuetext", formatClock(take.playhead ?? 0, getLang()));
  }

  /** A click in the roll hears the take from that second (see timeAtX). */
  function seekFromRoll(event) {
    if (!take.hasStream || !take.notes.length || isBusy()) return;
    const rect = $("roll").getBoundingClientRect();
    const [t0, t1] = roll.range();
    void seekTo(timeAtX(event.clientX - rect.left, t0, t1, rect.width));
  }

  /**
   * Hears the take from `seconds` — the one path a click and an arrow share.
   *
   * A seek restarts the SAME rendered take at a new offset (see `start`), and
   * the status names the second, so a reader who pressed an arrow hears where
   * playback resumed; `aria-valuetext` carries the same second to a screen
   * reader on the slider itself.
   */
  async function seekTo(seconds) {
    if (seeking) return;
    if (!take.hasStream || !take.notes.length || isBusy()) return;
    seeking = true;
    try {
      const [t0, t1] = roll.range();
      const target = Math.max(0, Math.min(seconds, t1));
      const mode = resumeMode({ stored: take.mode, hasVoice: take.hasSignal });
      // A seek repositions the demo loop instead of ending it, so the passage can
      // be re-heard while the balance is adjusted by ear.
      const keepLooping = take.looping;
      if (listening) stop();
      await start(mode, target);
      if (demoLoopsAfterSeek({ looping: keepLooping, playing: Boolean(listening) })) {
        take.looping = true;
        updateDemoLabel();
      }
      if (listening) {
        // The second is stored as a NUMBER: a later language switch formats it
        // with that language's clock instead of keeping the previous decimal.
        setStatus("seek_at", { position: target });
      }
    } finally {
      seeking = false;
    }
  }

  function keySeek(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const [t0, t1] = roll.range();
    const here = take.playhead ?? t0;
    const target =
      event.key === "ArrowLeft"
        ? here - 1
        : event.key === "ArrowRight"
          ? here + 1
          : event.key === "Home"
            ? t0
            : event.key === "End"
              ? t1
              : null;
    if (target === null) return;
    event.preventDefault(); // an arrow moves the take, never the page
    // A held arrow fires keydown over and over: the browser's auto-repeat is ONE
    // gesture, not one full restart per repeat. `seekTo` also refuses to start
    // while a restart is in flight, which covers a click landing mid-seek.
    if (event.repeat) return;
    void seekTo(target);
  }

  function toggle(mode) {
    if (listening) {
      stop();
      // The take is untouched; the LISTEN ended. "Take finished" belongs to a
      // capture stop, not to pressing "Stop listening".
      setStatus("listened");
    } else {
      start(mode);
    }
  }

  function setBalance(value, persist = true) {
    balance = Math.max(0, Math.min(1, value));
    $("balance").value = String(Math.round(balance * 100));
    applyBalance();
    if (persist) remember(BALANCE_KEY, balance);
  }

  function resetBalance() {
    setBalance(BALANCE_DEFAULT);
  }

  return {
    start,
    stop,
    toggle,
    seekFromRoll,
    keySeek,
    updateSeekSurface,
    updateListenLabels,
    setBalance,
    resetBalance,
    get balance() {
      return balance;
    },
  };
}

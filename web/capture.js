// The microphone's half of the page: opening the graph, draining the tap,
// sealing the take and closing everything again. The capture state lives here
// so a repaint, a theme switch or a second Stop cannot see a half-open one.
//
// The page supplies the take, the status/control callbacks and its one block
// handler; this module owns the AudioContext, the media stream and the tap
// node. Playback and file analysis are separate states.

import { startedContext } from "./audio.js";
import {
  insecurePageReason,
  logCaptureFailure,
  micErrorKey,
} from "./errors.js";
import { TAP_DRAINED, TAP_FLUSH, tapSource } from "./tap.js";

const BLOCK = 1024; // capture tap block (~21 ms at 48 kHz)
const $ = (id) => document.getElementById(id);

export function createCapture({
  take,
  isAnalyzing = () => false,
  onBlock,
  onNewTake,
  onStopped = () => {},
  setStatus,
  syncControls,
  draw,
  stopListening,
}) {
  let context = null;
  let node = null;
  let media = null;
  let stopping = null; // the teardown in flight, shared by every Stop click
  let starting = false; // a capture is opening, before its node exists

  // A start must also refuse while an earlier teardown is still draining; the
  // CONTROLS do not, because `stop` reopens them once the take is sealed, even
  // while its graph is still closing. That distinction is what lets a theme
  // repaint during a slow close offer Demo again.
  const busy = () => node !== null || starting || stopping !== null;
  const controlsBusy = () => node !== null || starting;
  const isCapturing = () => node !== null;

  /**
   * The tap's queue, drained before the page stops listening.
   *
   * `postMessage` queues an event: a Stop click while the main thread is busy
   * with a repaint leaves blocks waiting, and detaching `onmessage` on the click
   * drops them. The take then ends at the last block the page read, not the last
   * block the graph produced — and it is the last block that holds the note the
   * singer just finished.
   *
   * The flush asks the processor for its partial block and then a sentinel, on
   * the same port. MessagePort preserves order, so the sentinel can only arrive
   * after every block posted before it, which is what makes the queue empty when
   * it lands. The wait is bounded because a graph that is no longer rendering
   * cannot answer, and a dead context must not hold Stop: two seconds matches
   * the context-start bound, far beyond a healthy round trip (milliseconds).
   */
  async function drainTap(tap, timeoutMs = 2000) {
    await new Promise((resolve) => {
      let timer = 0;
      const finish = () => {
        clearTimeout(timer);
        tap.port.onmessage = null;
        resolve();
      };
      timer = setTimeout(finish, timeoutMs);
      tap.port.onmessage = (event) => {
        if (event.data === TAP_DRAINED) finish();
        else onBlock(event.data);
      };
      tap.port.postMessage(TAP_FLUSH);
    });
  }

  async function start() {
    if (busy() || isAnalyzing()) return;
    const insecure = insecurePageReason();
    if (insecure) {
      logCaptureFailure("microphone", { name: "insecure context", message: insecure });
      setStatus("error_insecure");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      // Never reaches the catch below: this browser has no capture API at all,
      // which the three mapped names cannot describe because nothing was asked.
      logCaptureFailure("microphone", {
        name: "mediaDevices unavailable",
        message: "this browser exposes no getUserMedia",
      });
      setStatus("error_mic");
      return;
    }
    stopListening();
    starting = true;
    $("record").disabled = true;
    // The microphone is not open until getUserMedia answers: say what the page
    // is doing, and close Demo/Listen for the whole permission prompt — not
    // only from the first block, which was the window a demo could steal.
    setStatus("preparing_mic");
    syncControls();
    // The example leaves at the Record click: renderGhost() reads busy(), and
    // the permission prompt can wait here before any block or node exists.
    draw();
    // Each label is set BEFORE the call it names, so the line reports the step
    // that was running when the browser threw: a fixed label would blame the
    // microphone for a worklet that never loaded.
    let stage = "audio engine";
    try {
      context = new AudioContext({ latencyHint: "interactive" });
      if (!(await startedContext(context))) {
        logCaptureFailure("audio engine", {
          name: "AudioContext did not start",
          message: context.state,
        });
        await stop(true);
        setStatus("error_mic");
        return;
      }
      stage = "worklet";
      const url = URL.createObjectURL(new Blob([tapSource(BLOCK)], { type: "text/javascript" }));
      try {
        await context.audioWorklet.addModule(url);
      } finally {
        // A rejected worklet load must not keep its blob URL for the page's life.
        URL.revokeObjectURL(url);
      }
      stage = "microphone";
      // Raw input on purpose: the browser's own filters rewrite the signal
      // BEFORE the analyser sees it, exactly like the Windows endpoint chain.
      media = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
        },
      });
      take.start(context.sampleRate);
      onNewTake();
      draw();
      stage = "audio engine"; // wiring the open stream is the graph again
      const source = context.createMediaStreamSource(media);
      node = new AudioWorkletNode(context, "block-tap", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      node.port.onmessage = (event) => onBlock(event.data);
      source.connect(node);
      node.connect(context.destination); // keeps the graph pulling; the tap is silent
      $("stop").disabled = false;
      starting = false;
      setStatus("listening");
      // The node is the capture now: close Demo and Listen from this first
      // moment, not from the first note the table happens to draw.
      draw();
    } catch (error) {
      logCaptureFailure(stage, error);
      await stop(true);
      setStatus(micErrorKey(error));
    }
  }

  async function stop(failed = false) {
    // One teardown at a time: the drain awaits, so a second Stop must join the
    // first instead of draining the same queue twice or closing its context.
    if (stopping) return stopping;
    stopping = (async () => {
      // The microphone is already ending: say so instead of leaving "sing" on
      // screen while the queue drains.
      setStatus("stopping");
      $("stop").disabled = true;
      // The input ends BEFORE the drain, so the partial block is the audio the
      // singer produced up to the click, not the silence after it.
      const tap = node;
      if (media) {
        for (const track of media.getTracks()) track.stop();
        media = null;
      }
      if (tap) await drainTap(tap);
      // The node STAYS the capture's flag until the take is sealed: a repaint
      // during the drain (`onBlock` schedules one; a theme or language switch
      // draws) must not re-enable Demo or Listen while late blocks arrive.
      take.flush();
      if (tap) tap.disconnect();
      if (context) {
        const dying = context;
        context = null;
        try {
          await dying.close();
        } catch {
          // The graph is gone either way; the teardown below must still reset
          // the controls instead of leaving the page mid-capture.
        }
      }
      // Hold the capture flag through the close: a theme or language repaint
      // during a slow close must not offer Demo on top of a teardown that is
      // still finishing. The take is sealed and the port is detached, so this
      // flag no longer gates audio — only the controls, until one final draw.
      node = null;
      starting = false;
      $("record").disabled = false;
      $("stop").disabled = true;
      if (!failed) setStatus("stopped");
      $("level").style.width = "0%";
      draw();
    })();
    try {
      await stopping;
    } finally {
      stopping = null;
    }
    // The take is sealed and the teardown flag is gone: a caller that reacts
    // to a finished capture (the companion request) sees a closed capture.
    if (!failed) onStopped();
  }

  return { start, stop, busy, controlsBusy, isCapturing };
}

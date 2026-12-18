// The page's failure vocabulary: which sentence a rejected microphone gets,
// why an insecure page cannot ask at all, and the console lines a bug report
// needs. These are pure decisions about an error, so they live beside the
// audio code rather than in the page's DOM controller.

/**
 * The sentence for a capture that failed, by the browser's own reason.
 *
 * Only the three names the browser really rejects with are mapped, and each is
 * something a reader can act on: the permission (`NotAllowedError` — refused,
 * or a page that is not a secure context), no device (`NotFoundError`), a device
 * another application holds (`NotReadableError`). Anything else came from this
 * page's own audio graph — a worklet that never loaded — so the fallback must
 * stay neutral instead of sending the reader to the microphone's settings.
 */
export function micErrorKey(error) {
  switch (error?.name) {
    case "NotAllowedError":
      return "error_mic_blocked";
    case "NotFoundError":
      return "error_mic_missing";
    case "NotReadableError":
      return "error_mic_busy";
    default:
      return "error_mic";
  }
}

/**
 * The console line for a capture that failed.
 *
 * The sentence answers the singer; a bug report needs the machine's facts, and
 * only the console can carry them without cluttering the page. The STAGE comes
 * first because one name means two things here: a `NotAllowedError` thrown by
 * getUserMedia is a refused permission, while the same name thrown by the
 * worklet's module load is this page's own audio graph — and the sentence alone
 * cannot say which of the two ran.
 */
export function logCaptureFailure(stage, error) {
  const name = error?.name || "unknown error";
  const message = error?.message ? `: ${error.message}` : "";
  console.error(`capture failed [${stage}]: ${name}${message}`);
}

/**
 * The console line for a playback that failed.
 *
 * The page answers `error_play` and says nothing else, so a bug report has no
 * facts to send. The STAGE names the step that was running (the take's own
 * render, the graph, its wiring, the first sample), and the graph's state says
 * whether an output ever opened: `suspended` past the bound is a dead output,
 * while `running` with a throw is a bug in this page — the same two facts the
 * microphone path prints, which is what makes the two lines readable together.
 */
export function logPlaybackFailure(stage, error, state) {
  const name = error?.name || "unknown error";
  const message = error?.message ? `: ${error.message}` : "";
  console.error(`playback failed [${stage}]: AudioContext ${state}; ${name}${message}`);
}

/**
 * Why this page cannot ask for a microphone at all, or null when it can.
 *
 * Outside a secure context the browser hides `navigator.mediaDevices`, so a page
 * served over plain http from a LAN address never even prompts — telling the
 * reader to check the permission sends them to a setting that cannot help. The
 * fix is to serve the folder (`python -m http.server`) or to use the published
 * https address. No `file:` arm: a page of ES modules never loads from a local
 * file at all, so that branch could only be dead code — while the sentence
 * still names the local file, because that is where a reader who ends up here
 * most often started.
 */
export function insecurePageReason() {
  return isSecureContext ? null : "the page is not served over https or localhost";
}

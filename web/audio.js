// One bounded audio-context start, shared by capture and playback.
//
// `AudioContext.resume()` settles only once an output device can actually
// start: a browser with no sound card — a headless CI run, a machine whose
// audio service is off — leaves the promise pending for good. Both audio
// paths need the same bound, or one of them can sit on a status sentence with
// nothing sounding.

/**
 * Resumes the audio graph, but never waits on it forever.
 *
 * Two seconds is far beyond a healthy start (milliseconds) and short enough to
 * report a dead output as the audio-engine failure it is.
 */
export async function startedContext(context) {
  if (context.state === "running") return true;
  await Promise.race([
    context.resume().catch(() => {}),
    new Promise((done) => setTimeout(done, 2000)),
  ]);
  return context.state === "running";
}

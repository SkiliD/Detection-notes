// The take's two downloads: the MIDI that says what should be played, and the
// archive that keeps the recording, the reading and the notice together.
//
// The take, its samples and the page's language are supplied by the controller;
// this module owns the file names, the bundle's readme and the blob lifetime.

import { buildBundle } from "./bundle.js";
import { writeMidi } from "./midi.js";

/**
 * Hand bytes to the browser as a download.
 *
 * The click STARTS the download, it does not finish it: the browser still has
 * to fetch the blob. Revoking in this same task can cancel that fetch before a
 * byte is read — a click that produces no file at all — so the URL outlives the
 * task it was handed to and is released a moment later.
 */
function download(bytes, name, type) {
  const blob = new Blob([bytes], { type });
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// One clock for every exported name: two files of the same take must sort
// together, and a reader must be able to tell which came first.
const stamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");

export function createExports({ take, t, getLang, setStatus }) {
  function exportMidi() {
    const notes = take.notes;
    if (!notes.length) return;
    download(writeMidi(notes), `prise-web-${stamp()}.mid`, "audio/midi");
  }

  /**
   * Everything the page holds about the take, in one archive.
   *
   * The MIDI says what should be played; only the audio says what was sung, and
   * only the JSON says how it was measured. Someone who wants to re-run the
   * analysis, compare two takes or improve the algorithm needs all three, plus a
   * notice they can read without knowing the format.
   */
  async function exportBundle() {
    const notes = take.notes;
    const samples = take.samples();
    if (!notes.length || !samples) return;
    const lang = getLang();
    const readme = [
      t("bundle_readme_intro"),
      "",
      t("bundle_readme_audio"),
      t("bundle_readme_notes"),
      t("bundle_readme_midi"),
    ].join("\n");
    try {
      // The archive is packed on the way out, so this waits for the browser's
      // deflate; a refused stream is not fatal, `zip.js` then stores the entries.
      const bundle = await buildBundle({
        notes,
        samples,
        sr: take.sr,
        midi: writeMidi(notes),
        readme: `${readme}\n`,
        readmeName: lang === "fr" ? "LISEZ-MOI.txt" : "README.txt",
        source: take.source,
        language: lang,
        stamp: stamp(),
      });
      download(bundle.bytes, bundle.name, "application/zip");
    } catch {
      setStatus("error_bundle");
    } finally {
      // The archive has already copied the samples it packs. Keeping this
      // concatenation would leave the page holding the take TWICE for the rest
      // of the session — the blocks ARE the take, this was only a view of them,
      // and a second listen or export rebuilds it when it is asked for.
      take.releaseSamples();
    }
  }

  return { exportMidi, exportBundle };
}

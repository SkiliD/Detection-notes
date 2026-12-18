// The page controller: wire the DOM, keep the status/language/theme and run
// the demo/file workflows. The microphone and a dropped file go through the
// SAME live chain (`WebTake`), so a file is analysed exactly like a take — the
// web page has no offline pipeline to fall back on (librosa/pYIN stay desktop).
//
// The working parts live beside this file: `capture.js` owns the microphone
// graph, `playback.js` the output graph and clock, `roll.js` the canvas,
// `table.js` the notes/intonation, `export.js` the downloads and `errors.js`
// the failure vocabulary. This file composes them and never re-implements
// their state.

import { midiToName } from "./segmenter.js";
import { wavBytes } from "./bundle.js";
import { createCapture } from "./capture.js";
import { companionResultKey, requestCompanion } from "./companion.js";
import { DEMO_SR, demoGhostNotes, demoTake } from "./demo.js";
import { createExports } from "./export.js";
import { ghostVisible } from "./ghost.js";
import {
  BALANCE_KEY,
  LANG_KEY,
  MODE_KEY,
  THEME_KEY,
  readStoredBalance,
  readStoredChoice,
  resumeMode,
  themeFor,
} from "./prefs.js";
import { createPlayback } from "./playback.js";
import { formatClock, formatHz, formatNumber } from "./readout.js";
import { createRoll } from "./roll.js";
import { spaceTogglesPlayback } from "./shortcuts.js";
import { createTable } from "./table.js";
import { WebTake } from "./take.js";
import { fill } from "./text.js";

const $ = (id) => document.getElementById(id);
const guide = document.querySelector("details.guide");
// The last sheet state `syncGuide` saw: a startup sync (aria only) must not
// look like a close and move the reader's keyboard.
let guideShown = false;

const THEME_LABELS = { dark: "theme_dark", light: "theme_light" };
const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)") ?? null;

/**
 * The stored theme, or null when storage is unavailable.
 *
 * A blocked storage must not stop the page from opening: the same rule then
 * answers with the system's preference, which is what a first visit gets.
 */
function readStoredTheme() {
  try {
    return localStorage.getItem(THEME_KEY);
  } catch {
    return null;
  }
}

let strings = { fr: {}, en: {} };
let lang = "fr";
let analyzing = false; // a file or the demo is replacing the take
let statusState = { key: "idle", values: {} }; // #status, so a language switch can re-render it
// The opt-in desktop analysis is a separate line beside #status, never a
// replacement for the page's own reading. `companionView` is null (hidden), a
// message key, or the four facts of a finished report; the token discards a
// late answer after the take or the checkbox changed.
let companionView = null;
let companionAnalyzing = false;
let companionToken = 0;
let drawing = false;

const t = (key) => strings[lang][key] ?? key;

// The take's signal, analysis stream and playback facts have ONE owner:
// `take` (web/take.js). The controller owns the DOM wiring; the audio graphs
// are the capture and playback controllers below.
const take = new WebTake();
// The capture controller is assigned last: the playback and roll close over it
// through optional lookups, and none of those callbacks runs while wiring.
let capture;
const exports = createExports({
  take,
  t,
  getLang: () => lang,
  setStatus,
});
const table = createTable({
  take,
  t,
  getLang: () => lang,
  syncControls: () => syncControls(),
});
const roll = createRoll({
  take,
  isCapturing: () => capture?.isCapturing() ?? false,
  getLang: () => lang,
});
const playback = createPlayback({
  take,
  roll,
  table,
  page: {
    t,
    setStatus,
    setReadout,
    renderReadout,
    updateDemoLabel,
    getLang: () => lang,
    isBusy: () => capture?.busy() || analyzing,
  },
  remember,
});
capture = createCapture({
  take,
  isAnalyzing: () => analyzing,
  onBlock,
  onNewTake: () => {
    table.reset();
    clearCompanion();
  },
  onStopped: () => requestCompanionForTake(),
  setStatus,
  syncControls,
  draw,
  stopListening: () => playback.stop(),
});
let theme = "light"; // "light" | "dark": the sheet the page is painted on

// The head script painted the first frame; this re-derives the SAME decision
// through the tested rule, so the module and that paint cannot disagree.
theme = themeFor({ stored: readStoredTheme(), prefersDark: prefersDark?.matches ?? false });
document.documentElement.dataset.theme = theme;

function renderStatus() {
  const values = { ...statusState.values };
  // A seek's second is a NUMBER, not the sentence's already-formatted text:
  // re-render it through the language's clock on every switch.
  if (typeof values.position === "number") values.time = formatClock(values.position, lang);
  $("status").textContent = fill(t(statusState.key), values);
}

function setStatus(key, values = {}) {
  statusState = { key, values };
  renderStatus();
}

/**
 * The companion's own line: a message key, or the desktop's three facts next
 * to the page's reading. `#status` and the notes table are never touched.
 */
function renderCompanion() {
  const line = $("companion-status");
  const retry = $("companion-retry");
  if (!companionView) {
    line.hidden = true;
    line.textContent = "";
    retry.hidden = true;
    return;
  }
  let key = companionView.key;
  let values = companionView.values ?? {};
  if (companionView.report) {
    const report = companionView.report;
    key = report.notes === 1 ? "companion_report_one" : "companion_report";
    values = {
      notes: formatNumber(report.notes, 0, lang),
      bpm: report.bpm === null ? t("none") : formatNumber(report.bpm, 1, lang),
      meter: report.meter ?? t("none"),
      key: report.key ?? t("none"),
    };
  }
  line.textContent = fill(t(key), values);
  line.hidden = false;
  retry.hidden = !companionView.retry;
}

function setCompanionView(view) {
  companionView = view;
  renderCompanion();
}

/** Hide the companion line and discard any request still in flight. */
function clearCompanion() {
  companionToken += 1;
  companionAnalyzing = false;
  companionView = null;
  renderCompanion();
}

/**
 * Ask the companion for the take already sealed on the page.
 *
 * Only the opt-in checkbox starts a request, and only once a take exists and
 * no capture or file analysis owns the page. The WAV is built before the
 * samples are released: the page keeps its own reading and the companion
 * report stays a separate line.
 */
async function requestCompanionForTake() {
  if (!$("companion").checked) {
    clearCompanion();
    return;
  }
  if (capture.busy() || analyzing || companionAnalyzing) return;
  const samples = take.samples();
  if (!samples || !samples.length) return;
  const token = ++companionToken;
  companionAnalyzing = true;
  setCompanionView({ key: "companion_analyzing", values: {} });
  try {
    const wav = wavBytes(samples, take.sr);
    take.releaseSamples();
    const result = await requestCompanion(wav);
    if (token !== companionToken) return;
    if (result.ok) {
      const raw = result.report;
      const count = typeof raw.n_notes === "number" ? raw.n_notes : null;
      const bpm = typeof raw.tempo?.bpm === "number" ? raw.tempo.bpm : null;
      setCompanionView({
        report: {
          notes: count ?? (Array.isArray(raw.notes) ? raw.notes.length : 0),
          bpm,
          meter: typeof raw.meter === "string" ? raw.meter : null,
          key: typeof raw.key?.best === "string" ? raw.key.best : null,
        },
        values: {},
        retry: false,
      });
    } else {
      setCompanionView({ key: companionResultKey(result), values: {}, retry: true });
    }
  } finally {
    if (token === companionToken) {
      companionAnalyzing = false;
    }
  }
}

function applyLanguage() {
  for (const el of document.querySelectorAll("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n);
  }
  // An aria-label is a label, not content: it must follow the language too,
  // and textContent would have wiped the input it belongs to.
  for (const el of document.querySelectorAll("[data-i18n-aria]")) {
    el.setAttribute("aria-label", t(el.dataset.i18nAria));
  }
  // Its label follows the LOOP as well as the language, so the generic scan
  // above is corrected rather than trusted.
  updateDemoLabel();
  // The status is the take's state, not a static label. Rewrite it from its
  // key and values, or a language switch would replace "microphone open" with
  // the idle sentence while the microphone is still open — or lose the second
  // a seek named.
  renderStatus();
  renderCompanion();
  $("lang").textContent = lang === "fr" ? "EN" : "FR";
  // The theme word names the CURRENT appearance, as the desktop's selector
  // does: it is a state, not an instruction, so a dark page says "Sombre".
  $("theme").textContent = t(THEME_LABELS[theme]);
  $("theme").title = t("theme_aria");
  document.documentElement.lang = lang;
  document.title = t("page_title");
  table.reset();
  playback.updateListenLabels();
  draw();
}

function setTheme(next) {
  theme = next;
  document.documentElement.dataset.theme = theme;
  roll.invalidate(); // the canvas reads the sheet, so drop its cached colours
  $("theme").textContent = t(THEME_LABELS[theme]);
  draw();
}

function toggleTheme() {
  const next = theme === "dark" ? "light" : "dark";
  setTheme(next);
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    // no storage: the choice still holds for this visit
  }
}

/**
 * The live readout, written only when a value CHANGES.
 *
 * `#note` is the page's polite live region, and a frame handler would otherwise
 * re-assign its text dozens of times a second while one note is held: an
 * unchanged string announced at that rate is noise, not a reading. The Hz line
 * sits BESIDE the region rather than inside it for the same reason — it moves
 * on every frame.
 */
function setReadout(name, hz) {
  const note = $("note");
  if (note.textContent !== name) note.textContent = name;
  const line = $("hz");
  if (line.textContent !== hz) line.textContent = hz;
  renderReadout();
}

/**
 * The readout's visibility, from the two facts that own it: a capture and a
 * playhead. It prints the note being sung or played, its hertz, and — while a
 * microphone feeds it — the level meter; with neither it would be an empty
 * ruled band under the roll, so it leaves the page.
 *
 * The clock is the page's own "a take is sounding" fact (the playback module
 * shows and hides it), so the section does not flicker between two notes.
 * Called by `setReadout` (a playback writes the note between draws) and by
 * `syncControls` (a capture opens, closes, or a listen stops).
 */
function renderReadout() {
  const sounding = !$("clock").hidden;
  $("readout").hidden = !capture.isCapturing() && !sounding;
  for (const gauge of document.querySelectorAll(".meter, .meter-label")) {
    gauge.hidden = !capture.isCapturing();
  }
}

function onBlock(block) {
  if (!take.hasStream) return;
  const { level } = take.capture(block);
  $("level").style.width = `${Math.min(100, (level / 0.08) * 100)}%`;
  const reading = take.reading();
  // An empty slot, not a dash: the readout is where a NOTE goes, and a 52 px
  // em dash reads as a stray rule on the page.
  setReadout(reading ? midiToName(reading.midi) : "", formatHz(reading?.hz, lang));
  scheduleDraw();
}

function scheduleDraw() {
  if (drawing) return;
  drawing = true;
  requestAnimationFrame(() => {
    drawing = false;
    draw();
  });
}

function draw() {
  roll.draw();
  // The seek surface follows the take, not the frame: a table rebuild is the
  // one event that can change its range or its Tab state.
  if (table.draw()) playback.updateSeekSurface();
  renderGhost();
}

/**
 * The example is the page's state before the first take, and this is its only
 * writer: the canvas ghost, its role and label, the caption and the empty
 * sentence all follow the same signal/busy/analyzing decision.
 */
function renderGhost() {
  const hasSignal = take.hasSignal;
  const visible = ghostVisible({ hasSignal, busy: capture.busy(), analyzing });
  const canvas = $("roll");
  const example = $("example");
  const wasGhost = canvas.dataset.ghost === "true";
  roll.setGhost(visible ? demoGhostNotes() : null);
  if (visible) {
    canvas.dataset.ghost = "true";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", t("example_aria"));
    for (const name of [
      "tabindex",
      "aria-valuemin",
      "aria-valuemax",
      "aria-valuenow",
      "aria-valuetext",
    ]) {
      canvas.removeAttribute(name);
    }
    example.textContent = t("example");
    example.hidden = false;
  } else {
    delete canvas.dataset.ghost;
    if (canvas.getAttribute("role") === "img") canvas.removeAttribute("role");
    canvas.setAttribute("aria-label", t("roll_aria"));
    example.textContent = "";
    example.hidden = true;
  }
  table.setEmpty(hasSignal ? "empty_take" : "empty_first");
  if (visible !== wasGhost) roll.draw();
}

/**
 * The controls' enabled state, from the take and the capture.
 *
 * It depends on the capture's state, `analyzing` and `take`, NOT on the notes
 * table: a capture must close Demo and the file picker while the permission
 * prompt is still open, and a file analysis must close everything that could
 * replace the take. `table.draw`
 * rebuilds the table only when its own signature changes, so this sync runs on
 * EVERY draw — behind that guard, a repaint could leave the buttons stale
 * while a late block was still arriving.
 */
function syncControls() {
  const notes = take.notes;
  const busy = capture.controlsBusy() || analyzing;
  $("export").disabled = notes.length === 0;
  $("bundle").disabled = notes.length === 0 || !take.hasSignal;
  $("listen").disabled = notes.length === 0 || busy;
  $("voice").disabled = notes.length === 0 || busy || !take.hasSignal;
  $("balance").disabled = !take.hasSignal;
  // A reset with no take would move a slider that does nothing: the two
  // controls share the "there is a voice to balance" condition.
  $("balance-reset").disabled = !take.hasSignal;
  $("demo").disabled = busy;
  $("guide-demo").disabled = busy;
  // The file picker replaces the take too. A live capture with an open file
  // dialog is a microphone the singer can no longer see or stop; close the
  // label as well, or its pointer cursor still promises the press.
  const picker = $("file");
  picker.disabled = busy;
  picker.closest(".file")?.classList.toggle("is-disabled", busy);
  // A capture opens or closes, or a listen stops: the readout and its gauge
  // follow both facts (a playback's own note also refreshes them).
  renderReadout();
}

/**
 * The sample take, so the listening path can be tried with no microphone at
 * all. The samples go through `take.load` like any dropped file: the notes and
 * their cents are the real chain's answer, never a written-out table.
 */
async function beginAnalysis() {
  if (capture.busy() || analyzing) return false;
  clearCompanion();
  playback.stop();
  analyzing = true;
  setStatus("analyzing");
  $("record").disabled = true;
  $("stop").disabled = true;
  syncControls();
  // Hide the example at the file or Demo gesture, before decoding or loading
  // can wait: renderGhost() reads analyzing.
  draw();
  await new Promise((resolve) => setTimeout(resolve, 0)); // let the status paint
  return true;
}

/** The one exit from a file/demo analysis, successful or not. */
function finishAnalysis() {
  analyzing = false;
  $("record").disabled = false;
  syncControls();
  draw();
}

async function loadDemo() {
  if (!(await beginAnalysis())) return;
  let loaded = false;
  try {
    take.load(demoTake(), DEMO_SR, "demo");
    table.reset();
    setStatus("demo_ready");
    loaded = true;
  } finally {
    finishAnalysis();
  }
  if (loaded) requestCompanionForTake();
}

/**
 * The demo button: ONE gesture that loads the sample take and hears it, again
 * and again, until it is pressed once more. No microphone, no second button.
 */
async function toggleDemo() {
  if (capture.busy() || analyzing) return;
  if (take.looping) {
    playback.stop();
    setStatus("demo_stopped");
    return;
  }
  await loadDemo();
  const notes = take.notes;
  if (!notes.length) return;
  take.looping = true;
  updateDemoLabel();
  // Voice + piano: the loop exists to judge the balance by ear.
  playback.start("mix");
}

/**
 * The help control: opens the tutorial the page keeps folded.
 *
 * The sheet sits below the notes, so a reader who presses "Help" would open a
 * block they cannot see. Opening it therefore moves the PAGE to the sheet's
 * top, then puts the keyboard on its summary without a second scroll: focusing
 * first let the browser scroll the bare minimum, which left the steps under the
 * fold and only the title line on screen. The sheet itself owns `open` (a click
 * on its summary changes it too), so `syncGuide` reads the element and keeps
 * the button's `aria-expanded` on the same fact.
 */
function toggleGuide() {
  guide.open = !guide.open;
  if (!guide.open) return;
  guide.scrollIntoView({ block: "start" });
  guide.querySelector("summary")?.focus({ preventScroll: true });
}

/**
 * `aria-expanded` follows the sheet, and a close made inside it returns the
 * keyboard to the page without moving the scroll: closing from Help leaves
 * focus on Help, while the title's own close puts it back on the notes.
 */
function syncGuide() {
  const help = $("help");
  const wasOpen = guideShown;
  guideShown = guide.open;
  help.setAttribute("aria-expanded", String(guide.open));
  if (!wasOpen || guide.open || document.activeElement === help) return;
  const notes = $("notes-table");
  const back = notes && notes.offsetParent !== null ? notes : help;
  back.focus({ preventScroll: true });
}

/**
 * The tutorial's own way into the demo, from its first step.
 *
 * Step one says "sing", which a newcomer cannot do before anything has been
 * heard — and the transport button is a whole section further down. So the step
 * carries a second door to the SAME gesture, and closes the sheet on the way so
 * the roll and the notes the demo produces are on screen instead of below a
 * folded tutorial. It never stops the loop: the transport button and Space own
 * that gesture, and a control that says "hear an example" must not silence it.
 */
async function hearExample() {
  guide.open = false;
  if (take.looping) return; // already sounding: closing the sheet is the whole gesture
  await toggleDemo();
}

/**
 * The paper copy: the sheet is printed WITH its tutorial, which the screen
 * keeps folded.
 *
 * A printer has no pointer, so the sheet is opened for the print and put back
 * afterwards — including when the dialog is cancelled, which is why the state
 * is remembered instead of assumed. `beforeprint`/`afterprint` are fired by
 * every engine this page targets for both Ctrl+P and `window.print()`.
 */
let guideWasOpen = false;

function listenForPrint() {
  window.addEventListener("beforeprint", () => {
    guideWasOpen = guide.open;
    guide.open = true;
  });
  window.addEventListener("afterprint", () => {
    guide.open = guideWasOpen;
  });
  $("print").addEventListener("click", () => window.print());
}

async function analyzeFile(file) {
  if (!(await beginAnalysis())) return;
  let decoder = null;
  let loaded = false;
  try {
    decoder = new AudioContext();
    const buffer = await decoder.decodeAudioData(await file.arrayBuffer());
    take.load(buffer.getChannelData(0), buffer.sampleRate, "file");
    table.reset();
    setStatus("ready");
    loaded = true;
  } catch {
    setStatus("error_file");
  } finally {
    if (decoder) {
      try {
        await decoder.close();
      } catch {
        // The decoding result is already decided; a close failure changes none
        // of it, and the page still has a take (or its error sentence).
      }
    }
    finishAnalysis();
  }
  if (loaded) requestCompanionForTake();
}

/**
 * A remembered choice, written through one gate.
 *
 * `localStorage`, not the tab's session: a preference that suited a room and a
 * habit should still be there next time the page is opened.
 */
function remember(key, value) {
  try {
    localStorage.setItem(key, String(value));
  } catch {
    // Storage can be blocked (private mode). The value still holds for the
    // open page, which is all any of these choices need to work.
  }
}

function updateDemoLabel() {
  $("demo").textContent = t(take.looping ? "demo_stop" : "demo");
}

async function init() {
  try {
    const response = await fetch("strings.json");
    strings = await response.json();
  } catch {
    // A missing strings file must not blank the page: the keys themselves
    // stay readable, which is enough to see the controls.
  }
  // The remembered choices are read BEFORE the first paint, so the page opens
  // in the language and the balance the singer left it in.
  let openingBalance = null;
  try {
    lang = readStoredChoice(localStorage.getItem(LANG_KEY), ["fr", "en"]) ?? lang;
    take.mode = readStoredChoice(localStorage.getItem(MODE_KEY), ["piano", "mix"]) ?? take.mode;
    openingBalance = readStoredBalance(localStorage.getItem(BALANCE_KEY));
  } catch {
    // no storage: the defaults are still a usable page
  }
  applyLanguage();
  playback.setBalance(openingBalance ?? playback.balance, false);
  $("record").addEventListener("click", async () => {
    await capture.start();
    // The teardown clears its busy flag after its own draw, so an empty or
    // failed capture gets its final paint here, once the capture is closed.
    draw();
  });
  $("demo").addEventListener("click", toggleDemo);
  $("companion").addEventListener("change", () => {
    if ($("companion").checked) requestCompanionForTake();
    else clearCompanion();
  });
  $("companion-retry").addEventListener("click", () => requestCompanionForTake());
  $("guide-demo").addEventListener("click", hearExample);
  listenForPrint();
  $("guide-close").addEventListener("click", () => {
    guide.open = false;
  });
  $("stop").addEventListener("click", async () => {
    await capture.stop();
    draw();
  });
  $("export").addEventListener("click", () => exports.exportMidi());
  $("bundle").addEventListener("click", () => exports.exportBundle());
  $("listen").addEventListener("click", () => playback.toggle("piano"));
  $("voice").addEventListener("click", () => playback.toggle("mix"));
  $("roll").addEventListener("click", playback.seekFromRoll);
  $("roll").addEventListener("keydown", playback.keySeek);
  $("balance").addEventListener("input", () => {
    // Live faders: the take keeps sounding, no render and no seek, because
    // the sources are untouched — only two gains move (smoothed, so a fast
    // drag does not zipper).
    playback.setBalance(Number($("balance").value) / 100);
  });
  $("theme").addEventListener("click", toggleTheme);
  $("help").addEventListener("click", toggleGuide);
  guide.addEventListener("toggle", syncGuide);
  syncGuide();
  // The system is followed only while the page has no choice of its own: the
  // moment the singer picks one, their preference outranks the operating
  // system for good.
  prefersDark?.addEventListener("change", (event) => {
    if (readStoredTheme() === null) setTheme(event.matches ? "dark" : "light");
  });
  $("balance-reset").addEventListener("click", () => {
    // The reference the page shipped with, in one gesture: one press instead
    // of aiming a 5-cent step at exactly 50.
    playback.resetBalance();
  });
  document.addEventListener("keydown", (event) => {
    // A capture owns the page: its own buttons are disabled, and starting a
    // playback over a live take is not a gesture the singer asked for.
    if (capture.busy() || analyzing) return;
    if (!take.hasStream || !take.notes.length) return;
    const target = event.target;
    if (
      !spaceTogglesPlayback({
        key: event.key,
        tagName: target?.tagName,
        editable: target?.isContentEditable === true,
        ctrl: event.ctrlKey,
        meta: event.metaKey,
        alt: event.altKey,
        shift: event.shiftKey,
      })
    ) {
      return;
    }
    event.preventDefault(); // the page must not scroll under the take
    playback.toggle(resumeMode({ stored: take.mode, hasVoice: take.hasSignal }));
  });
  $("file").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) analyzeFile(file);
    event.target.value = "";
  });
  $("lang").addEventListener("click", () => {
    lang = lang === "fr" ? "en" : "fr";
    remember(LANG_KEY, lang);
    applyLanguage();
  });
  window.addEventListener("resize", scheduleDraw);
  draw();
}

init();
export { roll };

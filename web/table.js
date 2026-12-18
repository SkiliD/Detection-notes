// The notes table: the take's rows, the intonation summary below them, and the
// one row the playhead is sounding. It owns the table's rebuild signature so a
// draw per frame does not rebuild nodes that did not change.
//
// The controller supplies the take, the language and the status/control sync;
// this module touches the table and the row follow, which asks before moving
// the page. The seek surface follows a rebuild reported by `draw()`.

import { centsVerdict, formatCents } from "./cents.js";
import { summarizeIntonation } from "./intonation.js";
import { playingRowScroll } from "./playhead.js";
import {
  formatNumber,
  intonationLineKey,
  intonationNumbers,
} from "./readout.js";
import { midiToName } from "./segmenter.js";
import { fill } from "./text.js";

const $ = (id) => document.getElementById(id);

export function createTable({ take, t, getLang, syncControls }) {
  let rowsSignature = "";
  let emptyKey = null;

  function reset() {
    rowsSignature = "";
  }

  function setEmpty(key) {
    emptyKey = key;
    $("empty").textContent = t(emptyKey);
  }

  function tendencyText(tendency) {
    if (tendency === "sharp") return t("intonation_sharp");
    if (tendency === "flat") return t("intonation_flat");
    if (tendency === "even") return t("intonation_even");
    return "";
  }

  /**
   * One line per kind of habit (register, position), naming only the groups the
   * evidence backs: a group of three notes leans however those three notes
   * leaned, so it stays unsaid — the desktop's rule, and the reason the line can
   * vanish instead of printing a dash.
   */
  function renderLeanLine(id, labelKey, groups) {
    const line = $(id);
    const items = [];
    for (const [nameKey, lean] of groups) {
      if (!lean) continue;
      items.push(
        fill(t("lean_line"), {
          name: t(nameKey),
          tendency: t(lean.mean > 0 ? "intonation_sharp" : "intonation_flat"),
        }),
      );
    }
    line.textContent = items.length ? `${t(labelKey)} — ${items.join(" · ")}` : "";
    line.hidden = !items.length;
  }

  /**
   * The take's intonation in one line: how many notes sat on their key, and the
   * lean only when the desktop's own evidence rule backs it. Silence, not a
   * row of zeros, when there is no note to summarise.
   */
  function renderIntonation(notes) {
    const line = $("intonation");
    const summary = summarizeIntonation(notes);
    if (!summary.n) {
      line.hidden = true;
      line.textContent = "";
      $("registers").hidden = true;
      $("registers").textContent = "";
      $("position").hidden = true;
      $("position").textContent = "";
      return;
    }
    const sentence = fill(
      t(intonationLineKey(summary)),
      intonationNumbers(summary, getLang()),
    );
    const tendency = tendencyText(summary.tendency);
    line.textContent = tendency ? `${sentence} — ${tendency}` : sentence;
    line.hidden = false;
    renderLeanLine(
      "registers",
      "registers_label",
      [
        ["register_low", summary.byRegister?.low],
        ["register_mid", summary.byRegister?.mid],
        ["register_high", summary.byRegister?.high],
      ],
    );
    renderLeanLine(
      "position",
      "position_label",
      [
        ["position_start", summary.byPosition?.start],
        ["position_end", summary.byPosition?.end],
      ],
    );
  }

  /**
   * The row of the note being heard. Marked without rebuilding the table (a
   * rebuild per frame would drop the selection and cost a hundred nodes a
   * frame), and the PAGE follows it only when the reader is already reading the
   * table — `playingRowScroll` answers the vertical gap, 0 included. The row is
   * marked without `scrollIntoView`, which scrolls the document whatever the
   * reader is watching and would also reset the table's own sideways scroll.
   */
  function setPlayingIndex(index) {
    if (index === take.playingIndex) return;
    take.setPlayingIndex(index);
    paintPlayingRow();
    if (index < 0) return;
    const row = $("rows").querySelector(`tr[data-index="${index}"]`);
    if (!row) return;
    const box = row.getBoundingClientRect();
    const table = $("notes-table").getBoundingClientRect();
    const gap = playingRowScroll({
      rowTop: box.top,
      rowBottom: box.bottom,
      tableTop: table.top,
      tableBottom: table.bottom,
      viewHeight: window.innerHeight,
    });
    if (gap === 0) return;
    window.scrollBy(0, gap);
  }

  function paintPlayingRow() {
    for (const row of $("rows").children) {
      row.classList.toggle("playing", Number(row.dataset.index) === take.playingIndex);
    }
  }

  /** Rebuild the table only when its signature changes; true when it did. */
  function draw() {
    const notes = take.notes;
    const lang = getLang();
    const signature = `${notes.length}:${
      notes.length ? notes[notes.length - 1].end.toFixed(3) : ""
    }:${lang}`;
    if (signature === rowsSignature) {
      syncControls();
      return false;
    }
    rowsSignature = signature;

    const body = $("rows");
    body.replaceChildren();
    // The roll's history is the take; a very long file would otherwise build
    // thousands of rows nobody reads.
    for (let i = Math.max(0, notes.length - 200); i < notes.length; i++) {
      const note = notes[i];
      const row = document.createElement("tr");
      row.dataset.index = String(i);
      const cells = [
        // A row number is still a number the page writes: through the ONE
        // formatter, so no cell can be the one that keeps a dot in French.
        formatNumber(i + 1, 0, lang),
        `${formatNumber(note.start, 2, lang)} s`,
        `${formatNumber(note.duration, 2, lang)} s`,
        midiToName(note.midi),
        // the note's own distance from the key it was rounded to, so the lit row
        // answers "just or off, and by how much" while it sounds
        formatCents(note.dev) ?? t("none"),
        note.voiceDoubt ? t("doubt") : t("none"),
      ];
      const verdict = centsVerdict(note.dev);
      cells.forEach((text, column) => {
        const cell = document.createElement("td");
        cell.textContent = text;
        if (column === 5 && note.voiceDoubt) cell.className = "doubt";
        if (column === 4 && verdict) {
          // The colour is the verdict; the word in the tooltip is the redundant
          // cue, so the scale is never carried by colour alone.
          cell.className = `cents-${verdict}`;
          cell.title = t(
            { ok: "verdict_ok", near: "verdict_near", off: "verdict_off" }[verdict],
          );
        }
        row.append(cell);
      });
      body.append(row);
    }
    // a rebuild drops the class, so the sounding row is repainted on top of
    // the new nodes instead of waiting for the next playhead tick
    paintPlayingRow();
    renderIntonation(notes);
    $("roll").classList.toggle("seekable", notes.length > 0);
    $("empty").hidden = notes.length > 0;
    // An empty table with its header row is a table OF nothing: no check can
    // pass it (`th-has-data-cells` only ever reports "incomplete"), and a
    // keyboard visitor lands in a scrollable region with nothing to scroll. The
    // empty sentence speaks for it until the first note.
    $("notes-table").hidden = notes.length === 0;
    syncControls();
    return true;
  }

  return { draw, reset, setPlayingIndex, setEmpty };
}

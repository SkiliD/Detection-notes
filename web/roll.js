// The roll: the take drawn as struck keys, with a playhead driven by the audio
// clock. It owns the canvas's palette cache and the one view range the click
// and the arrow keys also seek through.
//
// The controller supplies the take and the capture fact; this module touches
// only the roll canvas.

import { midiToName } from "./segmenter.js";
import { playheadX } from "./playhead.js";
import { formatNumber } from "./readout.js";

const VIEW_SECONDS = 10; // the live roll shows the last ten seconds
const $ = (id) => document.getElementById(id);

export function createRoll({ take, isCapturing, getLang }) {
  let palette = null; // the canvas colours, read from the sheet once per theme
  let ghost = null; // the prepared notes shown before a take, never part of it

  /**
   * The seconds the roll shows, from the take and whether it is still growing.
   *
   * A live capture follows the last ten seconds; a finished take shows all of
   * it plus half a second of tail, and the tail past the last note's end stays
   * visible while it sounds.
   */
  function range() {
    if (ghost !== null) {
      const end = ghost.length ? ghost[ghost.length - 1].end : 0;
      return [0, Math.max(4, end + 0.5)];
    }
    const notes = take.notes;
    if (isCapturing()) {
      const now = Math.max(VIEW_SECONDS, take.seconds);
      return [now - VIEW_SECONDS, now];
    }
    const end = notes.length ? notes[notes.length - 1].end : take.seconds;
    const reach = take.playhead !== null ? Math.max(end, take.playhead) : end;
    return [0, Math.max(4, reach + 0.5)];
  }

  /**
   * The roll's colours, read from the stylesheet.
   *
   * The canvas paints itself, so a dark page would otherwise keep a light roll:
   * reading the same tokens the page uses means the two palettes cannot drift
   * apart. Read ONCE per theme — a per-frame `getComputedStyle` would re-run
   * style resolution sixty times a second for a value that never changes.
   */
  function colors() {
    if (palette !== null) return palette;
    const style = getComputedStyle(document.documentElement);
    const read = (name) => style.getPropertyValue(name).trim();
    palette = {
      lane: read("--roll-lane"),
      grid: read("--roll-grid"),
      rule: read("--roll-rule"),
      label: read("--roll-label"),
      time: read("--roll-time"),
      // Painted words obey the page's four sizes: the labels take the caption
      // step, so the canvas cannot carry a fifth size of its own.
      caption: read("--type-caption"),
      bar: read("--roll-bar"),
      preview: read("--roll-bar-preview"),
      ghost: read("--roll-bar-ghost"),
      now: read("--roll-bar-now"),
      glint: read("--roll-glint"),
      outline: read("--roll-outline"),
      playhead: read("--roll-playhead"),
    };
    return palette;
  }

  /**
   * A bar with soft corners: the roll's notes are struck keys, not blocks of
   * paint, and a rounded end reads as one at 4 px tall.
   */
  function roundedBar(painter, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height / 2);
    painter.beginPath();
    painter.moveTo(x + r, y);
    painter.lineTo(x + width - r, y);
    painter.quadraticCurveTo(x + width, y, x + width, y + r);
    painter.lineTo(x + width, y + height - r);
    painter.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
    painter.lineTo(x + r, y + height);
    painter.quadraticCurveTo(x, y + height, x, y + height - r);
    painter.lineTo(x, y + r);
    painter.quadraticCurveTo(x, y, x + r, y);
    painter.closePath();
  }

  function draw() {
    const canvas = $("roll");
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = canvas.clientWidth || 800;
    const height = 220;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const painter = canvas.getContext("2d");
    painter.setTransform(dpr, 0, 0, dpr, 0, 0);
    painter.clearRect(0, 0, width, height);
    // The roll is an instrument, not a chart: black keys shade their lane the
    // way every piano roll does, octave rules are a quiet rule, bars are lit copper
    // with a glint, and the playhead is a needle with a head. Pitch and time
    // read before any number is counted.
    const colors_ = colors();
    painter.lineWidth = 1;

    const notes = ghost !== null ? ghost : take.notes;
    const active = ghost !== null ? null : take.activeNote(take.seconds);
    const [t0, t1] = range();
    const span = Math.max(0.5, t1 - t0);

    let low = 60;
    let high = 72;
    if (ghost !== null) {
      if (ghost.length) {
        low = Math.min(...ghost.map((n) => n.midi));
        high = Math.max(...ghost.map((n) => n.midi));
      }
    } else {
      for (const n of notes) {
        low = Math.min(low, n.midi);
        high = Math.max(high, n.midi);
      }
      if (active) {
        low = Math.min(low, active.midi);
        high = Math.max(high, active.midi);
      }
    }
    low = Math.max(21, low - 2);
    high = Math.min(108, high + 2);
    const lanes = high - low + 1;
    const lane = height / lanes;
    const x = (seconds) => ((seconds - t0) / span) * width;

    // Black keys first, under everything: a shaded lane is the cue that reads
    // contour at a glance instead of counting rows.
    const blackKey = (midi) => [1, 3, 6, 8, 10].includes(((midi % 12) + 12) % 12);
    for (let midi = low; midi <= high; midi++) {
      if (!blackKey(midi)) continue;
      const top = height - (midi - low + 1) * lane;
      painter.fillStyle = colors_.lane;
      painter.fillRect(0, top, width, lane);
    }
    painter.font = `${colors_.caption} 'Segoe UI', Arial, sans-serif`;
    painter.fillStyle = colors_.time;
    painter.strokeStyle = colors_.grid;
    for (let second = Math.ceil(t0); second <= t1; second++) {
      const secondX = Math.round(x(second)) + 0.5;
      painter.beginPath();
      painter.moveTo(secondX, 0);
      painter.lineTo(secondX, height - 14);
      painter.stroke();
      painter.fillText(
        `${formatNumber(second, 0, getLang())} s`,
        secondX + 4,
        height - 3,
      );
    }
    painter.strokeStyle = colors_.rule;
    painter.font = `${colors_.caption} Georgia, 'Times New Roman', serif`;
    painter.fillStyle = colors_.label;
    for (let midi = low; midi <= high; midi++) {
      if (midi % 12 !== 0) continue;
      const y = Math.round(height - (midi - low + 1) * lane) + 0.5;
      painter.beginPath();
      painter.moveTo(0, y);
      painter.lineTo(width, y);
      painter.stroke();
      painter.fillText(midiToName(midi), 5, y - 4);
    }

    if (ghost !== null) {
      for (const note of ghost) {
        if (note.end < t0 || note.start > t1) continue;
        const left = x(note.start);
        const right = x(note.end);
        const top = height - (note.midi - low + 1) * lane;
        const w = Math.max(2, right - left);
        const h = Math.max(3, lane - 3);
        painter.fillStyle = colors_.ghost;
        roundedBar(painter, left, top + 1.5, w, h, 3);
        painter.fill();
      }
      return;
    }

    const bar = (note, preview, now) => {
      const left = x(note.start);
      const right = x(note.end);
      const top = height - (note.midi - low + 1) * lane;
      const w = Math.max(2, right - left);
      const h = Math.max(3, lane - 3);
      painter.fillStyle = preview ? colors_.preview : now ? colors_.now : colors_.bar;
      roundedBar(painter, left, top + 1.5, w, h, 3);
      painter.fill();
      // A one-pixel glint along the top edge: the bar reads as a struck key
      // rather than a block of paint. The preview (still sounding) gets none,
      // so a sung note is never mistaken for a decided one.
      if (!preview) {
        painter.fillStyle = colors_.glint;
        painter.fillRect(left + 2, top + 2.5, Math.max(1, w - 4), 1);
      }
      if (now) {
        painter.strokeStyle = colors_.outline;
        painter.lineWidth = 1.5;
        roundedBar(painter, left + 0.75, top + 2.25, Math.max(1, w - 1.5), h - 1.5, 2.5);
        painter.stroke();
        painter.lineWidth = 1;
      }
      if (note.voiceDoubt) {
        // The published doubt is a SHAPE, so it survives a monochrome print
        // and a colour-blind reader: dashed, never a different hue alone.
        painter.setLineDash([4, 3]);
        // The same ink as every other outline: the DASH is the doubt, and the
        // live metal stays on the bars and the playhead.
        painter.strokeStyle = colors_.outline;
        painter.lineWidth = 1.2;
        roundedBar(painter, left + 0.75, top + 2.25, Math.max(1, w - 1.5), h - 1.5, 2.5);
        painter.stroke();
        painter.setLineDash([]);
        painter.lineWidth = 1;
      }
    };
    notes.forEach((n, index) => {
      if (n.end >= t0 && n.start <= t1) bar(n, false, index === take.playingIndex);
    });
    if (active) bar(active, true, false);
    if (take.playhead !== null && take.playhead >= t0 && take.playhead <= t1) {
      const px = playheadX(take.playhead, t0, t1, width);
      painter.strokeStyle = colors_.playhead;
      painter.lineWidth = 2;
      painter.beginPath();
      painter.moveTo(px, 0);
      painter.lineTo(px, height);
      painter.stroke();
      // The needle's head: where the eye lands when the take starts sounding.
      painter.fillStyle = colors_.playhead;
      painter.beginPath();
      painter.moveTo(px - 5, 0);
      painter.lineTo(px + 5, 0);
      painter.lineTo(px, 7);
      painter.closePath();
      painter.fill();
    }
  }

  function invalidate() {
    palette = null;
  }

  function copyNotes(notes) {
    return notes.map(({ start, end, midi }) => ({ start, end, midi }));
  }

  function setGhost(notes) {
    ghost = notes === null ? null : copyNotes(notes);
  }

  function readGhost() {
    return ghost === null ? null : copyNotes(ghost);
  }

  return { draw, invalidate, range, setGhost, ghost: readGhost };
}

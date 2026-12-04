// The take: the captured signal, the analysis it feeds, and the playback
// facts that describe it.
//
// This module is the ONE writer of those invariants:
//
// - the signal is the exact blocks the capture delivered, in order;
// - `samples()` builds the concatenation ONCE and caches it; a new block
//   invalidates the cache, and `releaseSamples()` drops it when its last
//   reader is done (an export, or a stopped mix listen);
// - a new take clears the signal, the analysis stream and the playhead in one
//   place, so no stale buffer can survive behind a forgotten reset;
// - the playhead is expressed against the take's own analysis stream, so the
//   index and the seconds cannot disagree.
//
// Nothing here touches the DOM, an AudioContext or storage: the page owns
// those, and this module stays testable under Node without a browser.

import { GATE_RMS } from "./constants.js";
import { noteIndexAt } from "./playhead.js";
import { LivePitchStream } from "./segmenter.js";

// The dropped-file path feeds the live chain in the same blocks the page uses
// for a capture. The size is the page's old FILE_BLOCK: 2048 samples.
const FILE_BLOCK = 2048;

export class WebTake {
  #stream = null;
  #chunks = [];
  #length = 0;
  #samples = null;
  #source = "microphone";
  #lastT = 0;
  #playhead = null;
  #startedAt = 0;
  #duration = 0;
  #playingIndex = -1;
  #mode = "piano";
  #looping = false;

  /**
   * A new take at `rate`: empty signal, fresh analysis stream, no playback.
   *
   * `source` is a fact of the take (`microphone`, `file`, `demo`) and travels
   * into the archive. The playback MODE is a user preference and survives a
   * new take; the demo loop does not.
   */
  start(rate, source = "microphone") {
    this.#stream = new LivePitchStream(rate, { gateRms: GATE_RMS });
    this.#chunks = [];
    this.#length = 0;
    this.#samples = null;
    this.#source = source;
    this.#lastT = 0;
    this.#looping = false;
    this.clearPlayback();
  }

  /**
   * One captured block: analyse it, keep it, invalidate the concatenation.
   *
   * The block is stored only after the analysis accepts it, exactly like the
   * page's old order; a refused block cannot become part of the take. The
   * returned level is the meter's fact, and `reading()` is the readout's.
   */
  capture(block) {
    if (this.#stream === null) return { level: 0 };
    const lastT = (this.#length + block.length) / this.#stream.sr;
    const { level } = this.#stream.feed(block, lastT);
    this.#chunks.push(block);
    this.#length += block.length;
    this.#samples = null;
    this.#lastT = lastT;
    return { level };
  }

  /**
   * A decoded file or the demo: keep a private copy, then read it through the
   * SAME live chain in file-sized blocks and close the segmenter.
   */
  load(samples, rate, source = "file") {
    this.start(rate, source);
    const copy = new Float32Array(samples);
    this.#chunks = [copy];
    this.#length = copy.length;
    for (let offset = 0; offset < copy.length; offset += FILE_BLOCK) {
      const block = copy.subarray(offset, Math.min(copy.length, offset + FILE_BLOCK));
      this.#lastT = (offset + block.length) / rate;
      this.#stream.feed(block, this.#lastT);
    }
    this.#stream.seg.flush(this.#lastT);
  }

  /** Close the segmenter's open note (a capture stop or a finished file). */
  flush() {
    if (this.#stream !== null) this.#stream.seg.flush(this.#lastT);
  }

  /** The take's exact signal as one buffer, built once until it is invalidated. */
  samples() {
    if (this.#chunks.length === 0) return null;
    if (this.#samples === null) {
      const joined = new Float32Array(this.#length);
      let offset = 0;
      for (const chunk of this.#chunks) {
        joined.set(chunk, offset);
        offset += chunk.length;
      }
      this.#samples = joined;
    }
    return this.#samples;
  }

  /**
   * Drop the concatenation once nothing reads it.
   *
   * The blocks stay the take; this view is rebuilt on demand by the next
   * listen or export. An export and a stopped mix listen both release it, so
   * the page never keeps a second copy of a long signal.
   *
   * The blocks ARE the take; the joined buffer is only a view built to pack
   * the archive. Keeping it would leave the page holding the take twice for
   * the rest of the session, which is what the long-take ceiling measures.
   */
  releaseSamples() {
    this.#samples = null;
  }

  get hasStream() {
    return this.#stream !== null;
  }

  get sr() {
    return this.#stream === null ? 0 : this.#stream.sr;
  }

  get notes() {
    return this.#stream === null ? [] : this.#stream.seg.notes;
  }

  /** The note being sung now, for the live roll's preview. */
  activeNote(at) {
    return this.#stream === null ? null : this.#stream.seg.activeNote(at);
  }

  /** The live readout: the confirmed note when one closed, the pending one else. */
  reading() {
    if (this.#stream === null) return null;
    return this.#stream.seg.confirmed() ?? this.#stream.seg.current();
  }

  get source() {
    return this.#source;
  }

  get length() {
    return this.#length;
  }

  get seconds() {
    return this.#lastT;
  }

  get hasSignal() {
    return this.#chunks.length > 0;
  }

  get playhead() {
    return this.#playhead;
  }

  get duration() {
    return this.#duration;
  }

  get playingIndex() {
    return this.#playingIndex;
  }

  get mode() {
    return this.#mode;
  }

  set mode(value) {
    this.#mode = value;
  }

  get looping() {
    return this.#looping;
  }

  set looping(value) {
    this.#looping = Boolean(value);
  }

  /** Arm a playback: its length, the offset it starts at, and the audio clock. */
  beginPlayback({ duration, startAt, startedAt }) {
    this.#duration = duration;
    this.#startedAt = startedAt;
    this.#playhead = startAt;
    this.#playingIndex = -1;
  }

  /**
   * Advance the playhead on the audio clock and return its second and note.
   *
   * The position is clamped to the take's duration, so a late frame cannot
   * read past the end; the index is the same half-open lookup the roll and the
   * notes table share.
   */
  advance(now) {
    if (this.#playhead === null) return { seconds: 0, index: -1 };
    const seconds = Math.min(this.#duration, now - this.#startedAt);
    this.#playhead = seconds;
    // The page's `setPlayingIndex` owns the repaint: reporting the index here
    // without storing it keeps one writer for the highlighted row.
    return { seconds, index: noteIndexAt(this.notes, seconds) };
  }

  /** A table rebuild keeps the sounding row: set it without advancing time. */
  setPlayingIndex(index) {
    this.#playingIndex = index;
  }

  /** No take is sounding: the clock and the playing row are gone. */
  clearPlayback() {
    this.#playhead = null;
    this.#startedAt = 0;
    this.#duration = 0;
    this.#playingIndex = -1;
  }
}

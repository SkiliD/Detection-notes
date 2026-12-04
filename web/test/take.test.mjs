import test from "node:test";
import assert from "node:assert/strict";

import { WebTake } from "../take.js";

/** A short, deterministic block: the analysis sees it, the test reads it back. */
function block(value, length = 8) {
  return new Float32Array(length).fill(value);
}

test("capture keeps every block in order and invalidates the concatenation", () => {
  const take = new WebTake();
  take.start(48000, "file");
  take.capture(block(0.25));
  const first = take.samples();
  assert.equal(first.length, 8);
  assert.equal(first[0], 0.25);
  assert.equal(take.samples(), first, "the concatenation is built once");

  take.capture(block(-0.5, 4));
  assert.equal(take.samples().length, 12);
  assert.equal(take.samples()[8], -0.5);
  assert.equal(take.source, "file");
  assert.equal(take.hasSignal, true);
  assert.equal(take.seconds, 12 / 48000);
});

test("releaseSamples drops the view without touching the take", () => {
  const take = new WebTake();
  take.start(48000);
  take.capture(block(0.1));
  const built = take.samples();
  take.releaseSamples();
  assert.notEqual(take.samples(), built, "a released view is rebuilt from the blocks");
  assert.equal(take.samples()[0], Math.fround(0.1));
  assert.equal(take.length, 8);
});

test("a new take clears the signal, source, playhead and loop, keeping the mode", () => {
  const take = new WebTake();
  take.start(48000, "file");
  take.capture(block(0.2));
  take.mode = "mix";
  take.looping = true;
  take.beginPlayback({ duration: 4, startAt: 1, startedAt: 10 });
  take.advance(11);

  take.start(44100, "demo");
  assert.equal(take.length, 0);
  assert.equal(take.hasSignal, false);
  assert.equal(take.samples(), null);
  assert.equal(take.source, "demo");
  assert.equal(take.sr, 44100);
  assert.equal(take.playhead, null);
  assert.equal(take.duration, 0);
  assert.equal(take.playingIndex, -1);
  assert.equal(take.looping, false, "a new take is never already looping");
  assert.equal(take.mode, "mix", "the playback mode is a user preference");
});

test("load copies the samples and reads them through the live chain", () => {
  const take = new WebTake();
  const source = new Float32Array(4096).fill(0.125);
  take.load(source, 48000, "file");
  source[0] = 0.9;
  assert.equal(take.source, "file");
  assert.equal(take.length, 4096);
  assert.equal(take.samples()[0], 0.125, "the take owns a private copy");
  assert.equal(take.seconds, 4096 / 48000);
  assert.equal(take.notes.length, 0, "silence is not a note");
});

test("the playhead advances on the audio clock and clamps at the duration", () => {
  const take = new WebTake();
  take.start(48000);
  take.beginPlayback({ duration: 10, startAt: 2, startedAt: 100 });
  assert.equal(take.playhead, 2);
  const middle = take.advance(103);
  assert.equal(middle.seconds, 3);
  assert.equal(middle.index, -1, "no notes in this take");
  assert.equal(take.playhead, 3);
  assert.equal(take.advance(200).seconds, 10, "a late frame never reads past the end");
  take.clearPlayback();
  assert.equal(take.playhead, null);
  assert.equal(take.playingIndex, -1);
});

test("the module imports without DOM, window or AudioContext", () => {
  assert.equal(typeof window, "undefined");
  assert.equal(typeof document, "undefined");
  assert.equal(typeof AudioContext, "undefined");
});

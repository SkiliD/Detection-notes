import test from "node:test";
import assert from "node:assert/strict";

import { WebTake } from "../take.js";

// The long-take memory invariant is a property of the take module, not of the
// page: a three-minute signal stays one block list plus one rebuilt view, and
// a new take drops both without touching a browser.
test("a three-minute take keeps one signal and one rebuildable view", () => {
  const rate = 48000;
  const seconds = 180;
  const length = rate * seconds;
  const take = new WebTake();

  take.load(new Float32Array(length), rate, "demo");
  assert.equal(take.length, length);
  const view = take.samples();
  assert.equal(view.length, length);
  assert.equal(take.samples(), view, "the concatenation is built once");

  take.releaseSamples();
  assert.notEqual(take.samples(), view, "the view is rebuilt from the blocks");
  assert.equal(take.samples().length, length);

  take.start(rate, "microphone");
  assert.equal(take.length, 0);
  assert.equal(take.samples(), null);
});

import test from "node:test";
import assert from "node:assert/strict";

import { DEMO_NOTES, GAP_S, demoGhostNotes } from "../demo.js";
import { ghostVisible } from "../ghost.js";

const EPS = 1e-12;

test("test_demo_ghost_notes_follow_the_prepared_score", () => {
  assert.equal(GAP_S, 0.07);
  const notes = demoGhostNotes();
  assert.equal(notes.length, 6);
  assert.equal(notes[0].start, 0);
  assert.equal(notes[1].start, notes[0].end + GAP_S);
  assert.deepEqual(
    notes.map((note) => note.midi),
    [60, 62, 64, 62, 60, 67],
  );

  let cursor = 0;
  notes.forEach((note, index) => {
    const source = DEMO_NOTES[index];
    assert.deepEqual(Object.keys(note).sort(), ["end", "midi", "start"]);
    assert.equal("cents" in note, false);
    assert.equal(note.midi, source.midi);
    assert.ok(Math.abs(note.start - cursor) <= EPS);
    assert.ok(Math.abs(note.end - note.start - source.seconds) <= EPS);
    if (index > 0) {
      assert.ok(Math.abs(note.start - (notes[index - 1].end + GAP_S)) <= EPS);
    }
    cursor = note.end + GAP_S;
  });

  const again = demoGhostNotes();
  assert.deepEqual(again, notes);
  assert.notEqual(again, notes);
  again.forEach((note, index) => {
    assert.notEqual(note, notes[index]);
  });

  notes[0].start = 99;
  notes[0].midi = 12;
  notes.pop();
  assert.deepEqual(demoGhostNotes(), again);
  assert.deepEqual(
    DEMO_NOTES.map(({ midi, seconds }) => ({ midi, seconds })),
    [
      { midi: 60, seconds: 0.55 },
      { midi: 62, seconds: 0.55 },
      { midi: 64, seconds: 0.7 },
      { midi: 62, seconds: 0.55 },
      { midi: 60, seconds: 0.55 },
      { midi: 67, seconds: 0.6 },
    ],
  );
});

test("test_ghost_visible_covers_the_four_states", () => {
  const cases = [
    [{ hasSignal: false, busy: false, analyzing: false }, true],
    [{ hasSignal: false, busy: true, analyzing: false }, false],
    [{ hasSignal: false, busy: false, analyzing: true }, false],
    [{ hasSignal: true, busy: false, analyzing: false, notes: [] }, false],
  ];
  for (const [state, expected] of cases) {
    const visible = ghostVisible(state);
    assert.equal(visible, expected);
    assert.equal(typeof visible, "boolean");
  }
});

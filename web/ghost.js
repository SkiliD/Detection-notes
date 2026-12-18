// Whether the roll shows the pale demo example instead of a take.
//
// The example is the before-first-take state: it leaves as soon as a signal
// exists, capture is busy, or an analysis is running. Keeping the rule pure
// lets the page and the Node tests agree without touching the DOM.

export function ghostVisible({ hasSignal, busy, analyzing }) {
  return !hasSignal && !busy && !analyzing;
}

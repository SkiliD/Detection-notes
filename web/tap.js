// The capture tap: the AudioWorkletProcessor that turns the graph's samples
// into fixed blocks.
//
// It runs in an AudioWorklet, not a ScriptProcessor: a deprecated node on the
// main thread would glitch under the roll's repaints and rewrite the timing the
// segmenter reads. On the audio thread the page's DOM and `take` do not exist,
// so the only thing it shares with the page is a small message protocol. The
// source lives here because a Node test cannot instantiate an AudioWorkletProcessor:
// the page builds this string in memory, and the test evaluates the SAME string
// against a stub base class — so the class under test is the one the page runs.
//
// A stop asks for a flush. The processor hands over the partial block it was
// still filling, then a sentinel on the same port: MessagePort order means the
// sentinel can only arrive after every block posted before it, which is what
// lets the page detach `onmessage` without dropping queued audio.
export const TAP_FLUSH = "tap-flush";
export const TAP_DRAINED = "tap-drained";

/** The processor's source, for blocks of `block` samples. */
export function tapSource(block) {
  return `
class BlockTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(${block});
    this.filled = 0;
    this.port.onmessage = (event) => {
      if (event.data !== ${JSON.stringify(TAP_FLUSH)}) return;
      if (this.filled > 0) {
        this.port.postMessage(this.buffer.slice(0, this.filled));
        this.filled = 0;
      }
      this.port.postMessage(${JSON.stringify(TAP_DRAINED)});
    };
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      this.buffer[this.filled++] = channel[i];
      if (this.filled === this.buffer.length) {
        this.port.postMessage(this.buffer.slice(0));
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor("block-tap", BlockTap);
`;
}

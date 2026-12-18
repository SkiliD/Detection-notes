// A capture stop must not cut the worklet's message queue.
//
// The tap posts one block per 1024 samples. Those posts are message EVENTS on
// the main thread: a click that stops a capture while the page is repainting
// leaves some of them waiting, and detaching `onmessage` on the click drops
// them — the take ends at the last block the page read, not the last block the
// graph produced. The page asks the processor to flush instead: it hands over
// its partial block, then a sentinel, and MessagePort order makes the sentinel
// the proof that every earlier block has been dispatched.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { TAP_DRAINED, TAP_FLUSH, tapSource } from "../tap.js";
import { readArchive } from "./archive.mjs";
import { exportedBytes, sleep, startBrowser } from "./browser.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const STRINGS = JSON.parse(await readFile(join(WEB, "strings.json"), "utf8"));
const BLOCK = 1024;
const SR = 44100;
const TONE_BLOCKS = 38; // 0.88 s of A4: one whole note for the segmenter

let driver = null;
async function page() {
  driver ??= await startBrowser({ root: WEB, width: 1000, height: 800 });
  return driver;
}

test.after(async () => {
  if (driver) await driver.close();
});

/** The processor's own source, loaded against a stub audio thread. */
function loadTap(size = BLOCK) {
  const posted = [];
  class StubProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage: (data) => posted.push(data),
      };
    }
  }
  let Tap = null;
  new Function(
    "AudioWorkletProcessor",
    "registerProcessor",
    tapSource(size),
  )(StubProcessor, (name, processor) => {
    assert.equal(name, "block-tap", "the page's processor name moved");
    Tap = processor;
  });
  assert.ok(Tap, "the tap never registered a processor");
  return { tap: new Tap(), posted };
}

test("the tap hands over its partial block and then a drain sentinel", () => {
  const { tap, posted } = loadTap(8);
  tap.process([[[0.5, 0.25, 0.75]]]);
  assert.equal(posted.length, 0, "a partial block was posted before the stop");
  tap.port.onmessage({ data: TAP_FLUSH });
  assert.equal(
    posted.length,
    2,
    "the flush did not answer with exactly the partial block and the sentinel",
  );
  assert.ok(posted[0] instanceof Float32Array, "the partial block is not a block");
  assert.deepEqual([...posted[0]], [0.5, 0.25, 0.75]);
  assert.equal(posted[1], TAP_DRAINED);

  // An empty buffer must not post a zero-length block before the sentinel.
  tap.port.onmessage({ data: TAP_FLUSH });
  assert.deepEqual(posted.slice(2), [TAP_DRAINED]);

  // A full buffer is posted at once; the next flush only closes the drain.
  tap.process([[[1, 2, 3, 4, 5, 6, 7, 8]]]);
  assert.equal(posted.length, 4, "a full block was not posted");
  assert.deepEqual([...posted[3]], [1, 2, 3, 4, 5, 6, 7, 8]);
  tap.port.onmessage({ data: TAP_FLUSH });
  assert.equal(posted[4], TAP_DRAINED);
  assert.equal(posted.length, 5);

  // A stopped stream delivers no channel, which is not an empty block.
  tap.process([]);
  tap.process([[]]);
  assert.equal(posted.length, 5, "a missing channel was posted as a block");
});

/**
 * A page whose graph runs, whose microphone answers, and whose worklet queues
 * blocks like a MessagePort: the timers model the events a busy main thread has
 * not dispatched yet. `drain: false` models a graph that never answers a flush.
 */
function rig({
  drain = true,
  sentinelMs = 30,
  deferMic = false,
  deferClose = false,
  failWorklet = false,
} = {}) {
  const microphone = deferMic
    ? `window.__micAsked = true;
       return new Promise((resolve) => {
         window.__releaseMic = () => resolve({ getTracks: () => [{ stop() {} }] });
       });`
    : "return { getTracks: () => [{ stop() {} }] };";
  const closing = deferClose
    ? `window.__closeAsked = true;
       return new Promise((resolve) => {
         window.__releaseClose = resolve;
       });`
    : "return Promise.resolve();";
  const sentinel = drain
    ? `setTimeout(() => {
         if (this.port.onmessage) this.port.onmessage({ data: ${JSON.stringify(TAP_DRAINED)} });
       }, ${sentinelMs});`
    : "";
  const worklet = failWorklet
    ? `async () => {
         window.__workletAsked = true;
         throw new Error("no worklet");
       }`
    : "async () => {}";
  return `
  (() => {
    const revoke = URL.revokeObjectURL.bind(URL);
    window.__revoked = 0;
    URL.revokeObjectURL = (url) => {
      window.__revoked += 1;
      revoke(url);
    };
    window.AudioContext = class {
      constructor() {
        this.state = "running";
        this.sampleRate = ${SR};
        this.destination = {};
        this.audioWorklet = { addModule: ${worklet} };
      }
      createMediaStreamSource() { return { connect() {} }; }
      decodeAudioData() {
        window.__decodeAsked = true;
        return new Promise((resolve) => {
          window.__releaseDecode = () => resolve({
            getChannelData: () => new Float32Array(${SR}),
            sampleRate: ${SR},
          });
        });
      }
      close() {
        ${closing}
      }
    };
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
      configurable: true,
      value: () => {
        ${microphone}
      },
    });
    window.AudioWorkletNode = class {
      constructor() {
        this.port = {
          onmessage: null,
          postMessage: (data) => {
            if (data !== ${JSON.stringify(TAP_FLUSH)}) return;
            ${sentinel}
          },
        };
        window.__tapNode = this;
      }
      connect() {}
      disconnect() {}
    };
  })();
  `;
}

async function live(driver) {
  // The module binds its handlers after the markup is parsed, and a click on a
  // button nobody has wired yet is a no-op: retry the press, as `pressDemo`
  // does, instead of assuming the page was ready when it looked ready.
  for (let waited = 0; waited < 15000; waited += 100) {
    if (await driver.evaluate("!document.querySelector('#stop').disabled")) return;
    await driver.evaluate("document.querySelector('#record').click()");
    await sleep(100);
  }
  const status = await driver.evaluate("document.querySelector('#status').textContent.trim()");
  throw new Error(`the capture never started (status: "${status}")`);
}

async function started(driver, timeoutMs = 5000) {
  for (let waited = 0; waited < timeoutMs; waited += 50) {
    if (await driver.evaluate("!document.querySelector('#stop').disabled")) return;
    await sleep(50);
  }
  const status = await driver.evaluate("document.querySelector('#status').textContent.trim()");
  throw new Error(`the capture never opened (status: "${status}")`);
}

async function statusOf(driver) {
  return driver.evaluate(`({
    text: document.querySelector("#status").textContent.trim(),
    lang: document.documentElement.lang,
  })`);
}

async function stopped(driver, timeoutMs = 5000) {
  for (let waited = 0; waited < timeoutMs; waited += 100) {
    const status = await driver.evaluate("document.querySelector('#status').textContent.trim()");
    if ([STRINGS.fr.stopped, STRINGS.en.stopped].includes(status)) return;
    await sleep(100);
  }
  const status = await driver.evaluate("document.querySelector('#status').textContent.trim()");
  throw new Error(`the take never closed (status: "${status}")`);
}

test("a stop keeps the blocks the worklet already posted", async () => {
  const driver = await page();
  await driver.evaluate(rig());
  await live(driver);

  // Queue a whole note and stop in the SAME task: every timer is a block the
  // worklet has posted but the main thread has not read. A stop that detaches
  // its handler here drops all of them.
  await driver.evaluate(`(() => {
    for (let n = 0; n < ${TONE_BLOCKS}; n += 1) {
      const copy = new Float32Array(${BLOCK});
      for (let i = 0; i < copy.length; i += 1) {
        copy[i] = 0.35 * Math.sin((2 * Math.PI * 440 * (n * ${BLOCK} + i)) / ${SR});
      }
      setTimeout(() => {
        const port = window.__tapNode.port;
        if (port.onmessage) port.onmessage({ data: copy });
      }, 10);
    }
    document.querySelector("#stop").click();
  })()`);
  await stopped(driver);

  const rows = await driver.evaluate("document.querySelectorAll('#rows tr').length");
  assert.ok(rows >= 1, `the stop kept ${rows} note rows: the queued blocks were dropped`);
  const { bytes } = await exportedBytes(driver, "bundle", { timeoutMs: 10000 });
  const notes = readArchive(bytes).find((entry) => entry.name === "notes.json");
  assert.ok(notes, "the archive has no notes.json");
  const document = JSON.parse(Buffer.from(notes.data).toString("utf8"));
  const seconds = (TONE_BLOCKS * BLOCK) / SR;
  assert.ok(
    Math.abs(document.duration_s - seconds) < 0.002,
    `the archive holds ${document.duration_s} s instead of ${seconds.toFixed(3)}: a queued block was lost`,
  );
  assert.ok(document.notes.length >= 1, "the drained tone produced no note");
});

test("a capture prepares the microphone before it claims one", async () => {
  const driver = await page();
  await driver.evaluate(rig({ deferMic: true }));
  await driver.evaluate("document.querySelector('#record').click()");
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("window.__micAsked === true")) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("window.__micAsked === true"),
    true,
    "the page never asked for the microphone",
  );
  const waiting = await statusOf(driver);
  assert.equal(
    waiting.text,
    STRINGS[waiting.lang].preparing_mic,
    "the page claimed the microphone before it opened",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    true,
    "Demo stayed enabled during the permission prompt",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#guide-demo').disabled"),
    true,
    "the guide's Demo stayed enabled during the permission prompt",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#file').disabled"),
    true,
    "the file picker stayed live during the permission prompt",
  );

  // A language switch must translate the waiting sentence, not reset it to
  // "microphone off" while the prompt is still open.
  await driver.evaluate("document.querySelector('#lang').click()");
  const switched = await statusOf(driver);
  assert.equal(
    switched.text,
    STRINGS[switched.lang].preparing_mic,
    "a language switch replaced the waiting status",
  );

  await driver.evaluate("window.__releaseMic()");
  await started(driver);
  const open = await statusOf(driver);
  assert.equal(
    open.text,
    STRINGS[open.lang].listening,
    "the open microphone did not replace the waiting sentence",
  );
  await driver.evaluate("document.querySelector('#stop').click()");
  await stopped(driver);
});

test("the capture's controls stay closed until the drain has sealed the take", async () => {
  const driver = await page();
  await driver.evaluate(rig({ sentinelMs: 600 }));
  await live(driver);
  // The controls close when the tap is wired, before any block or note exists.
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    true,
    "Demo stayed enabled when the capture opened",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#guide-demo').disabled"),
    true,
    "the guide's Demo stayed enabled when the capture opened",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#file').disabled"),
    true,
    "the file picker stayed live when the capture opened",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('.file').classList.contains('is-disabled')"),
    true,
    "the file label still looked pressable during the capture",
  );
  await driver.evaluate(`(() => {
    // One block lands during the drain, so a repaint runs while the stop is
    // still waiting; the theme switch forces that repaint synchronously.
    const block = new Float32Array(${BLOCK}).fill(0.25);
    setTimeout(() => {
      const port = window.__tapNode.port;
      if (port.onmessage) port.onmessage({ data: block });
    }, 20);
    document.querySelector("#stop").click();
    setTimeout(() => {
      document.querySelector("#theme").click();
      document.querySelector("#lang").click();
      window.__duringDrain = {
        demo: document.querySelector("#demo").disabled,
        guide: document.querySelector("#guide-demo").disabled,
        status: document.querySelector("#status").textContent.trim(),
        lang: document.documentElement.lang,
      };
    }, 150);
  })()`);
  await stopped(driver, 7000);
  const during = await driver.evaluate("window.__duringDrain");
  assert.ok(during, "the page never reached the drain window");
  assert.equal(during.demo, true, "Demo was enabled before the drain sealed the take");
  assert.equal(during.guide, true, "the guide's Demo was enabled before the take was sealed");
  assert.equal(
    during.status,
    STRINGS[during.lang].stopping,
    "a language switch replaced the stopping sentence during the drain",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    false,
    "Demo stayed disabled after the take was sealed",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#file').disabled"),
    false,
    "the file picker stayed disabled after the take was sealed",
  );
});

test("a file analysis closes every control that can replace the take", async () => {
  const driver = await page();
  await driver.evaluate(rig());
  // The file handler is wired by init(), after strings.json arrives. Wait for
  // the theme label (written by the same init) instead of assuming a change
  // event dispatched at t=0 was heard.
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("document.querySelector('#theme').textContent.trim()")) break;
    await sleep(50);
  }
  await driver.evaluate(`(() => {
    const input = document.querySelector("#file");
    const file = new File([new Uint8Array(8)], "slow.wav", { type: "audio/wav" });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  })()`);
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("window.__decodeAsked === true")) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("window.__decodeAsked === true"),
    true,
    "the file analysis never started decoding",
  );
  const during = await driver.evaluate(`({
    demo: document.querySelector("#demo").disabled,
    guide: document.querySelector("#guide-demo").disabled,
    file: document.querySelector("#file").disabled,
    record: document.querySelector("#record").disabled,
    status: document.querySelector("#status").textContent.trim(),
    lang: document.documentElement.lang,
  })`);
  try {
    assert.equal(during.demo, true, "Demo stayed live during a file analysis");
    assert.equal(during.guide, true, "the guide's Demo stayed live during a file analysis");
    assert.equal(during.file, true, "a second file could replace the one being analysed");
    assert.equal(during.record, true, "Record stayed live during a file analysis");
    assert.equal(
      during.status,
      STRINGS[during.lang].analyzing,
      "the page did not say it was reading the file",
    );
  } finally {
    // Release the held decode even when an assertion above fails: a gated page
    // left behind would time out every later test in this shared driver.
    await driver.evaluate("window.__releaseDecode?.()");
  }
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("!document.querySelector('#file').disabled")) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("document.querySelector('#file').disabled"),
    false,
    "the file picker stayed closed after the analysis finished",
  );
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    false,
    "Demo stayed closed after the analysis finished",
  );
});

test("a repaint during the graph's close keeps Demo closed", async () => {
  const driver = await page();
  await driver.evaluate(rig({ deferClose: true }));
  await live(driver);
  await driver.evaluate("document.querySelector('#stop').click()");
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("window.__closeAsked === true")) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("window.__closeAsked === true"),
    true,
    "the teardown never reached the graph close",
  );
  // Force the repaint that used to re-enable Demo while close() was pending.
  await driver.evaluate("document.querySelector('#theme').click()");
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    true,
    "Demo reopened while the audio graph was still closing",
  );
  await driver.evaluate("window.__releaseClose()");
  await stopped(driver);
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    false,
    "Demo stayed disabled after the teardown finished",
  );
});

test("a graph that never answers the flush still stops", async () => {
  const driver = await page();
  await driver.evaluate(rig({ drain: false }));
  await live(driver);
  const started = Date.now();
  await driver.evaluate("document.querySelector('#stop').click()");
  await stopped(driver, 7000);
  assert.ok(Date.now() - started < 6000, "a dead graph held the stop");
});

test("a second Stop during the drain does not wedge the teardown", async () => {
  const driver = await page();
  await driver.evaluate(rig({ sentinelMs: 600 }));
  await live(driver);
  await driver.evaluate(`(() => {
    const stop = document.querySelector("#stop");
    stop.click();
    stop.click();
  })()`);
  await stopped(driver, 7000);
  assert.equal(
    await driver.evaluate("document.querySelector('#demo').disabled"),
    false,
    "the take stayed gated after a second Stop",
  );
});

test("a rejected worklet load revokes its blob URL and reopens the controls", async () => {
  const driver = await page();
  await driver.evaluate(rig({ failWorklet: true }));
  await driver.evaluate("document.querySelector('#record').click()");
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("window.__workletAsked === true")) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("window.__workletAsked === true"),
    true,
    "the page never tried to load its worklet",
  );
  for (let waited = 0; waited < 5000; waited += 50) {
    if (await driver.evaluate("window.__revoked >= 1")) break;
    await sleep(50);
  }
  assert.ok(
    await driver.evaluate("window.__revoked >= 1"),
    "the rejected worklet kept its blob URL",
  );
  for (let waited = 0; waited < 5000; waited += 50) {
    if (!(await driver.evaluate("document.querySelector('#file').disabled"))) break;
    await sleep(50);
  }
  assert.equal(
    await driver.evaluate("document.querySelector('#file').disabled"),
    false,
    "the file picker stayed closed after a failed start",
  );
});

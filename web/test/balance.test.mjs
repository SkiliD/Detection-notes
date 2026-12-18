// The balance is a preference, not a view: it survives the visit, and the
// reset writes the SAME reference a fresh page would open with.
//
// The unit test in `segmenter.test.mjs` proves the crossfade; this one proves
// the page actually stores and reloads it, which a source guard cannot see.
// The slider is driven through its real `input` event, then the page is
// reloaded in the SAME profile — the only way a remembered value can be
// distinguished from a value that merely stayed in memory.
import test from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";

import { pressDemo, sleep, startBrowser } from "./browser.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const KEY = "v2m-web-balance";

let page = null;

test.after(async () => {
  if (page) await page.close();
});

/** Wait for a page expression that can briefly throw while a reload commits. */
async function until(page_, expression, timeoutMs = 10000) {
  let last;
  for (let waited = 0; waited < timeoutMs; waited += 100) {
    try {
      last = await page_.evaluate(expression);
      if (last) return last;
    } catch {
      // the old execution context is gone: the new document is still loading
    }
    await sleep(100);
  }
  throw new Error(`the page never answered: ${expression} (last: ${last})`);
}

async function reload(page_) {
  await page_.send("Page.reload");
  await until(page_, "Boolean(document.querySelector('#demo'))");
  await sleep(150); // the module's init has read the stored choices
}

async function balance(page_) {
  return page_.evaluate(
    "({ value: document.querySelector('#balance').value, " +
      `stored: localStorage.getItem(${JSON.stringify(KEY)}) })`,
  );
}

test("the balance is remembered, and a reset is remembered too", async () => {
  page = await startBrowser({ root: WEB, width: 1000, height: 800 });
  await pressDemo(page);
  // The demo plays a recording: the played note stays readable, while the
  // microphone's level meter — which has nothing to measure — is hidden.
  let note = "";
  for (let waited = 0; waited < 2000 && !note; waited += 100) {
    note = await page.evaluate("document.querySelector('#note').textContent.trim()");
    if (!note) await sleep(100);
  }
  assert.ok(note, "the demo plays no note into the readout");
  assert.deepEqual(
    await page.evaluate(
      "({ readout: document.querySelector('#readout').hidden, " +
        "meter: document.querySelector('.meter').hidden, " +
        "label: document.querySelector('.meter-label').hidden })",
    ),
    { readout: false, meter: true, label: true },
    "a demo take hides the microphone's gauge under the note it plays",
  );

  await page.evaluate(`(() => {
    const slider = document.querySelector("#balance");
    slider.value = "80";
    slider.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  assert.deepEqual(await balance(page), { value: "80", stored: "0.8" });

  await reload(page);
  assert.deepEqual(await balance(page), { value: "80", stored: "0.8" });

  // The reset is enabled only once a take exists; the demo is the no-device
  // path, so this check needs no microphone.
  await pressDemo(page);
  await page.evaluate("document.querySelector('#balance-reset').click()");
  await sleep(100);
  assert.deepEqual(await balance(page), { value: "50", stored: "0.5" });

  await reload(page);
  assert.deepEqual(await balance(page), { value: "50", stored: "0.5" });
});

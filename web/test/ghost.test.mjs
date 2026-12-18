// The example before the first take: a pale demo score on the roll, its
// caption and the first-view empty sentence, then the real take's return to
// the seek slider. The state has one writer, and these checks drive the page
// through language, theme, demo, silent file, failed capture and an empty
// capture to pin every transition.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { demoGhostNotes } from "../demo.js";
import { TAP_DRAINED, TAP_FLUSH } from "../tap.js";
import { chooseFile, pressDemo, sleep, startBrowser, workDir } from "./browser.mjs";
import { tonesWav } from "./tone.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const STRINGS = JSON.parse(await readFile(join(WEB, "strings.json"), "utf8"));
const FR = STRINGS.fr;
const EN = STRINGS.en;

const WORK = await workDir("v2m-ghost-");
const SILENT = join(WORK, "silence.wav");
await writeFile(SILENT, tonesWav({ parts: [{ hz: 0, seconds: 0.4 }] }));

async function until(driver, expression, timeoutMs = 10000) {
  let last;
  for (let waited = 0; waited < timeoutMs; waited += 100) {
    try {
      last = await driver.evaluate(expression);
      if (last) return last;
    } catch {
      // The navigation replaced the execution context; look again.
    }
    await sleep(100);
  }
  throw new Error(`the page never answered: ${expression} (last: ${last})`);
}

async function openExample(driver) {
  await until(
    driver,
    `Boolean(document.querySelector("#example") && !document.querySelector("#example").hidden && document.querySelector("#roll")?.dataset.ghost === "true")`,
  );
}

async function newDriver() {
  const driver = await startBrowser({ root: WEB, width: 900, height: 700 });
  await openExample(driver);
  return driver;
}

async function reload(driver) {
  await driver.send("Page.reload");
  await until(driver, "Boolean(document.querySelector('#demo'))");
  await openExample(driver);
}

async function state(driver) {
  return JSON.parse(
    await driver.evaluate(`JSON.stringify((() => {
      const attrs = (element) => Object.fromEntries(
        [...element.attributes].map((attr) => [attr.name, attr.value]),
      );
      const el = (id) => document.getElementById(id);
      const example = el("example");
      const style = getComputedStyle(example);
      let storage = null;
      try { storage = Object.keys(localStorage); } catch { storage = null; }
      return {
        lang: document.documentElement.lang,
        theme: document.documentElement.dataset.theme ?? "",
        status: el("status").textContent.trim(),
        example: {
          hidden: example.hidden,
          text: example.textContent,
          animation: style.animationName,
          transition: style.transitionDuration,
        },
        empty: { hidden: el("empty").hidden, text: el("empty").textContent },
        tableHidden: el("notes-table").hidden,
        rows: document.querySelectorAll("#rows tr").length,
        readoutHidden: el("readout").hidden,
        clockHidden: el("clock").hidden,
        meterHidden: document.querySelector(".meter").hidden,
        meterLabelHidden: document.querySelector(".meter-label").hidden,
        disabled: {
          listen: el("listen").disabled,
          voice: el("voice").disabled,
          export: el("export").disabled,
          bundle: el("bundle").disabled,
        },
        roll: attrs(el("roll")),
        storage,
      };
    })())`),
  );
}

async function rollGhost(driver) {
  return driver.evaluate(`import("./app.js").then((module) => module.roll.ghost())`);
}

function pageErrors(driver) {
  return driver.notes().filter((note) => /^(thrown|error):?/.test(note));
}

const ARIA_VALUES = [
  "aria-valuemin",
  "aria-valuemax",
  "aria-valuenow",
  "aria-valuetext",
];

function assertExampleCanvas(snap, strings) {
  assert.equal(snap.roll["data-ghost"], "true");
  assert.equal(snap.roll.role, "img");
  assert.equal(snap.roll["aria-label"], strings.example_aria);
  assert.equal(snap.roll.tabindex, undefined, "the example canvas is a Tab stop");
  for (const name of ARIA_VALUES) {
    assert.equal(snap.roll[name], undefined, `the example canvas kept ${name}`);
  }
}

function noBlockRig() {
  return `(() => {
    window.__micAsked = false;
    window.AudioContext = class {
      constructor() {
        this.state = "running";
        this.sampleRate = 44100;
        this.destination = {};
        this.audioWorklet = { addModule: async () => {} };
      }
      createMediaStreamSource() { return { connect() {} }; }
      close() { return Promise.resolve(); }
    };
    window.AudioWorkletNode = class {
      constructor() {
        this.port = {
          onmessage: null,
          postMessage: (data) => {
            if (data !== ${JSON.stringify(TAP_FLUSH)}) return;
            setTimeout(() => {
              if (this.port.onmessage) {
                this.port.onmessage({ data: ${JSON.stringify(TAP_DRAINED)} });
              }
            }, 20);
          },
        };
        window.__tapNode = this;
      }
      connect() {}
      disconnect() {}
    };
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
      configurable: true,
      value: () => {
        window.__micAsked = true;
        return Promise.resolve({ getTracks: () => [{ stop() {} }] });
      },
    });
  })();`;
}

function pendingMicRig() {
  return `(() => {
    window.AudioContext = class {
      constructor() {
        this.state = "running";
        this.sampleRate = 44100;
        this.destination = {};
        this.audioWorklet = { addModule: async () => {} };
      }
      createMediaStreamSource() { return { connect() {} }; }
      close() { return Promise.resolve(); }
    };
    window.AudioWorkletNode = class {
      constructor() { this.port = { onmessage: null }; }
      connect() {}
      disconnect() {}
    };
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
      configurable: true,
      value: () => {
        window.__micPrompted = true;
        return new Promise((_, reject) => {
          window.__denyMic = () =>
            reject(new DOMException("injected refusal", "NotAllowedError"));
        });
      },
    });
  })();`;
}

function pendingDecodeRig() {
  return `(() => {
    window.AudioContext = class {
      decodeAudioData() {
        window.__decodePending = true;
        return new Promise((_, reject) => {
          window.__rejectDecode = () =>
            reject(new DOMException("injected decode failure", "EncodingError"));
        });
      }
      close() { return Promise.resolve(); }
    };
  })();`;
}

function refusedMicRig() {
  return `(() => {
    window.AudioContext = class {
      constructor() {
        this.state = "running";
        this.sampleRate = 44100;
        this.destination = {};
        this.audioWorklet = { addModule: async () => {} };
      }
      createMediaStreamSource() { return { connect() {} }; }
      close() { return Promise.resolve(); }
    };
    window.AudioWorkletNode = class {
      constructor() { this.port = { onmessage: null }; }
      connect() {}
      disconnect() {}
    };
    Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
      configurable: true,
      value: () =>
        Promise.reject(new DOMException("injected refusal", "NotAllowedError")),
    });
  })();`;
}

test("test_initial_example_state", async () => {
  const driver = await newDriver();
  try {
    const snap = await state(driver);
    assert.equal(snap.lang, "fr");
    assert.equal(snap.status, FR.idle);
    assert.equal(snap.example.hidden, false);
    assert.equal(snap.example.text, FR.example);
    assert.equal(snap.example.animation, "none", "the example caption animates");
    assert.ok(
      snap.example.transition.split(",").every((part) => part.trim() === "0s"),
      `the example caption carries a transition: ${snap.example.transition}`,
    );
    assertExampleCanvas(snap, FR);
    assert.equal(snap.empty.hidden, false);
    assert.equal(snap.empty.text, FR.empty_first);
    assert.equal(snap.tableHidden, true);
    assert.equal(snap.rows, 0);
    assert.equal(snap.readoutHidden, true);
    assert.equal(snap.clockHidden, true);
    assert.equal(snap.meterHidden, true);
    assert.equal(snap.meterLabelHidden, true);
    assert.deepEqual(snap.disabled, {
      listen: true,
      voice: true,
      export: true,
      bundle: true,
    });
    assert.deepEqual(snap.storage, [], "opening the example wrote to storage");
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());

    // The prepared score spans MIDI 60..67, so its lanes cover 58..69: twelve
    // lanes, each two semitones past the phrase. The black-key lanes are the
    // only full-height rects the ghost paint issues; their height names the
    // lane count without exposing a second geometry API.
    const lanes = await driver.evaluate(`import("./app.js").then(({ roll }) => {
      const proto = CanvasRenderingContext2D.prototype;
      const original = proto.fillRect;
      const heights = [];
      proto.fillRect = function (x, y, width, height) {
        if (x === 0 && width > 0 && height > 0 && height < 220) heights.push(height);
        return original.call(this, x, y, width, height);
      };
      try {
        roll.draw();
      } finally {
        proto.fillRect = original;
      }
      return heights.map((height) => Math.round(220 / height));
    })`);
    assert.ok(lanes.length > 0, "the ghost roll painted no black-key lanes");
    assert.ok(
      lanes.every((count) => count === 12),
      `the ghost roll spans ${lanes.join(", ")} lanes instead of 12 (58..69)`,
    );
  } finally {
    await driver.close();
  }
});

test("test_example_follows_language_and_theme", async () => {
  const driver = await startBrowser({ root: WEB, width: 900, height: 700 });
  try {
    await driver.send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-color-scheme", value: "light" }],
    });
    await reload(driver);
    let snap = await state(driver);
    assert.equal(snap.theme, "light");

    await driver.evaluate('document.querySelector("#lang").click()');
    await until(
      driver,
      `document.querySelector("#example").textContent === ${JSON.stringify(EN.example)}`,
    );
    snap = await state(driver);
    assert.equal(snap.lang, "en");
    assert.equal(snap.example.hidden, false);
    assert.equal(snap.example.text, EN.example);
    assert.equal(snap.empty.text, EN.empty_first);
    assertExampleCanvas(snap, EN);

    const lightPixels = await driver.evaluate(
      'document.querySelector("#roll").toDataURL()',
    );
    await driver.evaluate('document.querySelector("#theme").click()');
    await until(
      driver,
      `document.documentElement.dataset.theme === "dark" && getComputedStyle(document.documentElement).getPropertyValue("--roll-bar-ghost").trim() === "rgba(244, 239, 230, 0.25)"`,
    );
    const nightInk = await driver.evaluate(
      'getComputedStyle(document.documentElement).getPropertyValue("--roll-bar-ghost").trim()',
    );
    assert.equal(nightInk, "rgba(244, 239, 230, 0.25)");
    const nightPixels = await driver.evaluate(
      'document.querySelector("#roll").toDataURL()',
    );
    assert.notEqual(nightPixels, lightPixels, "the example was not redrawn for night");
    snap = await state(driver);
    assert.equal(snap.theme, "dark");
    assert.equal(snap.example.text, EN.example);
    assert.equal(snap.empty.text, EN.empty_first);
    assertExampleCanvas(snap, EN);
  } finally {
    try {
      if ((await driver.evaluate("document.documentElement.lang")) !== "fr") {
        await driver.evaluate('document.querySelector("#lang").click()');
      }
    } catch {
      // The page may have failed before language could be restored.
    }
    await driver.close();
  }
});

test("test_demo_replaces_example_and_never_brings_it_back", async () => {
  const driver = await newDriver();
  try {
    const rows = await pressDemo(driver);
    assert.ok(rows > 0, "the demo produced no notes");
    await until(
      driver,
      `document.querySelector("#example").hidden && !document.querySelector("#notes-table").hidden && !document.querySelector("#roll").hasAttribute("data-ghost") && document.querySelector("#roll").getAttribute("role") === "slider"`,
    );
    let snap = await state(driver);
    assert.equal(snap.example.hidden, true);
    assert.equal(snap.example.text, "");
    assert.equal(snap.roll["data-ghost"], undefined);
    assert.equal(snap.roll.role, "slider");
    assert.equal(snap.roll.tabindex, "0");
    assert.equal(snap.roll["aria-label"], FR.roll_aria);
    for (const name of ARIA_VALUES) {
      assert.notEqual(snap.roll[name], undefined, `the demo canvas lost ${name}`);
    }
    assert.equal(snap.empty.hidden, true);
    assert.equal(snap.tableHidden, false);
    assert.ok(snap.rows > 0);
    assert.equal(await rollGhost(driver), null);

    await driver.evaluate('document.querySelector("#lang").click()');
    await until(
      driver,
      `document.querySelector("#roll").getAttribute("aria-label") === ${JSON.stringify(EN.roll_aria)}`,
    );
    snap = await state(driver);
    assert.equal(snap.lang, "en");
    assert.equal(snap.example.hidden, true);
    assert.equal(snap.roll["data-ghost"], undefined);
    assert.equal(snap.roll.role, "slider");
    assert.equal(snap.roll["aria-label"], EN.roll_aria);
    for (const name of ARIA_VALUES) {
      assert.notEqual(snap.roll[name], undefined, `the demo canvas lost ${name}`);
    }
    assert.equal(snap.tableHidden, false);
    assert.ok(snap.rows > 0);
    assert.equal(await rollGhost(driver), null);
  } finally {
    try {
      if ((await driver.evaluate("document.documentElement.lang")) !== "fr") {
        await driver.evaluate('document.querySelector("#lang").click()');
      }
    } catch {
      // The page may have failed before language could be restored.
    }
    await driver.close();
  }
});

test("test_silent_signal_says_empty_take_and_failed_or_empty_capture_returns_example", async () => {
  const driver = await newDriver();
  try {
    await chooseFile(driver, SILENT, async () =>
      driver.evaluate(
        `document.querySelector("#status").textContent.trim() === ${JSON.stringify(FR.ready)} && document.querySelector("#empty").textContent.trim() === ${JSON.stringify(FR.empty_take)}`,
      ),
    );
    let snap = await state(driver);
    assert.equal(snap.status, FR.ready);
    assert.equal(snap.example.hidden, true);
    assert.equal(snap.roll["data-ghost"], undefined);
    assert.equal(snap.roll.role, undefined);
    assert.equal(snap.roll["aria-label"], FR.roll_aria);
    assert.equal(snap.roll.tabindex, undefined);
    for (const name of ARIA_VALUES) {
      assert.equal(snap.roll[name], undefined, `the silent take kept ${name}`);
    }
    assert.equal(snap.empty.hidden, false);
    assert.equal(snap.empty.text, FR.empty_take);
    assert.equal(snap.tableHidden, true);
    assert.equal(snap.rows, 0);
    assert.equal(await rollGhost(driver), null);

    await reload(driver);
    await driver.evaluate(refusedMicRig());
    await driver.evaluate('document.querySelector("#record").click()');
    await until(
      driver,
      `document.querySelector("#status").textContent.trim() === ${JSON.stringify(FR.error_mic_blocked)} && document.querySelector("#example").hidden === false && document.querySelector("#roll").dataset.ghost === "true"`,
    );
    snap = await state(driver);
    assert.equal(snap.status, FR.error_mic_blocked);
    assert.equal(snap.example.hidden, false);
    assert.equal(snap.example.text, FR.example);
    assert.equal(snap.empty.text, FR.empty_first);
    assert.equal(snap.tableHidden, true);
    assert.equal(snap.rows, 0);
    assert.deepEqual(snap.storage, []);
    assertExampleCanvas(snap, FR);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());

    await reload(driver);
    await driver.evaluate(noBlockRig());
    for (let waited = 0; waited < 5000; waited += 100) {
      if (await driver.evaluate("!document.querySelector('#stop').disabled")) break;
      await driver.evaluate('document.querySelector("#record").click()');
      await sleep(100);
    }
    assert.equal(
      await driver.evaluate("!document.querySelector('#stop').disabled"),
      true,
      "the no-block capture never opened",
    );
    await driver.evaluate('document.querySelector("#stop").click()');
    // These UI facts only appear after capture.stop() clears its busy flag:
    // while capture.busy() is true, renderGhost keeps the example hidden.
    await until(
      driver,
      `document.querySelector("#status").textContent.trim() === ${JSON.stringify(FR.stopped)} && !document.querySelector("#record").disabled && document.querySelector("#stop").disabled && document.querySelector("#example").hidden === false && document.querySelector("#roll").dataset.ghost === "true"`,
    );
    snap = await state(driver);
    assert.equal(snap.example.hidden, false);
    assert.equal(snap.example.text, FR.example);
    assert.equal(snap.empty.hidden, false);
    assert.equal(snap.empty.text, FR.empty_first);
    assert.equal(snap.tableHidden, true);
    assert.equal(snap.rows, 0);
    assert.equal(snap.readoutHidden, true);
    assert.equal(snap.clockHidden, true);
    assert.deepEqual(snap.storage, []);
    assertExampleCanvas(snap, FR);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());

    const beforeKeys = snap;
    const focused = await driver.evaluate(`(() => {
      const roll = document.querySelector("#roll");
      roll.focus();
      const focused = document.activeElement === roll;
      document.dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true }));
      roll.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
      return focused;
    })()`);
    await sleep(150);
    assert.equal(focused, false, "the dead seek canvas took focus");
    assert.equal(
      await driver.evaluate("document.activeElement === document.querySelector('#roll')"),
      false,
      "the dead seek canvas is focused",
    );
    const afterKeys = await state(driver);
    assert.deepEqual(afterKeys, beforeKeys, "Space or an arrow changed the example");
  } finally {
    await driver.close();
  }
});

test("test_example_leaves_at_the_gesture_before_capture_or_decode_answers", async () => {
  const driver = await newDriver();
  try {
    await driver.evaluate(pendingMicRig());
    await driver.evaluate('document.querySelector("#record").click()');
    await until(driver, "window.__micPrompted === true");
    let snap = await state(driver);
    assert.equal(snap.example.hidden, true);
    assert.equal(snap.roll["data-ghost"], undefined);
    assert.equal(snap.roll.role, undefined);
    assert.equal(snap.roll["aria-label"], FR.roll_aria);
    assert.equal(snap.roll.tabindex, undefined);
    assert.equal(snap.empty.hidden, false);
    assert.equal(snap.empty.text, FR.empty_first);
    assert.equal(snap.tableHidden, true);
    assert.equal(await rollGhost(driver), null);

    await driver.evaluate("window.__denyMic()");
    await until(
      driver,
      `document.querySelector("#status").textContent.trim() === ${JSON.stringify(FR.error_mic_blocked)} && document.querySelector("#example").hidden === false && document.querySelector("#roll").dataset.ghost === "true"`,
    );
    assertExampleCanvas(await state(driver), FR);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());

    await reload(driver);
    await driver.evaluate(pendingDecodeRig());
    await chooseFile(driver, SILENT, async () =>
      driver.evaluate("window.__decodePending === true"),
    );
    snap = await state(driver);
    assert.equal(snap.example.hidden, true);
    assert.equal(snap.roll["data-ghost"], undefined);
    assert.equal(snap.roll.role, undefined);
    assert.equal(snap.roll["aria-label"], FR.roll_aria);
    assert.equal(snap.roll.tabindex, undefined);
    assert.equal(snap.empty.hidden, false);
    assert.equal(snap.empty.text, FR.empty_first);
    assert.equal(snap.tableHidden, true);
    assert.equal(snap.rows, 0);
    assert.equal(await rollGhost(driver), null);

    await driver.evaluate("window.__rejectDecode()");
    await until(
      driver,
      `document.querySelector("#status").textContent.trim() === ${JSON.stringify(FR.error_file)} && document.querySelector("#example").hidden === false && document.querySelector("#roll").dataset.ghost === "true"`,
    );
    snap = await state(driver);
    assert.equal(snap.empty.text, FR.empty_first);
    assertExampleCanvas(snap, FR);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());
  } finally {
    await driver.close();
  }
});

test("test_example_opens_with_blocked_storage", async () => {
  const driver = await startBrowser({ root: WEB, width: 900, height: 700 });
  try {
    await driver.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        window.__storageAttempts = 0;
        const deny = () => {
          window.__storageAttempts += 1;
          throw new DOMException("storage blocked", "SecurityError");
        };
        Storage.prototype.getItem = deny;
        Storage.prototype.setItem = deny;
      })();`,
    });
    await driver.send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-color-scheme", value: "light" }],
    });
    await driver.send("Page.reload");
    await until(driver, "Boolean(document.querySelector('#demo'))");
    await openExample(driver);
    let snap = await state(driver);
    assert.equal(snap.example.hidden, false);
    assert.equal(snap.example.text, FR.example);
    assert.equal(snap.empty.text, FR.empty_first);
    assertExampleCanvas(snap, FR);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());
    assert.ok(
      await driver.evaluate("window.__storageAttempts > 0"),
      "the page never tried to read storage",
    );
    assert.deepEqual(pageErrors(driver), [], "blocked storage threw on open");

    await driver.evaluate('document.querySelector("#lang").click()');
    await until(
      driver,
      `document.querySelector("#example").textContent === ${JSON.stringify(EN.example)}`,
    );
    await driver.evaluate('document.querySelector("#theme").click()');
    await until(driver, 'document.documentElement.dataset.theme === "dark"');
    snap = await state(driver);
    assert.equal(snap.lang, "en");
    assert.equal(snap.theme, "dark");
    assert.equal(snap.example.text, EN.example);
    assert.equal(snap.empty.text, EN.empty_first);
    assertExampleCanvas(snap, EN);
    assert.deepEqual(await rollGhost(driver), demoGhostNotes());
    assert.deepEqual(pageErrors(driver), [], "blocked storage threw on a toggle");
  } finally {
    try {
      if ((await driver.evaluate("document.documentElement.lang")) !== "fr") {
        await driver.evaluate('document.querySelector("#lang").click()');
      }
    } catch {
      // The page may have failed before language could be restored.
    }
    await driver.close();
  }
});

test("test_example_caption_wraps_without_overflow", async () => {
  const driver = await newDriver();
  try {
    await driver.send("Emulation.setDeviceMetricsOverride", {
      width: 320,
      height: 700,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await until(driver, "window.innerWidth === 320");
    await sleep(200);
    const layout = JSON.parse(
      await driver.evaluate(`JSON.stringify((() => {
        const example = document.querySelector("#example");
        const box = example.getBoundingClientRect();
        const style = getComputedStyle(example);
        const range = document.createRange();
        range.selectNodeContents(example);
        const lines = new Set(
          [...range.getClientRects()].map((rect) => Math.round(rect.top)),
        ).size;
        const fontSize = parseFloat(style.fontSize);
        const lineHeight = parseFloat(style.lineHeight) || fontSize * 1.2;
        return {
          innerWidth: window.innerWidth,
          scrollWidth: document.documentElement.scrollWidth,
          clientWidth: document.documentElement.clientWidth,
          hidden: example.hidden,
          left: box.left,
          right: box.right,
          height: box.height,
          lineHeight,
          lines,
        };
      })())`),
    );
    assert.equal(layout.hidden, false);
    assert.ok(
      layout.scrollWidth <= layout.innerWidth + 1,
      `the page overflows at 320 px: ${layout.scrollWidth} > ${layout.innerWidth}`,
    );
    assert.ok(
      layout.scrollWidth <= layout.clientWidth + 1,
      `the page has a horizontal scrollbar: ${layout.scrollWidth} > ${layout.clientWidth}`,
    );
    assert.ok(
      layout.left >= 0 && layout.right <= layout.innerWidth + 0.5,
      `the caption leaves the viewport: ${layout.left}..${layout.right}`,
    );
    assert.ok(
      layout.lines > 1,
      `the caption stayed on ${layout.lines} line at 320 px`,
    );
    assert.ok(
      layout.height > layout.lineHeight,
      `the caption height ${layout.height} did not grow past one line ${layout.lineHeight}`,
    );
  } finally {
    await driver.close();
  }
});

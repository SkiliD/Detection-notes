// The opt-in companion client: the page only asks when the singer checks the
// box, speaks to one loopback origin, and never lets a companion answer or a
// failure replace the page's own YIN reading.
//
// The unit half injects a fake `fetch`: every failure kind (offline, timeout,
// version, refusal codes) is proven with no server and no waiting. The browser
// half serves the real page, checks the box and watches its own requests with
// `window.fetch` overridden for the companion origin only — the demo's table
// and status must stay untouched, the report must follow the language, and a
// retry must work after the companion comes back.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  ANALYZE_TIMEOUT_MS,
  COMPANION_URL,
  COMPANION_ERROR_KEYS,
  HEALTH_TIMEOUT_MS,
  companionResultKey,
  requestCompanion,
} from "../companion.js";
import { pressDemo, sleep, startBrowser } from "./browser.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const STRINGS = JSON.parse(await readFile(join(WEB, "strings.json"), "utf8"));

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const HEALTH = { app: "v2m", api: 1, version: "test", features: ["analyze"] };
const REPORT = { api: 1, report: { n_notes: 2, tempo: { bpm: 120 } } };

function hangUntilAborted(_url, init) {
  return new Promise((_resolve, reject) => {
    init.signal.addEventListener("abort", () => {
      const error = new Error("aborted");
      error.name = "AbortError";
      reject(error);
    });
  });
}

test("the companion origin is the default loopback port, and no wildcard", () => {
  assert.equal(COMPANION_URL, "http://127.0.0.1:8765");
  assert.ok(HEALTH_TIMEOUT_MS > 0 && HEALTH_TIMEOUT_MS <= 2000);
  assert.ok(ANALYZE_TIMEOUT_MS >= 10000 && ANALYZE_TIMEOUT_MS <= 60000);
  assert.ok(HEALTH_TIMEOUT_MS < ANALYZE_TIMEOUT_MS);
});

test("every companion message key exists in both languages and names no port", () => {
  const keys = [
    "companion_enable",
    "companion_retry",
    "companion_analyzing",
    "companion_offline",
    "companion_timeout",
    "companion_version",
    "companion_refused",
    "companion_report",
    "companion_report_one",
    ...Object.values(COMPANION_ERROR_KEYS),
  ];
  for (const language of ["fr", "en"]) {
    for (const key of keys) {
      const text = STRINGS[language][key];
      assert.ok(typeof text === "string" && text.length > 0, `${language} is missing ${key}`);
      assert.ok(!/\b8765\b/.test(text), `${language}/${key} names the port in its copy`);
    }
  }
});

test("a healthy companion receives the WAV and returns its report", async () => {
  const calls = [];
  const wav = new Uint8Array([82, 73, 70, 70, 1, 2, 3]);
  const fetchImpl = async (url, init) => {
    calls.push({ url, method: init.method, headers: init.headers, body: init.body });
    if (url.endsWith("/health")) return jsonResponse(HEALTH);
    if (url.endsWith("/analyze")) return jsonResponse(REPORT);
    throw new Error(`unexpected ${url}`);
  };
  const result = await requestCompanion(wav, {
    fetchImpl,
    baseUrl: "http://127.0.0.1:8765/",
    healthTimeoutMs: 100,
    analyzeTimeoutMs: 100,
  });
  assert.deepEqual(result, { ok: true, report: REPORT.report });
  assert.equal(calls.length, 2);
  assert.equal(calls[0].url, "http://127.0.0.1:8765/health");
  assert.equal(calls[0].method, "GET");
  assert.equal(calls[1].url, "http://127.0.0.1:8765/analyze");
  assert.equal(calls[1].method, "POST");
  assert.equal(calls[1].headers["Content-Type"], "audio/wav");
  assert.equal(calls[1].body, wav);
  assert.equal(companionResultKey(result), null);
});

test("an absent companion fails fast before any audio is posted", async () => {
  let calls = 0;
  const fetchImpl = async () => {
    calls += 1;
    throw new TypeError("fetch failed");
  };
  const result = await requestCompanion(new Uint8Array([1]), { fetchImpl });
  assert.deepEqual(result, { ok: false, kind: "offline" });
  assert.equal(calls, 1);
  assert.equal(companionResultKey(result), "companion_offline");
});

test("a companion that does not answer in time is a timeout, not a wait forever", async () => {
  const health = await requestCompanion(new Uint8Array([1]), {
    fetchImpl: hangUntilAborted,
    healthTimeoutMs: 10,
    analyzeTimeoutMs: 100,
  });
  assert.deepEqual(health, { ok: false, kind: "timeout" });
  assert.equal(companionResultKey(health), "companion_timeout");

  const analyze = await requestCompanion(new Uint8Array([1]), {
    fetchImpl: async (url, init) => {
      if (url.endsWith("/health")) return jsonResponse(HEALTH);
      return hangUntilAborted(url, init);
    },
    healthTimeoutMs: 100,
    analyzeTimeoutMs: 10,
  });
  assert.deepEqual(analyze, { ok: false, kind: "timeout" });
});

test("a companion with another app, API or missing analyze feature is refused as a version", async () => {
  for (const health of [
    { ...HEALTH, app: "other" },
    { ...HEALTH, api: 2 },
    { ...HEALTH, features: ["render"] },
    { ...HEALTH, features: "analyze" },
  ]) {
    let posts = 0;
    const result = await requestCompanion(new Uint8Array([1]), {
      fetchImpl: async (url) => {
        if (url.endsWith("/health")) return jsonResponse(health);
        posts += 1;
        return jsonResponse(REPORT);
      },
      healthTimeoutMs: 100,
      analyzeTimeoutMs: 100,
    });
    assert.deepEqual(result, { ok: false, kind: "version" });
    assert.equal(posts, 0, "audio was posted to an incompatible companion");
    assert.equal(companionResultKey(result), "companion_version");
  }

  const badJson = await requestCompanion(new Uint8Array([1]), {
    fetchImpl: async () => new Response("not json", { status: 200 }),
    healthTimeoutMs: 100,
    analyzeTimeoutMs: 100,
  });
  assert.deepEqual(badJson, { ok: false, kind: "version" });
});

test("a refused analysis carries its status and error code, and the page maps codes to sentences", async () => {
  const cases = [
    [429, "busy", "companion_busy"],
    [400, "audio", "companion_audio"],
    [413, "too-large", "companion_too_large"],
    [415, "media-type", "companion_media"],
    [422, "incomplete", "companion_incomplete"],
    [500, "internal", "companion_refused"],
  ];
  for (const [status, error, key] of cases) {
    const result = await requestCompanion(new Uint8Array([1]), {
      fetchImpl: async (url) => {
        if (url.endsWith("/health")) return jsonResponse(HEALTH);
        return jsonResponse({ error }, status);
      },
      healthTimeoutMs: 100,
      analyzeTimeoutMs: 100,
    });
    assert.deepEqual(result, { ok: false, kind: "refused", status, code: error });
    assert.equal(companionResultKey(result), key);
  }

  const plain = await requestCompanion(new Uint8Array([1]), {
    fetchImpl: async (url) => {
      if (url.endsWith("/health")) return jsonResponse(HEALTH);
      return new Response("", { status: 503 });
    },
    healthTimeoutMs: 100,
    analyzeTimeoutMs: 100,
  });
  assert.deepEqual(plain, { ok: false, kind: "refused", status: 503 });
  assert.equal(companionResultKey(plain), "companion_refused");

  const wrongAnalyze = await requestCompanion(new Uint8Array([1]), {
    fetchImpl: async (url) => {
      if (url.endsWith("/health")) return jsonResponse(HEALTH);
      return jsonResponse({ api: 2, report: {} });
    },
    healthTimeoutMs: 100,
    analyzeTimeoutMs: 100,
  });
  assert.deepEqual(wrongAnalyze, { ok: false, kind: "version" });
});

test("the page's opt-in companion line sits beside the demo reading and survives a language switch", async () => {
  const driver = await startBrowser({ root: WEB, width: 1200, height: 900 });
  try {
    await sleep(300);
    await driver.evaluate(`(() => {
      const original = window.fetch.bind(window);
      window.__companionCalls = [];
      window.__companionMode = "ok";
      window.fetch = async (url, options = {}) => {
        const target = String(url);
        if (!target.startsWith("http://127.0.0.1:8765/")) return original(url, options);
        window.__companionCalls.push({
          url: target,
          method: options.method ?? "GET",
          type: options.headers?.["Content-Type"] ?? null,
          bytes: options.body ? options.body.length : 0,
        });
        if (window.__companionMode === "offline") throw new TypeError("fetch failed");
        if (target.endsWith("/health")) {
          return new Response(JSON.stringify({app:"v2m",api:1,version:"test",features:["analyze"]}), {status:200});
        }
        if (target.endsWith("/analyze")) {
          return new Response(JSON.stringify({
            api: 1,
            report: {n_notes: 16, tempo: {bpm: 119.89}, meter: "4/4", key: {best: "C major"}, notes: []},
          }), {status:200});
        }
        throw new TypeError("unexpected companion route");
      };
    })()`);

    const opening = await driver.evaluate(`({
      checked: document.querySelector("#companion").checked,
      statusHidden: document.querySelector("#companion-status").hidden,
      retryHidden: document.querySelector("#companion-retry").hidden,
    })`);
    assert.deepEqual(opening, { checked: false, statusHidden: true, retryHidden: true });

    // Checking the box with no take asks nothing: there is nothing to post.
    await driver.evaluate("document.querySelector('#companion').click()");
    await sleep(300);
    assert.equal(
      await driver.evaluate("window.__companionCalls.length"),
      0,
      "checking the box without a take posted to the companion",
    );
    assert.equal(await driver.evaluate("document.querySelector('#companion-status').hidden"), true);

    const rows = await pressDemo(driver);
    const expectedFr = STRINGS.fr.companion_report
      .replace("{notes}", "16")
      .replace("{bpm}", "119,9")
      .replace("{meter}", "4/4")
      .replace("{key}", "C major");
    const read = () =>
      driver.evaluate(
        `(() => { const line = document.querySelector("#companion-status"); return {
          hidden: line.hidden,
          text: line.textContent,
          retryHidden: document.querySelector("#companion-retry").hidden,
          rows: document.querySelectorAll("#rows tr").length,
          status: document.querySelector("#status").textContent.trim(),
        }; })()`,
      );
    let state = await read();
    for (let waited = 0; waited < 5000 && state.text !== expectedFr; waited += 100) {
      await sleep(100);
      state = await read();
    }
    assert.equal(state.hidden, false, "the companion line stayed hidden after the demo loaded");
    assert.equal(state.text, expectedFr);
    assert.equal(state.retryHidden, true);
    assert.equal(state.rows, rows, "the companion report replaced the page's own reading");
    assert.notEqual(state.status, expectedFr, "the companion sentence replaced #status");

    const calls = await driver.evaluate("window.__companionCalls");
    assert.equal(calls.length, 2);
    assert.deepEqual(
      calls.map((call) => [call.url, call.method]),
      [
        ["http://127.0.0.1:8765/health", "GET"],
        ["http://127.0.0.1:8765/analyze", "POST"],
      ],
    );
    assert.equal(calls[1].type, "audio/wav");
    assert.ok(calls[1].bytes > 44, "the posted WAV has no audio samples");

    // The same stored report follows the page's language without a new request.
    await driver.evaluate("document.querySelector('#lang').click()");
    const expectedEn = STRINGS.en.companion_report
      .replace("{notes}", "16")
      .replace("{bpm}", "119.9")
      .replace("{meter}", "4/4")
      .replace("{key}", "C major");
    state = await read();
    assert.equal(state.text, expectedEn);
    await driver.evaluate("document.querySelector('#lang').click()");
    state = await read();
    assert.equal(state.text, expectedFr);
    assert.equal(await driver.evaluate("window.__companionCalls.length"), 2);

    // An absent companion fails fast and leaves the reading intact; Retry
    // asks again once it is back.
    await driver.evaluate("window.__companionMode = 'offline'");
    await driver.evaluate("document.querySelector('#companion').click()");
    await driver.evaluate("document.querySelector('#companion').click()");
    for (let waited = 0; waited < 5000; waited += 100) {
      state = await read();
      if (state.text === STRINGS.fr.companion_offline) break;
      await sleep(100);
    }
    assert.equal(state.text, STRINGS.fr.companion_offline);
    assert.equal(state.retryHidden, false, "the offline sentence offers no retry");
    assert.equal(state.rows, rows, "the offline companion changed the page's reading");
    assert.equal(await driver.evaluate("window.__companionCalls.length"), 3);

    await driver.evaluate("window.__companionMode = 'ok'");
    await driver.evaluate("document.querySelector('#companion-retry').click()");
    for (let waited = 0; waited < 5000; waited += 100) {
      state = await read();
      if (state.text === expectedFr) break;
      await sleep(100);
    }
    assert.equal(state.text, expectedFr);
    assert.equal(state.retryHidden, true);
    assert.equal(state.rows, rows, "the retried companion report changed the reading");
    const after = await driver.evaluate("window.__companionCalls");
    assert.equal(after.length, 5);
    assert.deepEqual(
      after.slice(3).map((call) => [call.url, call.method]),
      [
        ["http://127.0.0.1:8765/health", "GET"],
        ["http://127.0.0.1:8765/analyze", "POST"],
      ],
    );
  } finally {
    await driver.close();
  }
});

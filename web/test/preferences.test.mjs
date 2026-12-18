// The other two remembered choices: the page's language and the listening
// mode a gesture resumes.
//
// `tests/test_web_build.py` reads the source that plans them; this file proves
// the browser actually reads and writes them. The mode is written only when a
// playback starts, so the check starts one, reloads, loads a take, and asks
// SPACE to resume it — the same gesture the page promises.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { audioState, chooseFile, sleep, startBrowser } from "./browser.mjs";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const TAKE = fileURLToPath(new URL("../../tests/data/parity.wav", import.meta.url));
const STRINGS = JSON.parse(await readFile(join(WEB, "strings.json"), "utf8"));
const EN = STRINGS.en;
const FR = STRINGS.fr;

let page = null;

test.after(async () => {
  if (page) await page.close();
});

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

async function language(page_) {
  return page_.evaluate(
    "({ lang: document.documentElement.lang, button: document.querySelector('#lang').textContent, " +
      "title: document.title, stored: localStorage.getItem('v2m-web-lang') })",
  );
}

async function status(page_) {
  return page_.evaluate("document.querySelector('#status').textContent.trim()");
}

async function waitForText(page_, selector, text, timeoutMs = 4000) {
  for (let waited = 0; waited < timeoutMs; waited += 100) {
    const seen = await page_.evaluate(
      `document.querySelector(${JSON.stringify(selector)}).textContent.trim()`,
    );
    if (seen === text) return true;
    await sleep(100);
  }
  return false;
}

test("the language is remembered and the page opens in it", async () => {
  page = await startBrowser({ root: WEB, width: 1000, height: 800 });

  assert.deepEqual(await language(page), {
    lang: "fr",
    button: "EN",
    title: FR.page_title,
    stored: null,
  });
  // The module binds its handlers after the markup: a click before that is a
  // silent no-op, so the press is retried until the stored choice moves.
  for (let waited = 0; waited < 3000; waited += 100) {
    await page.evaluate("document.querySelector('#lang').click()");
    if ((await page.evaluate("localStorage.getItem('v2m-web-lang')")) === "en") break;
    await sleep(100);
  }
  assert.deepEqual(await language(page), {
    lang: "en",
    button: "FR",
    title: EN.page_title,
    stored: "en",
  });

  await reload(page);
  await until(page, "document.documentElement.lang === 'en'");
  assert.deepEqual(await language(page), {
    lang: "en",
    button: "FR",
    title: EN.page_title,
    stored: "en",
  });
});

test("the listen mode is remembered and SPACE resumes it", async (t) => {
  assert.ok(page, "the page was opened by the language test");
  if ((await audioState(page)) !== "running") {
    t.skip("no audio output device: the mode is written only when playback starts");
    return;
  }

  const ready = async () =>
    (await page.evaluate("document.querySelectorAll('#rows tr').length")) > 0;
  await chooseFile(page, TAKE, ready);
  await until(page, "!document.querySelector('#listen').disabled");

  // Start the VOICE + piano: the non-default mode, so a page that stopped
  // reading MODE_KEY would fall back to piano and fail the assertions below.
  await page.evaluate("document.querySelector('#voice').click()");
  assert.ok(
    await waitForText(page, "#voice", EN.listen_stop),
    `the voice listen never started (status: ${await status(page)})`,
  );
  const stored = await page.evaluate("localStorage.getItem('v2m-web-mode')");
  assert.equal(stored, "mix", "the started mode was not remembered");

  // Stop, then reload: a fresh page has no take, only the stored mode.
  await page.evaluate("document.querySelector('#voice').click()");
  await sleep(150);
  await reload(page);
  await chooseFile(page, TAKE, ready);

  // SPACE resumes the remembered mode; the button that says "Stop listening"
  // names which half is sounding.
  await page.evaluate(
    "document.body.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true }))",
  );
  assert.ok(
    await waitForText(page, "#voice", EN.listen_stop),
    "SPACE did not resume the remembered voice mode",
  );
  assert.equal(
    await page.evaluate("document.querySelector('#listen').textContent.trim()"),
    EN.listen,
    "the non-resumed half still looks pressed",
  );
  assert.equal(
    await page.evaluate("localStorage.getItem('v2m-web-mode')"),
    "mix",
    "the resumed gesture rewrote the mode",
  );
});

test("the theme is remembered across a reload", async () => {
  assert.ok(page, "the page was opened by the language test");
  const before = await page.evaluate("document.documentElement.dataset.theme");
  const next = before === "dark" ? "light" : "dark";

  for (let waited = 0; waited < 3000; waited += 100) {
    await page.evaluate("document.querySelector('#theme').click()");
    if ((await page.evaluate("localStorage.getItem('v2m_theme')")) === next) break;
    await sleep(100);
  }
  assert.equal(
    await page.evaluate("document.documentElement.dataset.theme"),
    next,
    "the theme word did not paint its choice",
  );
  assert.equal(await page.evaluate("localStorage.getItem('v2m_theme')"), next);

  await reload(page);
  // `theme-init.js` paints the stored choice before the page modules load;
  // reading it after the reload's init proves the value outlived the document.
  await until(page, `document.documentElement.dataset.theme === ${JSON.stringify(next)}`);
  assert.equal(await page.evaluate("localStorage.getItem('v2m_theme')"), next);
});

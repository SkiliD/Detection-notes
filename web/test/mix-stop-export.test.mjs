// A mix listen builds one concatenated view of the take; stopping it releases
// that view. The take's blocks stay, so the next export must rebuild the view
// and still produce a complete archive.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const { audioState, exportedBytes, pressDemo, sleep, startBrowser } = await import("./browser.mjs");

const WEB = fileURLToPath(new URL("..", import.meta.url));
const STRINGS = JSON.parse(await readFile(join(WEB, "strings.json"), "utf8"));

test("a stopped mix listen still exports the take", async (t) => {
  const driver = await startBrowser({ root: WEB, width: 1000, height: 800, mute: false });
  try {
    await pressDemo(driver);
    const graph = await audioState(driver);
    if (graph !== "running") {
      t.diagnostic(`no audio output device (context ${graph})`);
      return;
    }

    const label = async (id) =>
      driver.evaluate(`document.querySelector("#${id}").textContent.trim()`);
    // The demo button starts its own playback (in the stored mode); if that is
    // not already a mix listen, start one. Either way, the STOP below is a
    // stopped mix listen, which is the path that releases the sample view.
    if ((await label("voice")) !== STRINGS.fr.listen_stop) {
      await driver.evaluate('document.querySelector("#voice").click()');
      for (let waited = 0; waited < 5000 && (await label("voice")) !== STRINGS.fr.listen_stop; waited += 100) {
        await sleep(100);
      }
    }
    assert.equal(
      await label("voice"),
      STRINGS.fr.listen_stop,
      "the mix listen did not start",
    );

    await driver.evaluate('document.querySelector("#voice").click()');
    for (let waited = 0; waited < 5000 && (await label("voice")) !== STRINGS.fr.listen_voice; waited += 100) {
      await sleep(100);
    }
    assert.equal(
      await driver.evaluate("document.querySelector('#voice').textContent.trim()"),
      STRINGS.fr.listen_voice,
      "the mix listen did not stop",
    );

    const { bytes } = await exportedBytes(driver, "bundle", { timeoutMs: 10000 });
    assert.equal(bytes.subarray(0, 2).toString("latin1"), "PK", "the export produced no archive");
  } finally {
    await driver.close();
  }
});

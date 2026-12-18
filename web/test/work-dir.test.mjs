// The web checks leave nothing behind: their work folder is deleted when the
// test process exits, and no check reaches around that helper.
//
// Every browser file writes takes, downloads and archives under the OS temp
// folder, and `node --test` starts one process per file: without a per-file
// cleanup, each run adds another `v2m-*` folder, and the download checks put
// real MIDI and ZIP files in it. The Playwright matrix (`tests/web_matrix/
// run.mjs`) is the same kind of check and is scanned too. The rule is held
// twice here — the behaviour in a child process (an exit listener cannot be
// watched from the process that is still running) and the convention in the
// sources.
import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";

const run = promisify(execFile);
const HERE = fileURLToPath(new URL(".", import.meta.url));
const BROWSER = pathToFileURL(join(HERE, "browser.mjs")).href;
// The matrix harness is a web check that `node --test` never starts, so it
// lives outside `web/test/` and has to be named here.
const MATRIX = join(HERE, "..", "..", "tests", "web_matrix", "run.mjs");
// Split so this file's own source cannot satisfy the scan below.
const TEMP_CALLS = ["mk" + "dtemp", "tmp" + "dir("];

test("a work folder is deleted once the test process exits", async () => {
  const script = `
    import { writeFile } from "node:fs/promises";
    import { join } from "node:path";
    import { workDir } from ${JSON.stringify(BROWSER)};
    const dir = await workDir("v2m-work-dir-");
    await writeFile(join(dir, "prise.mid"), "MThd");
    console.log(dir);
  `;
  const { stdout } = await run(process.execPath, ["--input-type=module", "-e", script]);
  const dir = stdout.trim();
  assert.match(dir, /v2m-work-dir-/, `the child named no work folder: ${JSON.stringify(dir)}`);
  assert.equal(
    existsSync(dir),
    false,
    `the work folder outlived its test process: ${dir}`,
  );
});

test("only browser.mjs makes a temp folder for a check", async () => {
  const files = (await readdir(HERE))
    .filter((name) => name.endsWith(".mjs") && name !== "browser.mjs")
    .map((name) => join(HERE, name));
  files.push(MATRIX);
  const offenders = [];
  for (const path of files) {
    const source = await readFile(path, "utf8");
    for (const needle of TEMP_CALLS) {
      if (source.includes(needle)) offenders.push(`${path}: ${needle}`);
    }
  }
  assert.deepEqual(
    offenders,
    [],
    `these checks make their own temp folder instead of calling workDir(): ${offenders.join(", ")}`,
  );
});

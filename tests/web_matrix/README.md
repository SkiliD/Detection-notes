# WebKit matrix on Ubuntu/WSL

Playwright's WebKit on Windows has no Web Audio, so the matrix's `file` and
`parity` checks need a Linux engine. This folder has the harness and a script
that rebuilds the user-local Linux environment. The harness itself is
unchanged.

## Build it

Run from the checkout, inside the Linux distribution:

```sh
bash tests/web_matrix/setup-wsl.sh
```

No root. Tested on WSL2 Ubuntu 24.04. It expects a bare distribution; it takes a few minutes and about 1.8 GB under `$HOME`:

- `~/.local/node` — Node 22.11.0
- `~/v2m-matrix` — Playwright 1.65.1
- `~/.cache/ms-playwright` — WebKit 2388
- `~/v2m-deps` — 682 MB of extracted libraries
- `~/v2m-apt` — 546 MB of `.deb`s and apt state

The `Host system is missing dependencies` box printed by `playwright install
webkit` is expected: the libraries are supplied at run time, not installed
system-wide.

## Run it

From the checkout **as WSL sees it** (quote a path with spaces), set the
environment, copy the harness beside the borrowed Playwright, and run WebKit:

```sh
set -eu
cd "/path/to/Detection notes"
export PATH="$HOME/.local/node/bin:$PATH"
export PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright"
export PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1
export LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH="$HOME/v2m-deps/usr/lib/x86_64-linux-gnu:$HOME/v2m-deps/lib/x86_64-linux-gnu"
export V2M_WEBKIT_LIBS="$LD_LIBRARY_PATH"
export GST_PLUGIN_SYSTEM_PATH_1_0="$HOME/v2m-deps/usr/lib/x86_64-linux-gnu/gstreamer-1.0:/usr/lib/x86_64-linux-gnu/gstreamer-1.0"
export GSETTINGS_SCHEMA_DIR="$HOME/v2m-deps/usr/share/glib-2.0/schemas"
export XDG_DATA_DIRS="$HOME/v2m-deps/usr/share:/usr/local/share:/usr/share"
export FONTCONFIG_PATH="$HOME/v2m-deps/etc/fonts"
export GIO_MODULE_DIR="$HOME/v2m-deps/usr/lib/x86_64-linux-gnu/gio/modules"
export XDG_RUNTIME_DIR="/tmp/xdg-v2m"
install -d -m 700 "$XDG_RUNTIME_DIR"
SCANNER="$(find "$HOME/v2m-deps/usr/lib" /usr/lib -name gst-plugin-scanner -type f 2>/dev/null | head -1)"
if [ -n "$SCANNER" ]; then export GST_PLUGIN_SCANNER="$SCANNER"; fi
WORK="$HOME/v2m-matrix/work"
rm -rf "$WORK"
mkdir -p "$WORK/tests"
cp -a web "$WORK/web"
cp -a tests/web_matrix "$WORK/tests/web_matrix"
cp -a tests/data "$WORK/tests/data"
cp -a tests/reference "$WORK/tests/reference"
cd "$WORK"
node tests/web_matrix/run.mjs webkit
```

Expected output (measured at 44.1 kHz; the rate is the browser's):

```text
webkit
  segmenter 10 desktop cases agree
  yin       262.68 Hz, 1.01 cents from the sung C4
  bundle    4 entries, audio deflated (engine supports deflate-raw)
  file      2 notes read at 44100 Hz
  parity    6 notes (C4 E4 E4 D4 G4 C2), worst boundary 0 ms at 44100 Hz
```

Exit 0 without a `precheck FAILED` line is the verdict. `workDir()` deletes
the temporary browser folder on a normal exit; the `work` copy stays under
`~/v2m-matrix` so the bare `playwright` import resolves. The
`MODULE_TYPELESS_PACKAGE_JSON` warning on stderr is benign.

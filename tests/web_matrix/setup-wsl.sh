#!/bin/sh
# Rebuild the user-local WebKit matrix environment on Ubuntu (WSL2 included), without root.
#
# Playwright's WebKit on Windows has no Web Audio, so the matrix's `file` and
# `parity` checks need a Linux engine. This script installs Node, Playwright
# and WebKit under $HOME, resolves WebKit's system libraries as .deb files,
# extracts them under $HOME, and patches the WPE launcher to see them.
#
# It writes nothing in the checkout. A rerun is safe: existing Node,
# Playwright and WebKit installs are reused.
# Tested on WSL2 Ubuntu 24.04; the run recipe is tests/web_matrix/README.md.
set -eu

NODE_VERSION="v22.11.0"
PLAYWRIGHT_VERSION="1.65.1"
MATRIX="$HOME/v2m-matrix"
DEPS="$HOME/v2m-deps"
APT="$HOME/v2m-apt"
DEBS="$APT/debs"

if [ "$(id -u)" -eq 0 ]; then
  echo "Run as your own user, not root: everything is installed under \$HOME." >&2
  exit 1
fi

echo "1/4 Node $NODE_VERSION under $HOME/.local/node"
export PATH="$HOME/.local/node/bin:$PATH"
export PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright"
if [ ! -x "$HOME/.local/node/bin/node" ]; then
  case "$(uname -m)" in
    x86_64|amd64) NODE_ARCH=x64 ;;
    aarch64|arm64) NODE_ARCH=arm64 ;;
    *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
  esac
  NODE_TARBALL="node-$NODE_VERSION-linux-$NODE_ARCH.tar.xz"
  mkdir -p "$HOME/.local/node"
  curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 \
    "https://nodejs.org/dist/$NODE_VERSION/$NODE_TARBALL" -o /tmp/node.tar.xz
  curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 \
    "https://nodejs.org/dist/$NODE_VERSION/SHASUMS256.txt" -o /tmp/node-shasums.txt
  EXPECTED="$(awk -v file="$NODE_TARBALL" '$2 == file { print $1; exit }' /tmp/node-shasums.txt)"
  [ -n "$EXPECTED" ] || { echo "no SHA256 for $NODE_TARBALL" >&2; exit 1; }
  ACTUAL="$(sha256sum /tmp/node.tar.xz | awk '{ print $1 }')"
  [ "$ACTUAL" = "$EXPECTED" ] || {
    echo "SHA256 mismatch for $NODE_TARBALL: expected $EXPECTED, got $ACTUAL" >&2
    exit 1
  }
  tar -xJf /tmp/node.tar.xz -C "$HOME/.local/node" --strip-components=1
fi
[ "$(node --version)" = "$NODE_VERSION" ] || {
  echo "expected Node $NODE_VERSION, found $(node --version); remove $HOME/.local/node and rerun." >&2
  exit 1
}

echo "2/4 Playwright $PLAYWRIGHT_VERSION under $MATRIX"
mkdir -p "$MATRIX"
cd "$MATRIX"
[ -f package.json ] || printf '{"name":"v2m-matrix","private":true}\n' > package.json
[ -d node_modules/playwright ] || npm install --no-save --no-package-lock "playwright@$PLAYWRIGHT_VERSION"
PLAYWRIGHT_ACTUAL="$(./node_modules/.bin/playwright --version)"
[ "$PLAYWRIGHT_ACTUAL" = "Version $PLAYWRIGHT_VERSION" ] || {
  echo "expected Version $PLAYWRIGHT_VERSION, found \"$PLAYWRIGHT_ACTUAL\"; remove $MATRIX/node_modules and rerun." >&2
  exit 1
}
./node_modules/.bin/playwright install webkit
# The installed driver's browsers.json pins the exact WebKit build.
WK="$HOME/.cache/ms-playwright/webkit-$(node -p "require('$MATRIX/node_modules/playwright-core/browsers.json').browsers.find((b) => b.name === 'webkit').revision")"
[ -d "$WK" ] || { echo "WebKit build missing: $WK" >&2; exit 1; }

echo "3/4 WebKit system libraries under $DEPS"
SOURCES="/etc/apt/sources.list.d/ubuntu.sources"
[ -f "$SOURCES" ] || SOURCES="/etc/apt/sources.list"
[ -f "$SOURCES" ] || { echo "no Ubuntu apt sources found" >&2; exit 1; }
mkdir -p "$APT/state/lists/partial" "$APT/cache/archives/partial" "$DEBS/partial" "$DEPS"
cat > "$APT/apt.conf" <<EOF
Dir::State "$APT/state";
Dir::State::status "/var/lib/dpkg/status";
Dir::Cache "$APT/cache";
Dir::Etc::sourcelist "$SOURCES";
Dir::Etc::sourceparts "-";
APT::Get::List-Cleanup "0";
EOF
./node_modules/.bin/playwright install-deps --dry-run webkit > /tmp/v2m-deps-raw.txt 2>&1 || true
grep -q 'Missing system dependencies (' /tmp/v2m-deps-raw.txt || {
  echo "Playwright did not report missing system dependencies; this recipe expects a bare Ubuntu 24.04." >&2
  exit 1
}
sed -n 's/^  \([a-z0-9][a-z0-9.+-]*\)$/\1/p' /tmp/v2m-deps-raw.txt > /tmp/v2m-packages.txt
[ -s /tmp/v2m-packages.txt ] || { echo "no package names parsed from the dry run" >&2; exit 1; }
if ! apt-get -c "$APT/apt.conf" -o Debug::NoLocking=1 -o APT::Sandbox::User="$(id -un)" \
  update > /tmp/v2m-apt-update.log 2>&1; then
  echo "apt-get update failed; falling back to the system package lists if present:" >&2
  tail -20 /tmp/v2m-apt-update.log >&2
fi
if ! find "$APT/state/lists" -name '*_Packages' -print -quit | grep -q .; then
  cp -a /var/lib/apt/lists/. "$APT/state/lists/"
fi
# apt resolves every dependency, checks each .deb against the signed package
# lists, and reuses the cache; curl would trust whatever the mirror sends.
apt-get -c "$APT/apt.conf" -o Debug::NoLocking=1 -o APT::Sandbox::User="$(id -un)" \
  -o Dir::Cache::archives="$DEBS" -o Acquire::Retries=5 \
  --download-only --yes install $(cat /tmp/v2m-packages.txt)
if ! find "$DEBS" -maxdepth 1 -name '*.deb' -print -quit | grep -q .; then
  echo "no .deb downloaded" >&2
  exit 1
fi
for deb in "$DEBS"/*.deb; do
  dpkg-deb --info "$deb" >/dev/null 2>&1 || { echo "invalid .deb: $deb" >&2; exit 1; }
  dpkg -x "$deb" "$DEPS"
done
du -sh "$DEPS"
cd "$MATRIX"

echo "4/4 Patch the WPE launcher"
INNER="$WK/minibrowser-wpe/MiniBrowser"
[ -f "$INNER" ] || { echo "missing WPE launcher: $INNER" >&2; exit 1; }
if ! grep -q V2M_WEBKIT_LIBS "$INNER"; then
  cp "$INNER" "$INNER.orig"
  sed -i 's|export LD_LIBRARY_PATH="${MYDIR}/lib:${MYDIR}/sys/lib"|export LD_LIBRARY_PATH="${MYDIR}/lib:${MYDIR}/sys/lib:${V2M_WEBKIT_LIBS:-}"|' "$INNER"
fi
grep -q V2M_WEBKIT_LIBS "$INNER" || { echo "launcher patch did not apply: inspect $INNER" >&2; exit 1; }
echo "setup done: $(node --version), $(./node_modules/.bin/playwright --version), $WK"
echo "next: run the matrix as described in tests/web_matrix/README.md (in the checkout)"

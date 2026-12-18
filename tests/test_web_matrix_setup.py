"""Guards the WSL rebuild recipe.

``setup-wsl.sh`` builds an environment outside the repo and ``README.md``
documents how to run it. A silent pin or path change would make the matrix
irreproducible, so this test reads both files.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "tests" / "web_matrix" / "setup-wsl.sh"
DOC = REPO / "tests" / "web_matrix" / "README.md"


def test_setup_keeps_pins_and_no_root():
    text = SETUP.read_text(encoding="utf-8")
    assert 'NODE_VERSION="v22.11.0"' in text
    assert 'PLAYWRIGHT_VERSION="1.65.1"' in text
    assert "set -eu" in text
    assert "sudo" not in text
    assert "V2M_WEBKIT_LIBS" in text
    assert "browsers.json" in text
    assert "install-deps --dry-run webkit" in text
    assert "dpkg -x" in text
    assert "SHASUMS256.txt" in text
    assert "sha256sum" in text
    assert "--download-only --yes install $(cat /tmp/v2m-packages.txt)" in text


def test_readmes_link_to_the_rebuild():
    for name in ("README.md", "README.fr.md"):
        text = (REPO / name).read_text(encoding="utf-8")
        assert "tests/web_matrix/setup-wsl.sh" in text
        assert "tests/web_matrix/README.md" in text


def test_doc_keeps_the_run_recipe():
    text = DOC.read_text(encoding="utf-8")
    assert "bash tests/web_matrix/setup-wsl.sh" in text
    assert "set -eu" in text
    assert "PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1" in text
    assert "LD_LIBRARY_PATH" in text
    assert "node tests/web_matrix/run.mjs webkit" in text

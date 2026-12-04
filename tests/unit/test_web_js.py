"""The pack's browser scripts: syntax of every web/*.js, and the button logic in tests/js/*.test.mjs, run with
Node's own test runner against a fake ComfyUI frontend (tests/js/fake_comfy.mjs). Skipped when node isn't
installed."""
import glob
import os
import shutil
import subprocess

import pytest

from _harness import REPO

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
WEB = sorted(glob.glob(os.path.join(REPO, "web", "*.js")))
JS_TESTS = sorted(glob.glob(os.path.join(REPO, "tests", "js", "*.test.mjs")))


@pytest.mark.parametrize("path", WEB, ids=os.path.basename)
def test_web_script_parses(path):
    res = subprocess.run([NODE, "--check", path], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("path", JS_TESTS, ids=os.path.basename)
def test_web_buttons(path):
    res = subprocess.run([NODE, "--test", "--test-reporter=spec", path], capture_output=True, text=True,
                         timeout=120, cwd=REPO)
    assert res.returncode == 0, res.stdout[-6000:] + res.stderr[-3000:]

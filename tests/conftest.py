"""Test setup for the Geiru Context Suite.

Two modes:
  - stub mode (default): ComfyUI is replaced by the small stand-ins in tests/stubs.
  - real mode: set COMFYUI_PATH to a ComfyUI checkout; the tests import the real modules (CPU only).

Either way the pack's modules are loaded as a package named geiru_context_suite_under_test whose path is the
repository, without running its __init__.py, and a fake `server` module records the HTTP routes the pack
registers, so their handlers can be called directly.
"""
import logging
import os
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import _harness  # noqa: E402  (sets up sys.path, the fake server and the package before any test imports)

import pytest  # noqa: E402


def pytest_configure(config):
    if os.environ.get("GEIRU_REQUIRE_REAL_COMFY") and not _harness.REAL_COMFY:
        raise pytest.UsageError("GEIRU_REQUIRE_REAL_COMFY is set but COMFYUI_PATH is not")


def pytest_report_header(config):
    if _harness.REAL_COMFY:
        return f"ComfyUI: real checkout at {_harness.COMFYUI_PATH}"
    return "ComfyUI: stubs (set COMFYUI_PATH to test against a real checkout)"


@pytest.fixture
def out_dirs(tmp_path, monkeypatch):
    """Point ComfyUI's output and input folders at fresh temporary folders."""
    import folder_paths
    out, inp = tmp_path / "output", tmp_path / "input"
    out.mkdir()
    inp.mkdir()
    monkeypatch.setattr(folder_paths, "output_directory", str(out), raising=False)
    monkeypatch.setattr(folder_paths, "input_directory", str(inp), raising=False)
    old_out, old_in = folder_paths.get_output_directory(), folder_paths.get_input_directory()
    folder_paths.set_output_directory(str(out))
    folder_paths.set_input_directory(str(inp))
    yield out, inp
    folder_paths.set_output_directory(old_out)
    folder_paths.set_input_directory(old_in)


@pytest.fixture(autouse=True)
def _fresh_attention_state():
    """The balanced-attention engine remembers which attention kernels work; start each test from scratch."""
    mod = sys.modules.get(f"{_harness.PKG}.geiru_balanced_attention")
    if mod is not None:
        for k in mod._WORKS:
            mod._WORKS[k] = None
        mod._HAS_FLASH.clear()
    yield


@pytest.fixture(autouse=True)
def _clear_sent_events():
    _harness.SERVER.sent.clear()
    yield


def pytest_collection_modifyitems(config, items):
    skip_real = pytest.mark.skip(reason="needs a real ComfyUI checkout (set COMFYUI_PATH)")
    for item in items:
        if "real_comfy" in item.keywords and not _harness.REAL_COMFY:
            item.add_marker(skip_real)


class _Unprefixed(logging.Handler):
    """Collects the pack's log lines that don't start with its [Geiru ...] prefix (R7: one format users can filter)."""
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.bad = []

    def emit(self, record):
        path = Path(record.pathname).resolve()
        if path.parent == _harness.REPO and not record.getMessage().startswith("[Geiru "):
            self.bad.append(f"{path.name}:{record.lineno}: {record.getMessage()}")


@pytest.fixture(autouse=True)
def _console_lines_have_the_prefix():
    handler = _Unprefixed()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
    assert not handler.bad, "log lines without the [Geiru ...] prefix:\n" + "\n".join(handler.bad)

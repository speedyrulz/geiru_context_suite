"""Shared test helpers: ComfyUI mode, the fake `server` module, the package loader, a model patcher and latents."""
import asyncio
import copy
import importlib
import json
import os
import sys
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
STUBS = Path(__file__).resolve().parent / "stubs"
COMFYUI_PATH = os.environ.get("COMFYUI_PATH") or ""
REAL_COMFY = bool(COMFYUI_PATH)
PKG = "geiru_context_suite_under_test"

if REAL_COMFY:
    sys.path.insert(0, os.path.abspath(COMFYUI_PATH))
    import comfy.cli_args
    comfy.cli_args.args.cpu = True          # before comfy.model_management is imported anywhere
else:
    sys.path.insert(0, str(STUBS))


# ---------------------------------------------------------------- fake server

class _Routes:
    def __init__(self):
        self.handlers = {}

    def _add(self, method, path):
        def deco(fn):
            self.handlers[(method, path)] = fn
            return fn
        return deco

    def get(self, path, **_):
        return self._add("GET", path)

    def post(self, path, **_):
        return self._add("POST", path)


class _PromptServer:
    instance = None

    def __init__(self):
        self.routes = _Routes()
        self.sent = []

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))


SERVER = _PromptServer()
_PromptServer.instance = SERVER
_server_mod = types.ModuleType("server")
_server_mod.PromptServer = _PromptServer
sys.modules["server"] = _server_mod


# ---------------------------------------------------------------- the pack, as a package without its __init__.py

_pkg = types.ModuleType(PKG)
_pkg.__path__ = [str(REPO)]
_pkg.__file__ = str(REPO / "__init__.py")
sys.modules[PKG] = _pkg


def load(name):
    """Import one of the pack's modules (e.g. load("nodes"))."""
    return importlib.import_module(f"{PKG}.{name}")


def route(method, path):
    return SERVER.routes.handlers[(method, path)]


class FakeRequest:
    """Enough of an aiohttp request for the pack's handlers."""

    def __init__(self, method="GET", query=None, headers=None, body=None):
        from yarl import URL
        self.method = method
        self.query = dict(query or {})
        self.rel_url = URL("/").with_query(self.query)
        self.headers = dict(headers or {})
        self._body = body

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body if self._body is not None else {}


def call(handler, request):
    """Run an aiohttp handler; returns (status, parsed JSON body or raw response)."""
    resp = asyncio.run(handler(request))
    body = getattr(resp, "text", None)
    try:
        body = json.loads(body) if body else body
    except (TypeError, ValueError):
        pass
    return resp.status, body


# ---------------------------------------------------------------- model patcher

class FakePatcher:
    """The parts of ComfyUI's ModelPatcher the pack uses, with the same clone semantics."""

    def __init__(self, model=None):
        self.model = model if model is not None else types.SimpleNamespace()
        self.model_options = {"transformer_options": {}}
        self.object_patches = {}
        self.wrappers = {}

    def clone(self):
        n = FakePatcher.__new__(FakePatcher)
        n.model = self.model
        n.model_options = _copy_options(self.model_options)
        n.object_patches = self.object_patches.copy()
        n.wrappers = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in self.wrappers.items()}
        return n

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def add_wrapper_with_key(self, wrapper_type, key, fn):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(fn)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)

    def get_wrappers(self, wrapper_type, key):
        return self.wrappers.get(wrapper_type, {}).get(key, [])

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def get_model_object(self, name):
        if name in self.object_patches:
            return self.object_patches[name]
        obj = self.model
        for part in name.split("."):
            obj = getattr(obj, part)
        return obj


def _copy_options(opts):
    out = {}
    for k, v in opts.items():
        if isinstance(v, dict):
            out[k] = _copy_options(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def make_patcher(model=None):
    """A real ModelPatcher in real mode (CPU), otherwise the fake one."""
    if REAL_COMFY:
        import comfy.model_patcher
        m = model if model is not None else torch.nn.Module()
        return comfy.model_patcher.ModelPatcher(m, torch.device("cpu"), torch.device("cpu"))
    return FakePatcher(model)


def wrappers_of(patcher, wrapper_type, key):
    return list(patcher.get_wrappers(wrapper_type, key))


def apply_object_patches(patcher):
    """Return {name: patched object} for a patcher's object patches (what ComfyUI would set when it loads)."""
    return dict(patcher.object_patches)


# ---------------------------------------------------------------- latents

C, H, W = 24, 4, 6          # small video latent: 24 channels like H3, tiny picture
AC = 8                      # audio latent channels for the tests


def frames_to_latents(frames):
    """17n + 5 pixel frames -> 5n + 2 video latents."""
    return ((frames - 5) // 17) * 5 + 2


def video_latent(t, fill=None, seed=0):
    """[1, C, t, H, W]; fill=None gives each latent t the constant value t (so slices are easy to check)."""
    if fill == "random":
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, C, t, H, W, generator=g)
    v = torch.arange(t, dtype=torch.float32).view(1, 1, t, 1, 1).expand(1, C, t, H, W).clone()
    return v if fill is None else v * 0 + fill


def audio_latent(steps, offset=0.0):
    """[1, AC, 2, steps] with value offset + step index along the time axis."""
    return (torch.arange(steps, dtype=torch.float32) + offset).view(1, 1, 1, steps).expand(1, AC, 2, steps).clone()


def nested(*parts):
    from comfy.nested_tensor import NestedTensor
    return NestedTensor(tuple(parts))


def av_latent(t, audio_steps=None, video_offset=0.0, audio_offset=0.0, packed=True):
    v = video_latent(t) + video_offset
    a = audio_latent(audio_steps if audio_steps is not None else 0, audio_offset) if audio_steps else None
    parts = [v] if a is None else [v, a]
    if packed and len(parts) > 1:
        return {"samples": nested(*parts)}
    return {"samples": parts if len(parts) > 1 else v}


def split(latent_or_samples, key="samples"):
    s = latent_or_samples[key] if isinstance(latent_or_samples, dict) else latent_or_samples
    if hasattr(s, "unbind") and not torch.is_tensor(s):
        return list(s.unbind())
    if isinstance(s, (list, tuple)):
        return list(s)
    return [s]


def deepcopy_latent(lat):
    return copy.deepcopy(lat)


def logged(caplog):
    """The pack's console lines since the last call, then cleared (what capsys.readouterr().out was for print)."""
    text = caplog.text
    caplog.clear()
    return text

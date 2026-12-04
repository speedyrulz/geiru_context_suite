"""Clown Chain: a copy of the Chain node from NikoDemon80's ComfyUI-H3-Motion-Context, renamed.

Original: https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context  (Copyright (C) 2026 NikoDemon80, GPL-3.0)

Why it's here: Motion Context and seitanism's ComfyUI-H3-Motion-Context-MultiRef register the same node
names, and MultiRef has no Chain node. A renamed copy lets the Clown nodes chain shots with either pack's
Load / Save Latent nodes.

Changes from the original (GPL-3.0 section 5a):
  - node renamed MiniMaxH3MotionContextChain -> H3ClownChain, shown as "Clown Chain"
  - HTTP routes moved from /h3_motion_context/... to /clown_chain/... so they never clash
  - path, slot and clear helpers and the same-origin check copied into this one file
The buttons themselves live in web/clown_chain.js (also a renamed copy).
"""
import gc
import os
import re
from functools import wraps
from urllib.parse import urlparse, urlsplit

import folder_paths

CATEGORY = "Clown Context Suite"


# ---------------------------------------------------------------- paths (from Motion Context nodes.py)
def _under_output(path):
    """Resolve `path` inside ComfyUI's output folder. None if it would escape."""
    root = os.path.realpath(folder_paths.get_output_directory())
    p = (path or "").strip().strip('"').strip("'") or "h3_context"
    resolved = os.path.realpath(p if os.path.isabs(p) else os.path.join(root, p))
    if resolved != root and not resolved.startswith(root + os.sep):
        return None
    return resolved


def _clip_slot_exists(latent_path, clip_index=1):
    """True if clip `clip_index` is saved (*_00001.safetensors style) in latent_path."""
    c = _under_output(latent_path)
    if not c:
        return False
    if os.path.isfile(c):
        return True
    if not os.path.isdir(c):
        return False
    idx = int(clip_index)
    if idx <= 0:
        return False
    endings = ("_%05d.safetensors" % idx, "_clip%03d.safetensors" % idx)
    return any(f.endswith(endings) for f in os.listdir(c))


def _latent_folder(path):
    c = _under_output(path)
    if not c:
        return None
    if os.path.isdir(c):
        return c
    if os.path.isfile(c):
        return os.path.dirname(c)
    return None


_CHAIN_SLOT_FILE = re.compile(r"(?:_\d{5}|_\d{5}_|_clip\d{3})\.safetensors(?:\.tmp)?$")


def _prefix_slots(prefix):
    """Where a Save node with this filename_prefix writes (the way ComfyUI's get_save_image_path splits it): its
    folder, and a pattern for its numbered slots. (None, None) if it would land outside the output folder."""
    p = os.path.normpath((prefix or "").strip().strip('"').strip("'"))
    sub, name = os.path.dirname(p), os.path.basename(p)
    if not name or name in (".", "..") or os.path.isabs(p):
        return None, None
    root = os.path.realpath(folder_paths.get_output_directory())
    folder = os.path.realpath(os.path.join(root, sub))
    if folder != root and not folder.startswith(root + os.sep):
        return None, None
    return folder, re.compile(re.escape(name) + r"(?:_\d{5}|_\d{5}_|_clip\d{3})\.safetensors(?:\.tmp)?$")


def _chain_slots(latent_path, prefix=None):
    """The numbered chain slots Clear latents would delete: the Save node's own (prefix given), else every numbered
    slot in the Load node's folder. (folder, [names])."""
    if prefix:
        folder, pattern = _prefix_slots(prefix)
        match = pattern.match if pattern else None
    else:
        folder, match = _latent_folder(latent_path), _CHAIN_SLOT_FILE.search
    if not folder or not os.path.isdir(folder):
        return None, []
    return folder, sorted(n for n in os.listdir(folder) if match(n) and os.path.isfile(os.path.join(folder, n)))


def _clear_clip_slots(latent_path, prefix=None):
    """Delete numbered chain slots (only the Save node's prefix, when given). Custom filenames are left alone."""
    folder, names = _chain_slots(latent_path, prefix)
    removed = 0
    for name in names:
        fp = os.path.join(folder, name)
        try:
            os.remove(fp)
        except OSError:
            gc.collect()
            os.remove(fp)
        removed += 1
    if removed:
        print(f"[Clown Chain] cleared {removed} chain slot(s) from {folder}")
    return removed


# ---------------------------------------------------------------- same-origin check (from Motion Context csrf_guard.py)
_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _origin_parts(value):
    raw = (value or "").strip()
    if not raw or raw.lower() == "null":
        return "", None
    parsed = urlparse(raw)
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return "", None
    try:
        port = parsed.port
    except ValueError:
        return "", None
    return hostname, port


def _host_parts(host_header):
    parsed = urlsplit("//" + (host_header or "").strip().lower())
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        return "", None
    return hostname, port


def _reject_csrf(request, web):
    if request.method not in _MUTATING:
        return None
    site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
    if site == "cross-site":
        return web.json_response({"error": "Cross-site request blocked."}, status=403)
    hh, hp = _host_parts(request.headers.get("Host") or "")
    if not hh:
        return web.json_response({"error": "Missing Host."}, status=403)
    oh, op = _origin_parts(request.headers.get("Origin") or "")
    if not oh:
        oh, op = _origin_parts(request.headers.get("Referer") or "")
        if not oh:
            return web.json_response({"error": "Missing Origin. Same-origin UI requests send it."}, status=403)
    # like ComfyUI's own check: a side without an explicit port is compared by hostname only. A reverse proxy often
    # forwards Host without the port (nginx's $host, RunPod, cloudflared), while the browser's Origin keeps it.
    if oh != hh or (op is not None and hp is not None and op != hp):
        return web.json_response({"error": "Origin does not match Host."}, status=403)
    return None


def same_origin(handler):
    """Wrap an aiohttp route handler that changes something: refuse cross-site requests, and ones whose Origin
    (or Referer) doesn't match Host. ComfyUI's own check only covers a server on a loopback address."""
    from aiohttp import web

    @wraps(handler)
    async def wrapped(request):
        blocked = _reject_csrf(request, web)
        if blocked is not None:
            return blocked
        return await handler(request)
    return wrapped


def register_routes():
    """POST /clown_chain/slot_exists and /clown_chain/clear_latents for the buttons."""
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(register_routes, "_done", False):
        return

    @server.routes.post("/clown_chain/slot_exists")
    @same_origin
    async def _slot_exists_route(request):
        data = await request.json()
        exists = _clip_slot_exists(data.get("latent_path") or "h3_context", int(data.get("clip_index") or 1))
        return web.json_response({"exists": exists})

    @server.routes.post("/clown_chain/clear_latents")
    @same_origin
    async def _clear_latents_route(request):
        data = await request.json()
        path, prefix = data.get("latent_path") or "h3_context", (data.get("prefix") or "").strip() or None
        if data.get("dry_run"):                     # what would go: for the browser's "are you sure?"
            folder, names = _chain_slots(path, prefix)
            root = os.path.realpath(folder_paths.get_output_directory())
            rel = os.path.relpath(folder, root).replace(os.sep, "/") if folder else ""
            return web.json_response({"count": len(names), "folder": "" if rel == "." else rel, "names": names[:5]})
        return web.json_response({"removed": _clear_clip_slots(path, prefix)})

    register_routes._done = True


class H3ClownChain:
    """Approve, Run/Re-roll, auto-chain, reset indices, or clear slots (renamed Motion Context Chain)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segments": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1,
                                     "tooltip": "How many clips Chain generates before it stops. 0 keeps going until you click Stop."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "noop"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ("Copy of NikoDemon80's H3 Motion Context Chain, renamed so it works with either Motion Context or "
                   "Motion Context MultiRef. Approve advances Load/Save and runs the next clip. Run/Re-roll queues the "
                   "current slot (use this instead of ComfyUI's Run). Chain is Approve on a loop; at Load 0 / Save 1 with "
                   "no clip 1 saved it generates clip 1 first. segments = clips before stopping (0 = until Stop). Reset sets "
                   "Load 0 / Save 1. Clear latents deletes the Save node's numbered slots, after asking. Load, Save and this node must sit in the "
                   "same canvas group.")

    def noop(self, segments=0):
        return ()


register_routes()

NODE_CLASS_MAPPINGS = {"H3ClownChain": H3ClownChain}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ClownChain": "Clown Chain"}

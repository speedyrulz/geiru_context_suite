"""Clown Chain (slot helpers, same-origin guard, routes) and Geiru Shot Counter."""
import os

import pytest
from aiohttp import web

from _harness import FakeRequest, call, load, route

chain = load("clown_chain")
nodes = load("nodes")


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x")


# ---------------------------------------------------------------- paths and slots

def test_under_output(out_dirs):
    out, _ = out_dirs
    root = os.path.realpath(out)
    assert chain._under_output("chain") == os.path.join(root, "chain")
    assert chain._under_output("") == os.path.join(root, "h3_context")
    assert chain._under_output("../x") is None
    assert chain._under_output("../output_evil") is None
    assert chain._under_output(os.path.join(root, "a")) == os.path.join(root, "a")


def test_clip_slot_exists(out_dirs):
    out, _ = out_dirs
    touch(str(out / "chain" / "clip_00001.safetensors"))
    touch(str(out / "chain" / "old_clip002.safetensors"))
    assert chain._clip_slot_exists("chain", 1)
    assert chain._clip_slot_exists("chain", 2)
    assert not chain._clip_slot_exists("chain", 3)
    assert not chain._clip_slot_exists("chain", 0)
    assert not chain._clip_slot_exists("missing", 1)
    assert not chain._clip_slot_exists("../x", 1)
    assert chain._clip_slot_exists("chain/clip_00001.safetensors", 9)


def test_clear_clip_slots(out_dirs):
    out, _ = out_dirs
    d = out / "chain"
    slots = ["clip_00001.safetensors", "clip_00002_.safetensors", "x_clip003.safetensors",
             "clip_00004.safetensors.tmp"]
    keep = ["keep_me.safetensors", "notes.txt", "clip_1.safetensors"]
    for f in slots + keep:
        touch(str(d / f))
    assert chain._clear_clip_slots("chain") == 4
    assert sorted(os.listdir(d)) == sorted(keep)
    touch(str(d / "clip_00009.safetensors"))
    assert chain._clear_clip_slots("chain/keep_me.safetensors") == 1     # a file: its folder
    assert chain._clear_clip_slots("missing") == 0
    assert chain._clear_clip_slots("../x") == 0


def test_clear_clip_slots_only_the_save_prefix(out_dirs):
    """B4: with the Save node's prefix, Clear latents leaves other prefixes in the same folder alone."""
    out, _ = out_dirs
    d = out / "chain"
    mine = ["clip_00001.safetensors", "clip_00002_.safetensors", "clip_clip003.safetensors",
            "clip_00004.safetensors.tmp"]
    others = ["take2_00001.safetensors", "clipper_00001.safetensors", "xclip_00001.safetensors", "clip_1.safetensors"]
    for f in mine + others:
        touch(str(d / f))
    assert chain._chain_slots("chain", "chain/clip") == (os.path.realpath(d), sorted(mine))
    assert chain._chain_slots("ignored", "chain/clip")[1] == sorted(mine)      # the prefix decides the folder
    assert chain._clear_clip_slots("chain", "chain/clip") == 4
    assert sorted(os.listdir(d)) == sorted(others)
    touch(str(out / "clip_00001.safetensors"))
    assert chain._chain_slots("chain", "clip") == (os.path.realpath(out), ["clip_00001.safetensors"])


@pytest.mark.parametrize("prefix", ["../x/clip", "../output_secret/clip", "/abs/clip", "chain/..", ""])
def test_prefix_slots_stay_in_output(out_dirs, prefix):
    out, _ = out_dirs
    touch(str(out.parent / "x" / "clip_00001.safetensors"))
    touch(str(out.parent / "output_secret" / "clip_00001.safetensors"))
    if prefix:
        assert chain._prefix_slots(prefix) == (None, None)
        assert chain._clear_clip_slots("chain", prefix) == 0
    assert os.path.exists(out.parent / "x" / "clip_00001.safetensors")


# ---------------------------------------------------------------- same-origin guard

def guard(method="POST", **headers):
    res = chain._reject_csrf(FakeRequest(method, headers={k.replace("_", "-"): v for k, v in headers.items()}), web)
    return None if res is None else (res.status, res.text)


def test_guard_allows():
    assert guard("GET") is None
    assert guard(Host="127.0.0.1:8188", Origin="http://127.0.0.1:8188") is None
    assert guard(Host="127.0.0.1:8188", Referer="http://127.0.0.1:8188/somewhere") is None
    assert guard(Host="Example.com", Origin="http://example.com") is None
    assert guard(Host="example.com:443", Origin="https://example.com") is None


@pytest.mark.parametrize("headers, msg", [
    (dict(Host="127.0.0.1:8188", Origin="http://127.0.0.1:8188", Sec_Fetch_Site="cross-site"), "Cross-site"),
    (dict(Origin="http://127.0.0.1:8188"), "Missing Host"),
    (dict(Host="127.0.0.1:8188"), "Missing Origin"),
    (dict(Host="127.0.0.1:8188", Origin="null"), "Missing Origin"),
    (dict(Host="127.0.0.1:8188", Origin="http://evil.example"), "does not match"),
    (dict(Host="localhost:8188", Origin="http://localhost:9999"), "does not match"),
])
def test_guard_blocks(headers, msg):
    status, text = guard(**headers)
    assert status == 403 and msg in text


@pytest.mark.parametrize("host, origin", [
    ("comfy.example.com", "https://comfy.example.com"),           # B1: a reverse proxy forwards Host without a port
    ("comfy.example.com", "https://comfy.example.com:8443"),
    ("comfy.example.com:8188", "https://comfy.example.com"),
    ("[::1]:8188", "http://[::1]:8188"),
])
def test_guard_port_only_compared_when_both_sides_have_one(host, origin):
    assert guard(Host=host, Origin=origin) is None


@pytest.mark.parametrize("headers, msg", [
    (dict(Host="comfy.example.com", Origin="https://evil.example.com"), "does not match"),
    (dict(Host="example.com:abc", Origin="http://example.com"), "Missing Host"),
    (dict(Host="example.com", Origin="http://example.com:99999"), "Missing Origin"),
])
def test_guard_blocks_bad_ports_and_other_hosts(headers, msg):
    status, text = guard(**headers)
    assert status == 403 and msg in text


def test_routes(out_dirs):
    out, _ = out_dirs
    touch(str(out / "chain" / "clip_00001.safetensors"))
    ok = {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:8188"}
    status, body = call(route("POST", "/clown_chain/slot_exists"),
                        FakeRequest("POST", headers=ok, body={"latent_path": "chain", "clip_index": 1}))
    assert (status, body) == (200, {"exists": True})
    status, body = call(route("POST", "/clown_chain/slot_exists"),
                        FakeRequest("POST", headers=ok, body={"latent_path": "chain", "clip_index": 2}))
    assert body == {"exists": False}
    status, _ = call(route("POST", "/clown_chain/clear_latents"),
                     FakeRequest("POST", headers={**ok, "Sec-Fetch-Site": "cross-site"}, body={"latent_path": "chain"}))
    assert status == 403 and os.path.exists(out / "chain" / "clip_00001.safetensors")
    status, body = call(route("POST", "/clown_chain/clear_latents"),
                        FakeRequest("POST", headers=ok, body={"latent_path": "chain"}))
    assert (status, body) == (200, {"removed": 1})


def test_clear_latents_route_dry_run_and_prefix(out_dirs):
    out, _ = out_dirs
    ok = {"Host": "127.0.0.1:8188", "Origin": "http://127.0.0.1:8188"}
    for f in ("clip_00001.safetensors", "clip_00002.safetensors", "take2_00001.safetensors"):
        touch(str(out / "chain" / f))
    post = route("POST", "/clown_chain/clear_latents")
    status, body = call(post, FakeRequest("POST", headers=ok, body={"latent_path": "chain", "prefix": "chain/clip",
                                                                     "dry_run": True}))
    assert (status, body) == (200, {"count": 2, "folder": "chain",
                                    "names": ["clip_00001.safetensors", "clip_00002.safetensors"]})
    assert len(os.listdir(out / "chain")) == 3
    status, body = call(post, FakeRequest("POST", headers=ok, body={"latent_path": "chain", "prefix": "chain/clip"}))
    assert (status, body) == (200, {"removed": 2})
    assert os.listdir(out / "chain") == ["take2_00001.safetensors"]
    status, body = call(post, FakeRequest("POST", headers=ok, body={"prefix": "clip", "dry_run": True}))
    assert body == {"count": 0, "folder": "", "names": []}


def test_chain_node():
    assert chain.H3ClownChain().noop(3) == ()
    assert chain.H3ClownChain.OUTPUT_NODE is True


# ---------------------------------------------------------------- Shot Counter

def counter(*args, **kw):
    return nodes.H3ClownShotCounter().count(*args, **kw)


def test_counter_defaults():
    """B5: the default follows the Save Latent (the bundled chains all do), with Save Latent's own prefix."""
    req = nodes.H3ClownShotCounter.INPUT_TYPES()["required"]
    modes, opts = req["shot_counter"]
    assert opts["default"] == "follow motion context" == modes[0]
    assert set(modes) == {"follow motion context", "fixed", "increment", "decrement", "increment after accept"}
    assert req["latent_prefix"][1]["default"] == "h3_context/clip"
    assert list(req) == ["shot_number", "shot_counter", "use_classic_counter", "latent_prefix"]   # saved by position


def test_classic_counter():
    res = counter(5, "fixed", True)
    assert res["result"] == (5, 4, True)
    assert res["ui"] == {"clown_shot": [5], "clown_classic": [True]}
    assert counter(1, "increment", True)["result"] == (1, 0, False)
    assert nodes.H3ClownShotCounter.IS_CHANGED(7, "fixed", True) == 7


def test_count_saved_latents(out_dirs):
    out, _ = out_dirs
    assert counter(1, "fixed", False, "run/clip")["result"] == (1, 0, False)      # folder doesn't exist yet
    touch(str(out / "run" / "clip_00001.safetensors"))
    touch(str(out / "run" / "clip_00003.safetensors"))
    touch(str(out / "run" / "other_00009.safetensors"))
    assert counter(1, "fixed", False, "run/clip")["result"] == (4, 3, True)
    assert nodes.H3ClownShotCounter.IS_CHANGED(1, "fixed", False, "run/clip") == 4


def test_auto_numbered_saves_are_not_counted(out_dirs, capsys):
    out, _ = out_dirs
    touch(str(out / "run" / "clip_00004_.safetensors"))
    assert nodes.H3ClownShotCounter._saved_shot("run/clip") == 0
    assert nodes.H3ClownShotCounter._auto_mode_only("run/clip")
    assert counter(1, "fixed", False, "run/clip")["result"][0] == 1
    assert "only auto-mode saves found" in capsys.readouterr().out


def test_counter_route(out_dirs):
    out, _ = out_dirs
    touch(str(out / "run" / "clip_00002.safetensors"))
    status, body = call(route("GET", "/clown/saved_shot"), FakeRequest("GET", query={"prefix": "run/clip"}))
    assert (status, body) == (200, {"last": 2, "next": 3})


def test_counter_outside_output(out_dirs):
    assert nodes.H3ClownShotCounter._saved_shot("../../somewhere/clip") == 0


def test_counter_sibling_folder_escape(out_dirs):
    """B8: startswith() without a separator let ../output_secret through, also from GET /clown/saved_shot."""
    out, _ = out_dirs
    touch(str(out.parent / "output_secret" / "x" / "clip_00007.safetensors"))
    assert nodes.H3ClownShotCounter._saved_shot("../output_secret/x/clip") == 0
    touch(str(out.parent / "output_secret" / "clip_00003_.safetensors"))
    assert not nodes.H3ClownShotCounter._auto_mode_only("../output_secret/clip")
    status, body = call(route("GET", "/clown/saved_shot"), FakeRequest("GET", query={"prefix": "../output_secret/x/clip"}))
    assert (status, body) == (200, {"last": 0, "next": 1})


@pytest.mark.parametrize("prefix", ["", ".", "  ", "run/.."])
def test_counter_prefix_naming_the_output_folder_itself(out_dirs, prefix):
    """A prefix that names the output folder itself would look for files in the folder above it."""
    out, _ = out_dirs
    touch(str(out.parent / "output_00004.safetensors"))
    assert nodes.H3ClownShotCounter._saved_shot(prefix) == 0


def test_counter_prefix_parts(out_dirs):
    out, _ = out_dirs
    root = os.path.realpath(out)
    assert nodes.H3ClownShotCounter._prefix_parts("run/clip") == (os.path.join(root, "run"), "clip")
    assert nodes.H3ClownShotCounter._prefix_parts("clip") == (root, "clip")
    assert nodes.H3ClownShotCounter._prefix_parts("../x/clip") is None

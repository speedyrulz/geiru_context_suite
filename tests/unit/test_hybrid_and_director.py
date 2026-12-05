"""Geiru Hybrid Windows helpers (fades, noise ramp, seeds, run fingerprint, crash protection) and Geiru Window
Director's run folder, previews and routes."""
import json
import math
import os
import types

import pytest
import torch

from _harness import FakeRequest, SERVER, call, load, make_patcher, route

hw = load("clown_hybrid_windows")
wd = load("window_director")
ba = load("geiru_balanced_attention")


# ---------------------------------------------------------------- blocks

def test_parse_blocks_and_ranges():
    mod = ba
    assert mod.parse_blocks(mod.LIGHTING_BLOCKS) == [31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 47]
    assert mod.parse_blocks("31,32,33") == [31, 32, 33]
    assert mod.parse_blocks(" 31 - 33 ,47;5 5") == [5, 31, 32, 33, 47]
    assert mod.parse_blocks("33-31") == [31, 32, 33]
    assert mod.parse_blocks("") == [] and mod.parse_blocks(None) == []
    with pytest.raises(ValueError, match=r"^\[Geiru Keystone Attention\] can't read 'x'"):
        mod.parse_blocks("1, x")
    with pytest.raises(ValueError, match=r"^\[Geiru Hybrid Windows: keystone attention\] can't read 'x'"):
        mod.parse_blocks("1, x", who=hw.KA_WHO)
    assert mod._ranges(mod.parse_blocks(mod.LIGHTING_BLOCKS)) == mod.LIGHTING_BLOCKS
    assert mod._ranges([]) == ""
    assert mod._ranges([4]) == "4"


def test_held_video_latents():
    mod = ba
    m = torch.ones(1, 1, 4, 2, 2)
    m[:, :, 1] = 0
    m[:, :, 2] = 0.3
    assert mod._held_video_latents(None, 4) is None
    assert mod._held_video_latents(m, 4)[:, 0, 0].tolist() == [False, True, True, False]
    assert mod._held_video_latents(m[:, :, :3], 4)[:, 0, 0].tolist() == [False, True, True, True]   # tacked-on back
    assert mod._held_video_latents(m, 6) is None
    assert mod._held_video_latents(torch.ones(1, 1, 4), 4) is None


# ---------------------------------------------------------------- fades and the context noise ramp

def test_fade_weight():
    assert hw._fade_weight(0, 1, "linear") == 0.0
    assert [hw._fade_weight(j, 5, "linear") for j in range(5)] == [1.0, 0.75, 0.5, 0.25, 0.0]
    assert [hw._fade_weight(j, 5, "ease") for j in range(5)] == [1.0, 0.5625, 0.25, 0.0625, 0.0]
    assert [hw._fade_weight(j, 7, "ethanfel") for j in range(7)] == [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]


def test_noise_ramp():
    mask = torch.zeros(1, 1, 20, 1, 1)
    out = hw._noise_ramp(mask, pinned=[0, 1, 2, 3, 4, 15, 16], new=list(range(5, 15)), strength=0.8, dim=2)
    assert out == [(0, 0.8), (1, 0.6), (2, 0.4), (3, 0.2)]
    assert mask[0, 0, :, 0, 0].tolist()[:6] == pytest.approx([0.8, 0.6, 0.4, 0.2, 0.0, 0.0])
    assert mask[0, 0, 15:, 0, 0].eq(0).all()                    # pinned after the join: untouched
    assert hw._noise_ramp(mask, [], [1], 1.0, 2) == []
    assert hw._noise_ramp(mask, [5, 6], [0, 1], 1.0, 2) == []   # nothing pinned before the new latents


def test_ratio_fn():
    ramp = [(0, 1.0), (1, 0.5)]
    shape = (1, 1, 4)
    calls = []

    def prev(sigma, mask, extra):
        calls.append(1)
        return mask

    fn = hw._ratio_fn(prev, ramp, 2, lambda m: [m.clone()], lambda p: p[0], shape)
    sigmas = torch.tensor([1.0, 0.5, 0.25, 0.0])
    out = fn(torch.tensor([0.5]), torch.ones(shape), {"sigmas": sigmas})
    assert out[0, 0].tolist() == [0.5, 0.25, 1.0, 1.0]           # x next / current sigma = 0.5
    assert fn(torch.tensor([0.25]), torch.ones(shape), {"sigmas": sigmas})[0, 0, :2].tolist() == [0.0, 0.0]
    assert torch.equal(fn(torch.tensor([0.5]), torch.ones(1, 1, 5), {"sigmas": sigmas}), torch.ones(1, 1, 5))
    assert torch.equal(fn(torch.tensor([0.5]), torch.ones(shape), {}), torch.ones(shape))
    assert len(calls) == 4


def test_pass_args():
    args = {"seed": 10, "model_options": {}}
    assert hw._pass_args(args, 0) is args
    assert hw._pass_args({"x": 1}, 3) == {"x": 1}
    second = hw._pass_args(args, 2)
    assert second["seed"] == 10 + 2 * 7919 and args["seed"] == 10
    assert hw._pass_args({"seed": 2 ** 63 - 1}, 1)["seed"] == (2 ** 63 - 1 + 7919) % 2 ** 63


def test_video_latent_t_and_ix():
    assert [hw._video_latent_t(f) for f in (5, 22, 39, 243)] == [2, 7, 12, 72]
    assert hw._ix(2, [3, 4]) == (slice(None), slice(None), [3, 4])


# ---------------------------------------------------------------- run fingerprint and crash protection

def _handler(**kw):
    h = dict(cond_sig=[["c", [1], 1.0, 1.0, [1.0]]], detail_swap=True, back_capstone=False, finished_handoff=False,
             context_noise=0.0, context_noise_fade="linear", keystone_step=0)
    h.update(kw)
    return types.SimpleNamespace(**h)


def test_cond_sig():
    import comfy.conds
    a = torch.arange(200, dtype=torch.float32).view(2, 100)
    conds = [[{"model_conds": {"c_crossattn": comfy.conds.CONDRegular(a)}}]]
    sig = hw._cond_sig(conds)
    assert sig[0][0] == "c_crossattn" and sig[0][1] == [2, 100]
    assert sig[0][2] == pytest.approx(float(a.sum()))
    assert len(sig[0][4]) == 64
    assert hw._cond_sig([[{"model_conds": {"c_crossattn": comfy.conds.CONDRegular(a + 1)}}]]) != sig
    assert hw._cond_sig(None) == [] and hw._cond_sig([[]]) == []


def test_run_id():
    shapes = [torch.Size([1, 24, 72, 4, 6]), torch.Size([1, 8, 2, 405])]
    sig = torch.linspace(1, 0, 9)
    rid = hw._run_id({"seed": 5}, shapes, sig, [[0, 1, 2]], 3, _handler())
    json.dumps(rid)                                              # stored as plain data
    assert rid == hw._run_id({"seed": 5}, shapes, sig.clone(), [[0, 1, 2]], 3, _handler())
    assert "keystone_step" not in rid
    assert hw._run_id({"seed": 5}, shapes, sig, [[0, 1, 2]], 3, _handler(keystone_step=2))["keystone_step"] == 2
    for changed in (hw._run_id({"seed": 6}, shapes, sig, [[0, 1, 2]], 3, _handler()),
                    hw._run_id({"seed": 5}, shapes, sig[1:], [[0, 1, 2]], 3, _handler()),
                    hw._run_id({"seed": 5}, shapes, sig, [[0, 1]], 3, _handler()),
                    hw._run_id({"seed": 5}, shapes, sig, [[0, 1, 2]], 3, _handler(context_noise=0.5))):
        assert changed != rid


def test_run_id_includes_the_inputs():
    """B11: a different held clip, noise mask, keystone image or keystone attention setting is a different run."""
    shapes = [torch.Size([1, 24, 72, 4, 6])]
    sig = torch.linspace(1, 0, 9)
    lat, mask = torch.randn(1, 24, 72, 4, 6, generator=torch.Generator().manual_seed(0)), torch.ones(1, 1, 72, 4, 6)
    detail = torch.randn(1, 24, 1, 4, 6)
    ka = {"keystone_attention": True, "balance": 20.0, "blocks": "0-5", "take_from": "context slice"}

    def rid(**kw):
        args = dict(latent=lat, mask=mask, h=_handler(detail_latent=detail, ka_settings=ka))
        args.update(kw)
        return hw._run_id({"seed": 5}, shapes, sig, [[0, 1, 2]], 3, args["h"], args["latent"], args["mask"])

    base = rid()
    json.dumps(base)
    assert rid(latent=lat.clone(), mask=mask.clone()) == base
    held = lat.clone()
    held[:, :, :7] += 0.5                                              # another clip held at the start
    m2 = mask.clone()
    m2[:, :, :7] = 0
    for changed in (rid(latent=held), rid(mask=m2), rid(mask=None),
                    rid(h=_handler(detail_latent=detail + 1, ka_settings=ka)),
                    rid(h=_handler(detail_latent=None, ka_settings=ka)),
                    rid(h=_handler(detail_latent=detail, ka_settings={**ka, "balance": 5.0}))):
        assert changed != base
    assert hw._tensor_sig(None) is None


class _Cancelled(Exception):
    pass


def _window_file(idx, value=1.0):
    return {"idx": [idx], "st": [torch.full((1, 2, len(idx), 1, 1), value)],
            "pins": [torch.full((1, 2, len(idx), 1, 1), -value)]}


def test_progress_for(out_dirs):
    """B11: with crash_protection off, a crashed run's progress is removed (nothing else would remove it)."""
    rid = {"seed": 1}
    path = hw._save_progress(rid, 0, _window_file([0, 1]), next_window=1, key_src=None, cap_src=None)
    assert hw._progress_for(types.SimpleNamespace(crash_protection=True), rid)["next_window"] == 1
    assert hw._progress_for(types.SimpleNamespace(crash_protection=True), {"seed": 2}) is None
    assert os.path.isfile(path)                                    # a different run: left for its own run to pick up
    assert hw._progress_for(types.SimpleNamespace(crash_protection=False), rid) is None
    assert os.listdir(hw._progress_dir()) == []
    assert hw._progress_for(types.SimpleNamespace(crash_protection=False), rid) is None   # nothing there: fine


def test_crash_progress_round_trip(out_dirs):
    """P1: one small file per window (only the latents it made) plus a manifest, put back in order."""
    out, _ = out_dirs
    rid = {"seed": 1}
    hw._save_progress(rid, 0, _window_file([0, 1, 2], 1.0), next_window=1, key_src=torch.ones(1), cap_src=None)
    path = hw._save_progress(rid, 1, _window_file([3, 4], 2.0), next_window=2, key_src=torch.ones(1), cap_src=None,
                             **{"pass": 3})
    folder = os.path.join(str(out), hw.PROGRESS_DIR, hw.PROGRESS_RUN)
    assert path == os.path.join(folder, "progress.pt")
    assert sorted(os.listdir(folder)) == ["progress.pt", "window_000.pt", "window_001.pt"]
    data = hw._load_progress(rid)
    assert data["next_window"] == 2 and data["pass"] == 3 and len(data["windows"]) == 2
    st, pins, done = [torch.zeros(1, 2, 6, 1, 1)], [torch.zeros(1, 2, 6, 1, 1)], [set()]
    hw._apply_progress(data, st, pins, done, [2])
    assert st[0][0, 0, :, 0, 0].tolist() == [1, 1, 1, 2, 2, 0]
    assert pins[0][0, 0, :, 0, 0].tolist() == [-1, -1, -1, -2, -2, 0]
    assert done == [{0, 1, 2, 3, 4}]
    assert hw._load_progress({"seed": 2}) is None
    os.remove(os.path.join(folder, "window_001.pt"))                # a window the manifest counts is gone
    assert hw._load_progress(rid) is None
    hw._clear_progress()
    assert os.listdir(folder) == []
    with open(os.path.join(folder, "progress.pt"), "wb") as f:
        f.write(b"not a torch file")
    assert hw._load_progress(rid) is None


def test_old_single_file_progress_is_removed(out_dirs):
    """1.1.x saved the whole video in one file; it can't be picked up, so it is removed rather than left behind."""
    legacy = os.path.join(hw._progress_root(), hw.LEGACY_FILE)
    os.makedirs(os.path.dirname(legacy), exist_ok=True)
    torch.save({"run_id": {"seed": 1}}, legacy)
    assert hw._progress_for(types.SimpleNamespace(crash_protection=True), {"seed": 1}) is None
    assert not os.path.exists(legacy)


# ---------------------------------------------------------------- Hybrid Windows: a whole run, crashed and picked up

import comfy.model_sampling  # noqa: E402


class _Flow(comfy.model_sampling.CONST):
    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        return sigma * noise + (1.0 - sigma) * latent_image


def _hybrid_run(seed=5, handoff=False, crop=False, crash_on=None, calls=None, protection=True):
    """Hybrid Windows on 12 video latents in 3 windows, 4 steps, switch_step 2, keystone and capstone on. The fake
    sampler's output depends on all of its inputs (noise, latent with its pins, mask, seed), so a resumed run only
    matches a whole one if every window's st and pins come back exactly. crash_on: the sampler call that fails
    (counting from 1)."""
    shapes = [torch.Size([1, 3, 12, 2, 2])]
    windows = [list(range(0, 6)), list(range(3, 9)), list(range(6, 12))]
    h = types.SimpleNamespace(switch_step=2, detail_swap=True, back_capstone=True, detail_latent=None,
                              crash_protection=protection, finished_handoff=handoff, context_noise=0.0,
                              context_noise_fade="linear", keystone_step=0, capstone_step=0, crop_windows=crop,
                              crop=None, system_ram=True, cond_sig=None, ka_settings=None, capstone=None)
    calls = [] if calls is None else calls

    def executor(guider, sig, args, cb, noise, latent, mask, disable):
        calls.append(len(sig) - 1)
        if crash_on is not None and len(calls) == crash_on:
            raise _Cancelled("out of memory")
        g = torch.Generator().manual_seed(int(args.get("seed", 0)) % (2 ** 31))
        # every position reads the whole window (the mean), so pinned overlap latents matter to the new ones
        out = (latent * 0.5 + noise * (0.25 + float(sig[-1])) + latent.mean(dim=2, keepdim=True)
               + mask * torch.randn(noise.shape, generator=g) + len(sig))
        cb(0, out * 0.9, out, 1)
        return out

    g = torch.Generator().manual_seed(seed)
    noise, latent = torch.randn(shapes[0], generator=g), torch.randn(shapes[0], generator=g)
    model = types.SimpleNamespace(model_sampling=_Flow(), latent_shapes=None)
    return hw._hybrid(executor, None, torch.linspace(1, 0, 5), {"seed": seed}, None, noise, latent, None, True, h,
                      model, shapes, False, [2], lambda t: [t], lambda parts: parts[0], windows)


@pytest.mark.parametrize("s, text", [(0, "0 s"), (41.4, "41 s"), (200, "3 min 20 s"), (3900, "1 h 05 min")])
def test_secs(s, text):
    assert hw._secs(s) == text


def test_eta():
    """F6: about how long the rest of a Hybrid Windows run takes. The blend runs every window at each step."""
    c = hw._Clock()
    assert c.per_step() is None and hw._eta(None, 8, 4, 2) == ""
    c.add(60, 6)                                    # window 1: warming up
    assert c.per_step() == 10
    c.add(20, 4)
    c.add(30, 6)
    assert c.per_step() == 5                        # window 1 left out
    assert hw._eta(5, 8, 12, 2) == " - about 1 min 40 s left (2 more windows, then the blend)"
    assert hw._eta(5, 4, 0, 1) == " - about 20 s left (1 more window)"
    assert hw._eta(5, 0, 12, 0) == " - about 1 min 00 s left for the blend"
    assert hw._eta(5, 0, 0, 0) == ""


@pytest.mark.parametrize("handoff", [False, True])
def test_hybrid_logs_each_window_and_what_is_left(out_dirs, caplog, monkeypatch, handoff):
    """F6: a console line after each window, with the time it took and about how long the rest takes."""
    ticks = iter(range(0, 10000, 10))               # every clock reading is 10 s later
    monkeypatch.setattr(hw.time, "monotonic", lambda: float(next(ticks)))
    _hybrid_run(handoff=handoff)
    lines = [r.getMessage() for r in caplog.records if " done in " in r.getMessage() or "blended over" in r.getMessage()]
    assert [ln.split(" done in")[0] for ln in lines if "window" in ln and "done in" in ln] == [
        f"[Geiru Hybrid Windows] hybrid: window {i} of 3" for i in (1, 2, 3)]
    assert "(2 more windows, then the blend)" in lines[0]
    assert "(1 more window, then the blend)" in lines[1]
    assert lines[2].endswith("left for the blend")
    assert "blended over all 3 windows (about " in lines[3]
    assert lines[-1].startswith("[Geiru Hybrid Windows] hybrid: done in ")


@pytest.mark.parametrize("handoff, crop", [(False, False), (True, False), (False, True), (True, True)])
def test_crashed_run_picks_up_where_it_stopped(out_dirs, handoff, crop):
    whole = _hybrid_run(handoff=handoff, crop=crop)
    folder = hw._progress_dir()
    assert os.listdir(folder) == []                                # a finished run leaves nothing behind

    calls = []
    third = 5 if handoff else 4                                     # the sampler call that makes window 3
    with pytest.raises(_Cancelled):
        _hybrid_run(handoff=handoff, crop=crop, crash_on=third, calls=calls)
    assert sorted(os.listdir(folder)) == ["progress.pt", "window_000.pt", "window_001.pt"]
    w2 = torch.load(os.path.join(folder, "window_001.pt"), weights_only=True)
    assert w2["idx"] == [[6, 7, 8]] and tuple(w2["st"][0].shape) == (1, 3, 3, 2, 2)   # only what window 2 made

    calls = []
    resumed = _hybrid_run(handoff=handoff, crop=crop, calls=calls)
    assert calls == [2, 2]                                         # window 3, then the blend: windows 1-2 not redone
    assert torch.equal(resumed, whole)
    assert os.listdir(folder) == []


def test_another_runs_windows_are_never_mixed_in(out_dirs):
    folder = hw._progress_dir()
    with pytest.raises(_Cancelled):
        _hybrid_run(seed=5, crash_on=4)                             # leaves windows 1 and 2 of seed 5
    with pytest.raises(_Cancelled):
        _hybrid_run(seed=6, crash_on=3)                             # seed 6 gets through window 1 only
    assert sorted(os.listdir(folder)) == ["progress.pt", "window_000.pt"]
    assert torch.equal(_hybrid_run(seed=6), _hybrid_run(seed=6))


def test_no_progress_saved_with_crash_protection_off(out_dirs):
    with pytest.raises(_Cancelled):
        _hybrid_run(crash_on=4, protection=False)
    assert not os.path.isdir(hw._progress_dir(make=False)) or os.listdir(hw._progress_dir()) == []


def test_with_room_retries_once_on_oom(monkeypatch):
    import comfy.model_management as mm
    tries = []

    def fn():
        tries.append(1)
        if len(tries) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    monkeypatch.setattr(mm, "free_memory", lambda *a, **k: [])
    assert hw._with_room(fn) == "ok" and len(tries) == 2
    with pytest.raises(KeyError):
        hw._with_room(lambda: {}["x"])


@pytest.mark.parametrize("length, overlap, expect", [
    (124, 39, []),
    (120, 39, ["context_length 120 isn't 17n + 5 (5, 22, 39, 56 ...), so 107 is used. Set it to 107 or 124."]),
    (124, 40, ["context_overlap 40 isn't 17n + 5 (5, 22, 39, 56 ...), so 39 is used. Set it to 39 or 56."]),
    (124, 124, ["context_overlap 124 leaves no new frames in a 124-frame window, so 107 is used. Make it smaller "
                "than context_length."]),
])
def test_window_sizes_that_arent_17n_plus_5(caplog, length, overlap, expect):
    """F7: said before the render, with the size that's used instead."""
    SERVER.sent.clear()
    lt = hw._video_latent_t(length)
    hw._check_window_frames(length, overlap, lt, min(hw._video_latent_t(overlap), lt - 5))
    assert [p["text"] for e, p in SERVER.sent if e == "geiru_context_suite.warning"] == expect
    assert [r.levelname for r in caplog.records if r.getMessage().startswith("[Geiru Hybrid Windows]")] == \
        ["WARNING"] * len(expect)
    assert [hw._frames_of_t(hw._video_latent_t(f)) for f in (5, 22, 39, 124, 141)] == [5, 22, 39, 124, 141]


def test_hybrid_windows_inputs():
    req = hw.H3ClownHybridWindows.INPUT_TYPES()["required"]
    assert "fuse_method" in req
    import comfy.context_windows as cw
    assert req["fuse_method"][1]["default"] == cw.ContextFuseMethods.PYRAMID


# ---------------------------------------------------------------- Window Director: run folder

@pytest.mark.parametrize("name, safe", [("take1", "take1"), ("take 1", "take_1"), ("../../etc", "etc"),
                                        ("..", "run"), ("", "run"), (None, "run"), ("a/b\\c", "a_b_c"),
                                        ("été", "été")])
def test_safe_name(name, safe):
    assert wd._safe_name(name) == safe


def test_run_dir_stays_in_output(out_dirs):
    out, _ = out_dirs
    d = wd._run_dir("../../escape")
    assert os.path.realpath(d).startswith(os.path.realpath(out) + os.sep)
    assert os.path.isdir(d)
    assert not os.path.exists(wd._run_dir("other", make=False))


def test_meta_round_trip(tmp_path):
    assert wd._read_meta(str(tmp_path)) is None
    wd._write_meta(str(tmp_path), {"total": 3})
    assert wd._read_meta(str(tmp_path)) == {"total": 3}
    (tmp_path / "run.json").write_text("{broken")
    assert wd._read_meta(str(tmp_path)) is None


def test_drop_from(tmp_path):
    names = ["window_001.pt", "window_002.pt", "window_002_thumb.png", "window_003_thumb.webp", "window_003.pt",
             "window_abc.pt", "run.json", "other.txt"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    wd._drop_from(str(tmp_path), 2)
    assert sorted(os.listdir(tmp_path)) == ["other.txt", "run.json", "window_001.pt", "window_abc.pt"]


def test_wipe(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "window_001.pt").write_bytes(b"x")
    wd._wipe(str(d))
    assert d.is_dir() and os.listdir(d) == []


def test_thumbs_and_status(out_dirs):
    d = wd._run_dir("take1")
    wd._save_thumb(d, 3, torch.randn(1, 24, 5, 4, 6))
    from PIL import Image
    png = Image.open(os.path.join(d, "window_003_thumb.png"))
    assert png.size == (256, round(256 * 4 / 6))
    webp = Image.open(os.path.join(d, "window_003_thumb.webp"))
    assert getattr(webp, "n_frames", 1) == 5
    assert list(wd._thumbs(d)) == ["3"]
    meta = {"total": 4, "approved": 2, "pending": 3, "sig": {"shapes": [[1, 24, 72, 4, 6]]}}
    st = wd._status(meta, "take1", "hi")
    assert st == {"run": "take1", "total": 4, "approved": 2, "pending": 3, "all_made": False, "blended": False,
                  "joined": False, "msg": "hi", "thumbs": wd._thumbs(d), "aspect": 1.5, "per_window": None,
                  "versions": {}}
    assert wd._status({"total": 2, "approved": 2}, "take1")["all_made"] is True
    assert wd._status(None, "new")["total"] == 0


def test_per_window_seconds():
    """F6: about how long a window takes, for the strip. Window 1 also runs on to the last step: left out once
    there are others."""
    assert wd._per_window({}) is None
    assert wd._per_window({"seconds": {"1": 90.0}}) == 90.0
    assert wd._per_window({"seconds": {"1": 90.0, "2": 40.0, "3": 44.0}}) == 42.0


def test_save_thumb_never_raises(tmp_path):
    wd._save_thumb(str(tmp_path), 1, None)
    wd._save_thumb(str(tmp_path), 1, torch.zeros(1, 24, 0, 4, 4))
    wd._save_thumb(str(tmp_path / "missing" / "dir"), 1, torch.zeros(1, 24, 2, 4, 4))
    assert os.listdir(tmp_path) == []


def test_send_status_event():
    wd._send({"run": "x"})
    assert SERVER.sent == [(wd.EVENT, {"run": "x"})]


# ---------------------------------------------------------------- Window Director: routes and node

def test_status_route(out_dirs):
    d = wd._run_dir("take1")
    wd._write_meta(d, {"total": 2, "approved": 1})
    status, body = call(route("GET", "/geiru_window_director/status"), FakeRequest("GET", query={"run": "take1"}))
    assert status == 200 and body["total"] == 2 and body["approved"] == 1
    status, body = call(route("GET", "/geiru_window_director/status"), FakeRequest("GET", query={"run": "nope"}))
    assert body["total"] == 0


def test_thumb_route(out_dirs):
    d = wd._run_dir("take1")
    wd._save_thumb(d, 1, torch.randn(1, 24, 2, 4, 4))
    get = route("GET", "/geiru_window_director/thumb")
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "0"}))[0] == 400
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "x"}))[0] == 400
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "1", "kind": "gif"}))[0] == 400
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "2"}))[0] == 404
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "1", "kind": "webp"}))[0] == 200


SAME_ORIGIN = {"Host": "192.168.1.20:8188", "Origin": "http://192.168.1.20:8188"}


def test_reset_route(out_dirs):
    d = wd._run_dir("take1")
    wd._write_meta(d, {"total": 2})
    post = route("POST", "/geiru_window_director/reset")
    status, body = call(post, FakeRequest("POST", headers=SAME_ORIGIN, body={"run": "take1"}))
    assert status == 200 and body["total"] == 0 and "run cleared" in body["msg"]
    assert not os.path.exists(d)
    status, body = call(post, FakeRequest("POST", headers=SAME_ORIGIN, body=ValueError("bad json")))
    assert status == 200 and body["run"] == "take1"
    status, body = call(post, FakeRequest("POST", headers=SAME_ORIGIN, body=["not", "a", "dict"]))
    assert status == 200 and body["run"] == "take1"


@pytest.mark.parametrize("headers", [
    {"Host": "192.168.1.20:8188", "Origin": "http://evil.example"},
    {"Host": "192.168.1.20:8188"},
    {**SAME_ORIGIN, "Sec-Fetch-Site": "cross-site"},
])
def test_reset_route_refuses_other_sites(out_dirs, headers):
    """B9: it deletes a folder, and ComfyUI's own origin check only covers a server on a loopback address."""
    d = wd._run_dir("take1")
    wd._write_meta(d, {"total": 2})
    status, _ = call(route("POST", "/geiru_window_director/reset"), FakeRequest("POST", headers=headers,
                                                                                body={"run": "take1"}))
    assert status == 403 and os.path.isdir(d)


def _branch(body, headers=SAME_ORIGIN):
    return call(route("POST", "/geiru_window_director/branch"), FakeRequest("POST", headers=headers, body=body))


def test_branch_copies_the_take_and_the_copy_goes_its_own_way(out_dirs):
    """F1: Branch copies a take to a new run name. The two then change separately."""
    d = wd._run_dir("take1")
    for _ in range(3):
        _direct("approve")
    files = sorted(os.listdir(d))
    status, body = _branch({"run": "take1", "to": "take1 b"})
    assert status == 200 and body["run"] == "take1_b" and body["total"] == 3 and body["pending"] == 3
    assert "copied from 'take1'" in body["msg"] and body["thumbs"].keys() == {"1", "2", "3"}
    b = wd._run_dir("take1_b", make=False)
    assert sorted(os.listdir(b)) == files
    for f in files:
        if f != "run.json":
            with open(os.path.join(d, f), "rb") as x, open(os.path.join(b, f), "rb") as y:
                assert x.read() == y.read()
            assert os.path.samefile(os.path.join(d, f), os.path.join(b, f))    # hard-linked: no extra space
    assert wd._read_meta(b)["branched_from"] == "take1"
    assert "branched_from" not in wd._read_meta(d)
    assert not [f for f in os.listdir(wd._base_dir()) if f.startswith(".")]

    # a rewind in the copy leaves the original take as it was
    before = {f: open(os.path.join(d, f), "rb").read() for f in files}
    wd.run_directed({"run_name": "take1_b", "action": "rewind", "window": 2, "new_seed": True}, *_take())
    assert _windows(b) == ["window_001.pt", "window_002.pt"]
    assert {f: open(os.path.join(d, f), "rb").read() for f in files} == before
    assert not os.path.samefile(os.path.join(d, "window_002.pt"), os.path.join(b, "window_002.pt"))


def test_branch_copies_where_the_disk_cant_link(out_dirs, monkeypatch):
    def no_links(src, dst):
        raise OSError("hard links not supported")
    monkeypatch.setattr(wd.os, "link", no_links)
    d = wd._run_dir("take1")
    _direct("approve")
    assert wd._branch("take1", "copy") == ("copy", False)
    b = wd._run_dir("copy", make=False)
    assert sorted(os.listdir(b)) == sorted(os.listdir(d))
    assert not os.path.samefile(os.path.join(d, "window_001.pt"), os.path.join(b, "window_001.pt"))


def test_branch_skips_a_save_in_progress(out_dirs):
    d = wd._run_dir("take1")
    _direct("approve")
    for f in ("window_002.pt.tmp", "run.json.tmp", "window_002_thumb.tmp.png"):
        open(os.path.join(d, f), "wb").close()
    wd._branch("take1", "copy")
    assert not [f for f in os.listdir(wd._run_dir("copy", make=False)) if "tmp" in f]


@pytest.mark.parametrize("body, error", [
    ({"run": "take1", "to": ""}, "give the copy a run name"),
    ({"run": "take1"}, "give the copy a run name"),
    (["not", "a", "dict"], "give the copy a run name"),
    ({"run": "take1", "to": "take1"}, "new run name"),
    ({"run": "nothing", "to": "x"}, "'nothing' has nothing saved"),
    ({"run": "take1", "to": "taken"}, "'taken' already exists"),
])
def test_branch_refuses(out_dirs, body, error):
    _direct("approve")
    wd._write_meta(wd._run_dir("taken"), {"total": 1})
    status, out = _branch(body)
    assert status == 400 and error in out["error"]
    assert sorted(os.listdir(wd._base_dir())) == ["take1", "taken"]


def test_branch_into_an_empty_folder(out_dirs):
    _direct("approve")
    os.makedirs(wd._run_dir("empty"), exist_ok=True)
    assert _branch({"run": "take1", "to": "empty"})[0] == 200
    assert _windows(wd._run_dir("empty", make=False)) == ["window_001.pt"]


def test_a_branch_cut_short_leaves_nothing(out_dirs, monkeypatch):
    _direct("approve")

    def full(src, dst):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(wd.os, "link", full)
    monkeypatch.setattr(wd.shutil, "copy2", full)
    status, out = _branch({"run": "take1", "to": "copy"})
    assert status == 400 and "No space left" in out["error"]
    assert sorted(os.listdir(wd._base_dir())) == ["take1"]


@pytest.mark.parametrize("headers", [{"Host": "192.168.1.20:8188", "Origin": "http://evil.example"},
                                     {"Host": "192.168.1.20:8188"}])
def test_branch_refuses_other_sites(out_dirs, headers):
    _direct("approve")
    assert _branch({"run": "take1", "to": "copy"}, headers)[0] == 403
    assert sorted(os.listdir(wd._base_dir())) == ["take1"]


def test_director_node_needs_hybrid_windows():
    with pytest.raises(RuntimeError, match="plug the model from Geiru Hybrid Windows"):
        wd.GeiruWindowDirector().patch(make_patcher())
    m = make_patcher()
    h = hw.ClownContextHandler.__new__(hw.ClownContextHandler)
    h.switch_step = 6
    m.model_options["context_handler"] = h
    (m2,) = wd.GeiruWindowDirector().patch(m, "take2", 3, True, False, False, "bogus", "rewind")
    assert m2.model_options["geiru_window_director"] == {
        "run_name": "take2", "window": 3, "new_seed": True, "action": "rewind", "preview": wd.PREVIEWS[0],
        "bypass_blend": False, "keep_late_steps": False, "versions_kept": 3}
    assert "geiru_window_director" not in m.model_options
    assert math.isnan(wd.GeiruWindowDirector.IS_CHANGED())
    # F3: blend_when_done is for the buttons only (an optional input, so saved workflows keep their values)
    assert wd.GeiruWindowDirector.INPUT_TYPES()["optional"]["blend_when_done"][1]["default"] is False
    (m3,) = wd.GeiruWindowDirector().patch(m, "take2", blend_when_done=True)
    assert "blend_when_done" not in m3.model_options["geiru_window_director"]


# ---------------------------------------------------------------- Window Director: a take, end to end

def _take(fail=False, marks=None, windows=None):
    """The pieces of a Hybrid Windows pass that run_directed uses: 9 video latents in 3 windows (or the windows
    given), switch_step at the last step (no finishing pass). Each render fills its window with the next value
    from marks."""
    windows = windows or [[0, 1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7, 8]]
    shapes = [torch.Size([1, 24, max(max(w) for w in windows) + 1, 2, 2])]
    marks = marks if marks is not None else iter(range(1, 100))

    def run_win(a, b, wi, st, slot, key):
        if fail:
            raise _Cancelled("interrupted")
        v = float(next(marks))
        return [torch.full_like(st[0], v)], None

    h = types.SimpleNamespace(finished_handoff=False, split_conds_to_windows=False, sound_first=False,
                              detail_swap=False, back_capstone=False, capstone=None, keystone_step=0,
                              capstone_step=0, context_noise=0.0, context_noise_fade="none")
    zeros = [torch.zeros(shapes[0])]
    api = dict(windows=windows, shapes=shapes, sigmas=torch.linspace(1, 0, 5), steps=4, k=4, h=h, detail=None,
               dims=[2], per_window=[[w] for w in windows], clean_parts=zeros, base_parts=zeros,
               pack=lambda parts: parts[0], unpack=lambda t: [t], run_win=run_win, one_window=None,
               keep=lambda *a: None, counter={"pass": 0}, extra_args={"seed": 1},
               ms=types.SimpleNamespace(noise_scaling=lambda s, n, lat: n * s + lat),
               latent_image=torch.zeros(shapes[0]), noise=torch.zeros(shapes[0]), ix=hw._ix,
               free_vram=lambda: None, model=None, dev="cpu", store="cpu", view_parts=None)
    state = dict(st=[torch.zeros(shapes[0])], pins=[torch.zeros(shapes[0])], done=[set()])
    return api, state


def _direct(action, fail=False, window=1):
    api, state = _take(fail)
    return wd.run_directed({"run_name": "take1", "action": action, "window": window, "new_seed": True}, api, state)


def _windows(d):
    return sorted(f for f in os.listdir(d) if f.endswith(".pt"))


def test_director_shows_each_step_and_keeps_window_times(out_dirs):
    """F6: each sampler step of a press goes to the strip, and each window's time is kept with the take."""
    api, state = _take()
    run_win = api["run_win"]

    def stepping(a, b, wi, st, slot, key):
        for _ in range(b - a):
            api["h"].step_hook()
        return run_win(a, b, wi, st, slot, key)
    api["run_win"] = stepping
    SERVER.sent.clear()
    wd.run_directed({"run_name": "take1", "action": "approve", "window": 1}, api, state)
    steps = [p for e, p in SERVER.sent if e == wd.PROGRESS_EVENT]
    assert [(p["window"], p["of"], p["step"], p["steps"]) for p in steps] == [(1, 3, i, 4) for i in (1, 2, 3, 4)]
    assert all(p["run"] == "take1" and p["elapsed"] >= 0 for p in steps)
    assert api["h"].step_hook is None
    meta = wd._read_meta(wd._run_dir("take1"))
    assert list(meta["seconds"]) == ["1"] and meta["seconds"]["1"] >= 0
    assert [p for e, p in SERVER.sent if e == wd.EVENT][-1]["per_window"] == meta["seconds"]["1"]


def test_director_take_approve_rewind(out_dirs):
    d = wd._run_dir("take1")
    for _ in range(3):
        _direct("approve")
    assert _windows(d) == ["window_001.pt", "window_002.pt", "window_003.pt"]
    assert {k: wd._read_meta(d)[k] for k in ("approved", "pending")} == {"approved": 2, "pending": 3}
    old3 = torch.load(os.path.join(d, "window_003.pt"), weights_only=True)
    assert old3["idx"] == [[7, 8]]

    _direct("rewind", window=2)                       # window 2 made again, window 3 built on the old one: gone
    assert _windows(d) == ["window_001.pt", "window_002.pt"]
    meta = wd._read_meta(d)
    assert (meta["approved"], meta["pending"], meta["rerolls"]) == (1, 2, {"2": 1})


@pytest.mark.parametrize("action,window", [("reroll", None), ("rewind", 1), ("rewind", 2)])
def test_director_cancelled_render_keeps_windows(out_dirs, action, window):
    """B3: a Re-roll or Rewind that's cancelled (or runs out of memory) mustn't delete the windows it would replace."""
    d = wd._run_dir("take1")
    for _ in range(3):
        _direct("approve")
    before = {f: os.path.getmtime(os.path.join(d, f)) for f in _windows(d)}
    meta = wd._read_meta(d)
    with pytest.raises(_Cancelled):
        _direct(action, fail=True, window=window)
    assert {f: os.path.getmtime(os.path.join(d, f)) for f in _windows(d)} == before
    assert wd._read_meta(d) == meta
    _direct("approve")                                # and the take carries on
    assert wd._read_meta(d)["approved"] == 3


# ---------------------------------------------------------------- Window Director: window files (P2)

def _win(n, value, late=None, preview=None):
    st = torch.full((1, 2, n, 1, 1), float(value))
    pins = st + 0.5
    save = {"idx": [list(range(n))], "st": [st], "pins": [pins],
            "preview": [pins.clone() if preview is None else preview], "pass": 7}
    if late is not None:
        save["late"] = late
    return save


def _restart():
    """What a ComfyUI restart does to the window cache."""
    wd._CACHE.clear()
    wd._CACHE_DIR[0] = None


def test_window_files_keep_late_steps_apart_and_previews_once(out_dirs):
    """P2 (a, b): later steps go in window_NNN_late.pt, which only Blend all reads; a preview that is the same as
    pins (the usual case) isn't stored a second time."""
    d = wd._run_dir("take1")
    late = {"5": [torch.full((1, 2, 3, 1, 1), 9.0)]}
    wd._write_window(d, 1, _win(3, 1.0, late=late))
    assert sorted(os.listdir(d)) == ["window_001.pt", "window_001_late.pt"]
    raw = torch.load(wd._win_path(d, 1), weights_only=True)
    assert "late" not in raw and raw["preview"][0].numel() == 0 and raw["preview_is_pins"] == [True]
    _restart()
    w = wd._read_window(d, 1)
    assert torch.equal(w["preview"][0], w["pins"][0]) and "late" not in w
    assert torch.equal(wd._read_late(d, 1, w)["5"][0], late["5"][0])

    wd._write_window(d, 1, _win(3, 2.0, preview=torch.zeros(1, 2, 3, 1, 1)))    # a re-roll without later steps
    assert os.listdir(d) == ["window_001.pt"]
    raw = torch.load(wd._win_path(d, 1), weights_only=True)
    assert "preview_is_pins" not in raw and raw["preview"][0].eq(0).all()     # a different preview is kept
    _restart()
    w = wd._read_window(d, 1)
    assert w["st"][0].eq(2).all() and w["preview"][0].eq(0).all() and wd._read_late(d, 1, w) is None


def test_a_late_file_from_another_save_is_ignored(out_dirs):
    d = wd._run_dir("take1")
    wd._write_window(d, 1, _win(3, 1.0, late={"5": [torch.ones(1, 2, 3, 1, 1)]}))
    torch.save({"tag": "another save", "late": {"5": [torch.zeros(1)]}}, wd._late_path(d, 1))
    assert wd._read_late(d, 1, wd._read_window(d, 1)) is None


def test_windows_saved_before_1_2_still_load(out_dirs):
    d = wd._run_dir("take1")
    old = _win(3, 1.0, late={"5": [torch.full((1, 2, 3, 1, 1), 9.0)]}, preview=torch.full((1, 2, 3, 1, 1), 4.0))
    torch.save(old, wd._win_path(d, 1))
    w = wd._read_window(d, 1)
    assert "late" not in w and w["late_inline"] and w["preview"][0].eq(4).all()    # later steps not kept in RAM
    assert wd._read_late(d, 1, w)["5"][0].eq(9).all()


def test_each_window_file_is_read_once(out_dirs, monkeypatch):
    """P2 (c): the take's windows stay in RAM while their files stay the same."""
    d = wd._run_dir("take1")
    for t in (1, 2):
        wd._write_window(d, t, _win(3, t))
    _restart()
    reads, real = [], torch.load
    monkeypatch.setattr(torch, "load", lambda p, *a, **k: reads.append(os.path.basename(p)) or real(p, *a, **k))
    for _ in range(3):
        wd._read_window(d, 1)
        wd._read_window(d, 2)
    assert reads == ["window_001.pt", "window_002.pt"]

    p = wd._win_path(d, 2)
    torch.save(_win(3, 5.0), p)                                    # changed by something else: read again
    stamp = os.stat(p).st_mtime_ns + 10 ** 9
    os.utime(p, ns=(stamp, stamp))
    assert wd._read_window(d, 2)["st"][0].eq(5).all() and reads[-1] == "window_002.pt"

    wd._drop_from(d, 2)
    with pytest.raises(FileNotFoundError):
        wd._read_window(d, 2)
    other = wd._run_dir("take2")
    wd._write_window(other, 1, _win(3, 1.0))
    assert list(wd._CACHE) == [wd._win_path(other, 1)]          # one take in RAM at a time


def test_director_presses_only_read_new_windows(out_dirs, monkeypatch):
    for _ in range(3):
        _direct("approve")
    reads, real = [], torch.load
    monkeypatch.setattr(torch, "load", lambda p, *a, **k: reads.append(os.path.basename(p)) or real(p, *a, **k))
    _direct("approve")                                              # puts windows 1-3 back: all in RAM already
    assert reads == []
    _restart()
    _direct("approve")
    assert reads == ["window_001.pt", "window_002.pt", "window_003.pt"]


@pytest.mark.parametrize("fmt", ["1.2", "1.1"])
def test_blend_all_from_a_later_step(out_dirs, fmt):
    """keep_late_steps: Blend all at a higher switch_step starts each window from its saved step, read from
    window_NNN_late.pt, or from inside the window file for a take saved before 1.2.0."""
    api, state = _take()
    d = wd._run_dir("take1")
    sig = {"shapes": [list(map(int, s)) for s in api["shapes"]], "windows": api["windows"],
           "sigmas": [round(float(x), 5) for x in api["sigmas"]], "handoff": False, "split": False,
           "sound_first": False}
    wd._write_meta(d, {"sig": sig, "k": 2, "total": 3, "approved": 3, "pending": 0, "rerolls": {}, "blended": False})
    for t, own in enumerate([[0, 1, 2, 3, 4], [5, 6], [7, 8]], 1):    # made at switch_step 2, step 3 kept
        full = torch.ones(1, 24, len(own), 2, 2)
        save = {"idx": [own], "st": [full], "pins": [full], "preview": [full], "pass": t,
                "late": {"3": [full * 10 * t]}}
        if t == 1:
            save["key"] = save["cap"] = torch.zeros(1, 24, 1, 2, 2)
        if fmt == "1.2":
            wd._write_window(d, t, save)
        else:
            torch.save(save, wd._win_path(d, t))
    _restart()
    api.update(k=3, executor=lambda guider, sig, args, cb, noise, latent, mask, disable: noise.clone(), guider=None,
               pass_args=hw._pass_args, progress=lambda: None, disable_pbar=True, nscale=1.0, denoise_mask=None,
               handoff=False)
    out = wd.run_directed({"run_name": "take1", "action": "blend", "window": 1, "new_seed": False}, api, state)
    sk = float(api["sigmas"][3])                    # the blend's starting noise: st / sigma (the latent is all 0)
    assert torch.allclose(out[0, 0, :, 0, 0], torch.tensor([10.0] * 5 + [20.0] * 2 + [30.0] * 2) / sk)
    assert wd._read_meta(d)["blended"] is True


# ---------------------------------------------------------------- Window Director: earlier versions (F2)

WIDE = [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [6, 7, 8, 9, 10]]     # window 2 has a frame of its own (5)


def _press(action, value, window=1, keep=2, run="take1", fail=False, windows=None):
    """One button press on a 3-window take; the window it makes is filled with `value`."""
    api, state = _take(fail=fail, marks=iter([value] * 4), windows=windows)
    return wd.run_directed({"run_name": run, "action": action, "window": window, "new_seed": True,
                            "versions_kept": keep}, api, state)


def _value(folder, t):
    return float(wd._read_window(folder, t)["preview"][0].flatten()[0])


def _version_value(folder, t, v):
    w = torch.load(os.path.join(wd._versions_dir(folder, t), f"v{v}", f"window_{t:03d}.pt"), weights_only=True)
    return float(w["preview"][0].flatten()[0])


def _restore(t, v, run="take1", headers=SAME_ORIGIN):
    return call(route("POST", "/geiru_window_director/restore"),
                FakeRequest("POST", headers=headers, body={"run": run, "t": t, "v": v}))


def test_rerolls_keep_the_newest_earlier_versions(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1)
    for value in (2, 3, 4):
        _press("reroll", value)
    assert _value(d, 1) == 4
    assert [v for v, _ in wd._list_versions(d, 1)] == [2, 3]          # versions_kept 2: version 1 is gone
    assert [_version_value(d, 1, v) for v in (2, 3)] == [2, 3]
    assert sorted(os.listdir(os.path.join(wd._versions_dir(d, 1), "v3"))) == [
        "info.json", "window_001.pt", "window_001_thumb.png", "window_001_thumb.webp"]
    info = wd._list_versions(d, 1)[-1][1]
    assert info["why"] == "re-roll" and info["settings"]["reroll"] == 2 and info["handoff"]
    status = wd._status(wd._read_meta(d), "take1")
    assert [(r["v"], r["why"], r["reroll"], r["keeps_later"]) for r in status["versions"]["1"]] == [
        (3, "re-roll", 2, False), (2, "re-roll", 1, False)]


def test_no_versions_kept_with_versions_kept_0(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1, keep=0)
    _press("reroll", 2, keep=0)
    assert not os.path.exists(os.path.join(d, wd.VERSIONS))
    assert wd._status(wd._read_meta(d), "take1")["versions"] == {}


def test_a_cancelled_reroll_keeps_no_version(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1)
    with pytest.raises(_Cancelled):
        _press("reroll", 2, fail=True)
    assert wd._list_versions(d, 1) == [] and _value(d, 1) == 1


def test_restore_a_reroll_and_undo_it(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1)
    _press("reroll", 2)
    status, body = _restore(1, 1)
    assert status == 200 and body["msg"] == "window 1: version 1 put back"
    assert _value(d, 1) == 1 and body["pending"] == 1
    assert [(r["v"], r["why"]) for r in body["versions"]["1"]] == [(2, "restore")]
    assert SERVER.sent[-1] == (wd.EVENT, body)                         # other tabs on the take see it too
    assert _restore(1, 2)[0] == 200 and _value(d, 1) == 2              # and back again
    assert wd._read_meta(d)["window_settings"]["1"]["reroll"] == 1


def test_restore_drops_the_windows_made_on_the_other_version(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1)
    _press("reroll", 2)                     # window 1, version 1 = the first try
    _press("approve", 3)
    _press("approve", 4)                    # windows 2 and 3 are made on the second try of window 1
    status, body = _restore(1, 1)
    assert status == 200 and "windows 2-3 were made on the other one and are dropped" in body["msg"]
    assert _windows(d) == ["window_001.pt"] and (body["approved"], body["pending"]) == (0, 1)
    assert _value(d, 1) == 1


def test_restore_after_replace_keeps_the_later_windows(out_dirs):
    """Replace keeps the frames a window hands to the next one, so its earlier version fits the later windows."""
    d = wd._run_dir("take1")
    for value in (1, 2, 3, 3):
        _press("approve", value, windows=WIDE)            # the 4th press: every window made
    _press("replace", 7, window=2, windows=WIDE)
    meta = wd._read_meta(d)
    rows = wd._status(meta, "take1")["versions"]["2"]
    assert [(r["v"], r["why"], r["keeps_later"]) for r in rows] == [(1, "replace", True)]
    status, body = _restore(2, 1)
    assert status == 200 and "it hands windows 3-3 the same frames, so they're kept" in body["msg"]
    assert _windows(d) == ["window_001.pt", "window_002.pt", "window_003.pt"]
    assert (body["approved"], body["pending"]) == (3, 0) and _value(d, 2) == 2


def test_restore_of_a_blended_take_asks_for_the_blend_again(out_dirs):
    d = wd._run_dir("take1")
    for value in (1, 2, 3, 3):
        _press("approve", value, windows=WIDE)
    _press("replace", 7, window=2, windows=WIDE)
    meta = wd._read_meta(d)
    meta["blended"] = True
    wd._write_meta(d, meta)
    status, body = _restore(2, 1)
    assert body["msg"].endswith("- Blend all again") and body["blended"] is False


def test_rewind_drops_the_later_windows_versions(out_dirs):
    d = wd._run_dir("take1")
    _press("approve", 1)
    _press("approve", 2)
    _press("reroll", 3)                     # window 2 now has an earlier version
    _press("rewind", 4, window=1)           # window 1 made again: window 2 and its versions go
    assert _windows(d) == ["window_001.pt"]
    assert sorted(os.listdir(os.path.join(d, wd.VERSIONS))) == ["window_001"]


@pytest.mark.parametrize("body, error", [
    ({"run": "take1", "t": 1}, "say which window"),
    ({"run": "take1", "t": "x", "v": 1}, "say which window"),
    ({"run": "take1", "t": 1, "v": 9}, "window 1 has no earlier version 9"),
    ({"run": "take1", "t": 3, "v": 1}, "window 3 of 'take1' isn't made"),
    ({"run": "nope", "t": 1, "v": 1}, "window 1 of 'nope' isn't made"),
])
def test_restore_refuses(out_dirs, body, error):
    _press("approve", 1)
    _press("reroll", 2)
    status, out = call(route("POST", "/geiru_window_director/restore"),
                       FakeRequest("POST", headers=SAME_ORIGIN, body=body))
    assert status == 400 and error in out["error"]
    assert _value(wd._run_dir("take1"), 1) == 2


def test_restore_refuses_other_sites(out_dirs):
    _press("approve", 1)
    _press("reroll", 2)
    assert _restore(1, 1, headers={"Host": "192.168.1.20:8188", "Origin": "http://evil.example"})[0] == 403
    assert _value(wd._run_dir("take1"), 1) == 2


def test_version_previews_are_served(out_dirs):
    _press("approve", 1)
    _press("reroll", 2)
    get = route("GET", "/geiru_window_director/thumb")
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "1", "ver": "1", "kind": "webp"}))[0] == 200
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "1", "ver": "2"}))[0] == 404
    assert call(get, FakeRequest("GET", query={"run": "take1", "t": "1", "ver": "../x"}))[0] == 400


def test_branch_takes_the_versions_along(out_dirs):
    _press("approve", 1)
    _press("reroll", 2)
    wd._branch("take1", "copy")
    b = wd._run_dir("copy", make=False)
    assert [v for v, _ in wd._list_versions(b, 1)] == [1]
    assert _restore(1, 1, run="copy")[0] == 200 and _value(b, 1) == 1
    assert _value(wd._run_dir("take1"), 1) == 2                       # the original take is as it was


# ---------------------------------------------------------------- F4: the take manager

def _takes():
    status, body = call(route("GET", "/geiru_window_director/takes"), FakeRequest("GET"))
    assert status == 200
    return {t["run"]: t for t in body["takes"]}, body


def _delete(run, headers=SAME_ORIGIN):
    return call(route("POST", "/geiru_window_director/delete"), FakeRequest("POST", headers=headers, body={"run": run}))


def _size(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def test_takes_lists_each_take_with_its_size_and_last_change(out_dirs):
    """F4: every take, newest change first, with how far it got and its size on disk."""
    assert _takes()[1] == {"takes": [], "size": 0}                    # no folder yet
    d = wd._run_dir("take1")
    for _ in range(2):
        _direct("approve")
    os.utime(d, (1, 1))
    for r, _, fs in os.walk(d):
        for f in fs:
            os.utime(os.path.join(r, f), (1_700_000_000, 1_700_000_000))
    e = wd._run_dir("empty")                                # a folder with nothing in it yet
    os.makedirs(os.path.join(wd._base_dir(), ".take2.branch-00ff"))    # a copy still being made
    with open(os.path.join(wd._base_dir(), "notes.txt"), "w") as f:
        f.write("not a take")
    takes, body = _takes()
    assert list(takes) == ["empty", "take1"]                # newest change first
    t = takes["take1"]
    assert (t["total"], t["made"], t["approved"], t["blended"], t["branched_from"]) == (3, 2, 1, False, None)
    assert t["size"] == t["frees"] == _size(d) > 0 and t["changed"] == 1_700_000_000
    assert takes["empty"]["size"] == 0 and takes["empty"]["made"] == 0 and takes["empty"]["changed"] >= int(os.path.getmtime(e))
    assert body["size"] == _size(d)


def test_takes_count_files_shared_with_a_branch_once(out_dirs):
    """F4: a branch shares its files with the take it came from: deleting either frees only what's its own."""
    d = wd._run_dir("take1")
    for _ in range(3):
        _direct("approve")
    assert _branch({"run": "take1", "to": "take1_b"})[0] == 200
    b = wd._run_dir("take1_b", make=False)
    wd.run_directed({"run_name": "take1_b", "action": "reroll", "window": 3, "new_seed": True}, *_take())
    takes, body = _takes()
    shared = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)
                 if os.path.isfile(os.path.join(b, f)) and os.path.samefile(os.path.join(d, f), os.path.join(b, f)))
    assert shared > 0
    assert takes["take1"]["size"] == _size(d) and takes["take1"]["frees"] == _size(d) - shared
    assert takes["take1_b"]["branched_from"] == "take1" and takes["take1_b"]["frees"] == _size(b) - shared
    assert body["size"] == _size(d) + _size(b) - shared


def test_delete_a_take(out_dirs):
    """F4: Delete removes the take's folder and says what it gave back; the other takes stay."""
    for _ in range(2):
        _direct("approve")
    d = wd._run_dir("take1", make=False)
    wd._write_meta(wd._run_dir("take2"), {"total": 4, "approved": 4, "blended": True})
    size = _size(d)
    status, body = _delete("take1")
    assert status == 200 and body["deleted"] == "take1" and body["freed"] == size
    assert [t["run"] for t in body["takes"]] == ["take2"] and body["takes"][0]["blended"]
    assert not os.path.exists(d) and os.listdir(wd._base_dir()) == ["take2"]     # nothing left behind


@pytest.mark.parametrize("body,error", [
    ({"run": "take9"}, "there's no take 'take9'"),
    ({"run": "../take1"}, "there's no take '../take1'"),
    ({"run": ".take1.branch-00ff"}, "there's no take"),
    ({"run": ""}, "say which take"),
    ({}, "say which take"),
    (["take1"], "say which take"),
])
def test_delete_refuses(out_dirs, body, error):
    wd._write_meta(wd._run_dir("take1"), {"total": 2})
    os.makedirs(os.path.join(wd._base_dir(), ".take1.branch-00ff"))
    status, out = call(route("POST", "/geiru_window_director/delete"),
                       FakeRequest("POST", headers=SAME_ORIGIN, body=body))
    assert status == 400 and error in out["error"]
    assert os.path.isdir(wd._run_dir("take1", make=False))


@pytest.mark.parametrize("headers", [
    {"Host": "192.168.1.20:8188", "Origin": "http://evil.example"},
    {"Host": "192.168.1.20:8188"},
])
def test_delete_refuses_other_sites(out_dirs, headers):
    wd._write_meta(wd._run_dir("take1"), {"total": 2})
    assert _delete("take1", headers)[0] == 403
    assert os.path.isdir(wd._run_dir("take1", make=False))

"""Geiru Keystone (graft, restore, tack-on), Geiru Late Lock (mask function) and Geiru Context Noise (ramp)."""
import sys
import types

import pytest
import torch

from _harness import av_latent, load, logged, make_patcher, split, wrappers_of

nodes = load("nodes")
kf = load("clown_keyframe")
noise = load("clown_context_noise")
io = load("geiru_latent_io")

import comfy.patcher_extension as pe  # noqa: E402
import comfy.utils  # noqa: E402

T, A = 72, 405
PREV, SRC = 1000.0, 5000.0
OUTER = pe.WrappersMP.OUTER_SAMPLE


def context_output(shot_number=2):
    """This shot after Geiru Context (39 / drop_last 17): latents 0..6 held."""
    return nodes.H3ClownContextExperimental().anchor(
        av_latent(T, A), 39, 17, 0, True, 1, 0, 0, degradation_protection=True, shot_number=shot_number,
        previous_shot=av_latent(T, A, video_offset=PREV, audio_offset=PREV))[0]


def source_clip():
    return av_latent(T, A, video_offset=SRC, audio_offset=SRC)


def graft(latent, placement="keystone front", model="new", **kw):
    if model == "new":
        model = make_patcher()
    args = dict(enabled=True, keyframe=source_clip(), shot_number=2, placement=placement, model=model, source_clip=1,
                latent_folder="")
    args.update(kw)
    return kf.H3ClownKeyframe().graft(latent, **args)


def v0(lat):
    return split(lat)[0][0, 0, :, 0, 0]


# ---------------------------------------------------------------- Keystone graft

def test_keystone_front():
    lat = context_output()
    out, m = graft(lat)
    assert v0(out)[0].item() == SRC                         # source clip latent 0
    assert v0(out)[1].item() == PREV + 61                   # the rest of the held context is untouched
    vm = split(out, "noise_mask")[0]
    assert vm[:, :, 0].eq(0).all()
    assert out["clown_keyframe_slots"] == [0]
    assert "clown_keyframe_back" not in out
    orig = out["clown_keyframe_originals"]
    assert list(orig) == [0] and orig[0].flatten()[0].item() == PREV + 60
    assert len(wrappers_of(m, OUTER, "clown_keystone_restore")) == 1
    assert "model_function_wrapper" not in m.model_options


@pytest.mark.parametrize("placement, front, back", [
    ("keystone front + back", 0, 0),
    ("capstone front + back", 70, 70),
    ("keystone front + capstone back", 0, 70),
])
def test_keystone_back_placements(placement, front, back):
    out, m = graft(context_output(), placement)
    assert v0(out)[0].item() == SRC + front
    assert out["clown_keyframe_back"].shape == (1, 24, 1, 4, 6)
    assert out["clown_keyframe_back"].flatten()[0].item() == SRC + back
    w = m.model_options["model_function_wrapper"]
    assert w._clown_back is True
    assert split(out)[0].shape[2] == T                       # the back latent is never written into the shot


def test_keystone_no_back_when_anchoring_holds_the_end(caplog):
    lat = dict(context_output(), geiru_anchored=True)
    out, m = graft(lat, "keystone front + back")
    assert "clown_keyframe_back" not in out
    assert "model_function_wrapper" not in m.model_options
    assert "Geiru Anchoring holds the end" in logged(caplog)


def test_keystone_without_context_has_nothing_to_restore():
    out, m = graft(av_latent(T, A))
    assert "clown_keyframe_originals" not in out
    assert wrappers_of(m, OUTER, "clown_keystone_restore") == []


def test_keystone_without_model():
    out, m = graft(context_output(), "keystone front + back", model=None)
    assert m is None and out["clown_keyframe_slots"] == [0]


@pytest.mark.parametrize("kw", [dict(enabled=False), dict(shot_number=1), dict(keyframe=None)])
def test_keystone_passes_through(kw):
    lat = context_output()
    model = make_patcher()
    out, m = graft(lat, model=model, **kw)
    assert out is lat and m is model


def test_keystone_follows_protection_switch():
    lat = dict(context_output(), geiru_protection=False)
    out, _ = graft(lat)
    assert out is lat


def test_keystone_lazy_status():
    n = kf.H3ClownKeyframe()
    assert n.check_lazy_status(enabled=False) == []
    assert n.check_lazy_status(shot_number=1, source_clip=1) == []
    assert n.check_lazy_status(shot_number=2, source_clip=1, latent_folder="chain") == []
    assert n.check_lazy_status(shot_number=2, source_clip=1) == ["keyframe"]


def test_keystone_loads_source_clip_from_folder(out_dirs, monkeypatch):
    monkeypatch.setitem(sys.modules, "nodes", types.ModuleType("nodes"))     # no Motion Context installed
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {}
    io.GeiruSaveLatent().save(source_clip(), "chain/clip", clip_index=1)
    out, _ = graft(context_output(), keyframe=None, latent_folder="chain")
    assert v0(out)[0].item() == SRC


def test_keystone_prefers_motion_context_loader(monkeypatch):
    calls = []

    class MCLoad:
        FUNCTION = "load_it"

        def load_it(self, latent_path, clip_index):
            calls.append((latent_path, clip_index))
            return (source_clip(), clip_index, clip_index + 1)

    fake = types.ModuleType("nodes")
    fake.NODE_CLASS_MAPPINGS = {"MiniMaxH3MotionContextLoadLatent": MCLoad}
    monkeypatch.setitem(sys.modules, "nodes", fake)
    out, _ = graft(context_output(), keyframe=None, latent_folder=" chain ", source_clip=1, shot_number=3)
    assert calls == [("chain", 1)]
    assert v0(out)[0].item() == SRC


# ---------------------------------------------------------------- restore wrapper (OUTER_SAMPLE)

def test_restore_wrapper_puts_originals_back():
    v, a = split(av_latent(T, A))
    x, shapes = comfy.utils.pack_latents([v, a])
    original = torch.full((1, 24, 1, 4, 6), 7.0)
    w = kf._restore_wrapper({0: original, 3: original * 2}, "Geiru test")
    out = w(lambda *args, **kwargs: x.clone(), latent_shapes=shapes)
    ov, oa = comfy.utils.unpack_latents(out, shapes)
    assert ov[0, 0, :5, 0, 0].tolist() == [7.0, 1.0, 2.0, 14.0, 4.0]
    assert torch.equal(oa, a)


def test_restore_wrapper_single_stream_and_mismatch():
    v = av_latent(T)["samples"]
    w = kf._restore_wrapper({0: torch.full((1, 24, 1, 4, 6), 7.0), 1: torch.zeros(1, 24, 1, 8, 8)}, "Geiru test")
    out = w(lambda *args, **kwargs: v.clone())
    assert out[0, 0, :2, 0, 0].tolist() == [7.0, 1.0]       # the wrong-sized original is skipped


def test_restore_wrapper_never_loses_the_render():
    w = kf._restore_wrapper({0: torch.zeros(1)}, "Geiru test")
    sentinel = object()
    assert w(lambda *a, **k: sentinel, latent_shapes=[(1,), (1,)]) is sentinel


# ---------------------------------------------------------------- tack-on (model_function_wrapper)

def _tack_call(wrapper, step, sigmas, window=None, with_mask=True):
    v, a = split(av_latent(T, A))
    x, shapes = comfy.utils.pack_latents([v, a])
    seen = {}

    def apply_model(xx, t, **c):
        seen["x"], seen["c"] = xx, c
        return xx * 1.0

    to = {"sample_sigmas": sigmas}
    if window is not None:
        to["context_window"] = window
    c = {"transformer_options": to, "latent_shapes": shapes}
    if with_mask:
        c["denoise_mask"] = torch.ones(1, 1, T, 4, 6)
    out = wrapper(apply_model, {"input": x, "timestep": sigmas[step:step + 1], "c": c})
    return x, out, seen


def test_tack_wrapper_from_its_step():
    sigmas = torch.linspace(1, 0, 9)
    lat = torch.full((1, 24, 1, 4, 6), 9.0)
    w = kf._tack_wrapper(lat, 4, None, "Geiru test")
    x, out, seen = _tack_call(w, 3, sigmas)
    assert seen["x"] is x                                    # before the step: untouched
    x, out, seen = _tack_call(w, 4, sigmas)
    v2 = comfy.utils.unpack_latents(seen["x"], seen["c"]["latent_shapes"])[0]
    assert v2.shape[2] == T + 1 and v2[0, 0, -1, 0, 0].item() == 9.0
    dm = seen["c"]["denoise_mask"]
    assert dm.shape[2] == T + 1 and dm[:, :, -1].eq(0).all() and dm[:, :, :-1].eq(1).all()
    assert torch.equal(out, x)                               # cut off again


def test_tack_wrapper_builds_a_mask_when_none_given():
    w = kf._tack_wrapper(torch.zeros(1, 24, 1, 4, 6), 0, None, "Geiru test")
    _, _, seen = _tack_call(w, 0, torch.linspace(1, 0, 9), with_mask=False)
    assert seen["c"]["denoise_mask"].shape == (1, 1, T + 1, 4, 6)


def test_tack_wrapper_only_on_the_window_holding_the_end():
    w = kf._tack_wrapper(torch.zeros(1, 24, 1, 4, 6), 0, None, "Geiru test")
    win = types.SimpleNamespace(index_list=list(range(0, 40)), total_frames=T)
    x, _, seen = _tack_call(w, 0, torch.linspace(1, 0, 9), window=win)
    assert seen["x"] is x
    win = types.SimpleNamespace(index_list=list(range(T - 40, T)), total_frames=T)
    x, _, seen = _tack_call(w, 0, torch.linspace(1, 0, 9), window=win)
    assert seen["x"].shape[-1] > x.shape[-1]


def test_tack_wrapper_skips_wrong_size_and_chains_prev(caplog):
    calls = []

    def prev(apply_model, args):
        calls.append(args["input"].shape)
        return apply_model(args["input"], args["timestep"], **args["c"])

    w = kf._tack_wrapper(torch.zeros(1, 24, 1, 8, 8), 0, prev, "Geiru test")
    x, out, _ = _tack_call(w, 0, torch.linspace(1, 0, 9))
    assert calls == [x.shape] and torch.equal(out, x)
    assert "doesn't match the shot" in logged(caplog)


def test_set_tack_replaces_an_earlier_tack():
    m = make_patcher()
    base = lambda apply_model, args: apply_model(args["input"], args["timestep"], **args["c"])  # noqa: E731
    m.set_model_unet_function_wrapper(base)
    m1 = kf._set_tack(m, torch.zeros(1, 24, 1, 4, 6), 0, "Geiru test")
    m2 = kf._set_tack(m1, torch.ones(1, 24, 1, 4, 6), 4, "Geiru test")
    w = m2.model_options["model_function_wrapper"]
    assert w._prev is base
    assert m.model_options["model_function_wrapper"] is base  # the input model is not changed


# ---------------------------------------------------------------- Late Lock

def keystone_output(placement="keystone front"):
    out, m = graft(context_output(), placement)
    return out, m


def _mask_values(fn, step, sigmas, mask):
    return fn(sigmas[step], mask, {"sigmas": sigmas})


def test_late_lock_front_packed_mask():
    lat, m = keystone_output()
    m2, out = kf.H3ClownLateLock().patch(m, lat, swap_step=4, slots="keystone slot (front)")
    assert out is lat
    fn = m2.model_options["denoise_mask_function"]
    v, a = split(lat, "noise_mask")
    packed, shapes = comfy.utils.pack_latents([v, a])
    sigmas = torch.linspace(1, 0, 9)
    for step, want in ((0, 1.0), (3, 1.0), (4, 0.0), (7, 0.0)):
        res = _mask_values(fn, step, sigmas, packed.expand(1, 1, -1))
        rv, ra = comfy.utils.unpack_latents(res, shapes)
        assert rv[:, :, 0].eq(want).all()
        assert torch.equal(rv[:, :, 1:], v[:, :, 1:])
        assert torch.equal(ra, a)
    assert len(wrappers_of(m2, OUTER, "clown_keystone_restore")) >= 1


def test_late_lock_front_video_mask_and_prev_chain():
    lat, m = keystone_output()
    seen = []

    def prev(sigma, mask, extra):
        seen.append(True)
        return mask * 0.5

    m.model_options["denoise_mask_function"] = prev
    m2, _ = kf.H3ClownLateLock().patch(m, lat, swap_step=2, slots="front")      # old option name
    fn = m2.model_options["denoise_mask_function"]
    mask = torch.ones(1, 1, T, 4, 6)
    sigmas = torch.linspace(1, 0, 9)
    early = _mask_values(fn, 1, sigmas, mask)
    late = _mask_values(fn, 2, sigmas, mask)
    assert seen == [True, True]
    assert early[:, :, 0].eq(1).all() and early[:, :, 1].eq(0.5).all()
    assert late[:, :, 0].eq(0).all()
    assert mask.eq(1).all()                                  # the incoming mask is never written to


def test_late_lock_back_sets_the_tack_from_swap_step():
    lat, m = keystone_output("keystone front + capstone back")
    m2, _ = kf.H3ClownLateLock().patch(m, lat, swap_step=3, slots="capstone slot (back)")
    w = m2.model_options["model_function_wrapper"]
    assert w._clown_back is True
    assert "denoise_mask_function" not in m2.model_options
    sigmas = torch.linspace(1, 0, 9)
    x, _, seen = _tack_call(w, 2, sigmas)
    assert seen["x"] is x
    x, _, seen = _tack_call(w, 3, sigmas)
    assert seen["x"].shape[-1] > x.shape[-1]


def test_late_lock_nothing_set_up(caplog):
    lat = context_output()
    m = make_patcher()
    m2, out = kf.H3ClownLateLock().patch(m, lat, 4, "keystone + capstone slots")
    assert out is lat and "denoise_mask_function" not in m2.model_options
    assert "nothing set up" in logged(caplog)


def test_late_lock_follows_protection_switch():
    lat, m = keystone_output()
    lat = dict(lat, geiru_protection=False)
    m2, _ = kf.H3ClownLateLock().patch(m, lat, 4, "keystone slot (front)")
    assert "denoise_mask_function" not in m2.model_options


# ---------------------------------------------------------------- Context Noise

def test_noise_ramp_linear_skips_keystone_slot():
    lat = context_output()
    out, values, why = noise._ramp(lat, 1.0, True, "linear")
    assert why == ""
    assert values == {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.4, 5: 0.2}
    vm = split(out, "noise_mask")[0]
    assert [round(float(vm[0, 0, t, 0, 0]), 3) for t in range(8)] == [0.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 1.0]
    orig = out["clown_keyframe_originals"]
    assert sorted(orig) == [1, 2, 3, 4, 5]
    assert orig[3].flatten()[0].item() == PREV + 63


def test_noise_ramp_ease_strength_and_no_skip():
    _, values, _ = noise._ramp(context_output(), 0.5, False, "ease")
    n = 7
    want = {t: round(0.5 * (1 - t / (n - 1)) ** 2, 3) for t in range(n - 1)}
    assert values == want


def test_noise_node():
    lat = context_output()
    m = make_patcher()
    out, m2 = noise.H3ClownContextNoise().noise(lat, True, 1.0, "linear", True, model=m)
    assert out is not lat and len(wrappers_of(m2, OUTER, "clown_keystone_restore")) == 1
    for kw in (dict(enabled=False), dict(strength=0.0)):
        args = dict(enabled=True, strength=1.0, fade="linear", skip_first=True, model=m)
        args.update(kw)
        assert noise.H3ClownContextNoise().noise(lat, **args) == (lat, m)
    first = av_latent(T, A)
    assert noise.H3ClownContextNoise().noise(first, model=m) == (first, m)
    off = dict(lat, geiru_protection=False)
    assert noise.H3ClownContextNoise().noise(off, model=m) == (off, m)


def test_noise_says_why_it_passed_through(caplog, monkeypatch):
    """B13: a noise mask of the wrong shape used to be reported as "nothing held (first shot?)"."""
    first = av_latent(T, A)
    noise.H3ClownContextNoise().noise(first)
    assert "nothing held (first shot, or no Geiru Context before it)" in logged(caplog)

    lat = context_output()
    v, a = split(lat, "noise_mask")
    only0 = dict(lat)
    vm = torch.ones_like(v)
    vm[:, :, 0] = 0
    from comfy.nested_tensor import NestedTensor
    only0["noise_mask"] = NestedTensor((vm, a))
    assert noise.H3ClownContextNoise().noise(only0, skip_first=True)[0] is only0
    assert "only latent 0 is held, and skip_first leaves it alone" in logged(caplog)

    real = noise._carry_masks
    monkeypatch.setattr(noise, "_carry_masks", lambda *args: [m[:, :, :, :2] if m.ndim == 5 else m for m in real(*args)])
    assert noise.H3ClownContextNoise().noise(lat)[0] is lat
    out = logged(caplog)
    assert "doesn't match the video latent" in out and "first shot" not in out


def test_noise_then_keystone_keeps_both_originals():
    lat, _ = noise.H3ClownContextNoise().noise(context_output(), model=None)
    out, m = graft(lat)
    assert sorted(out["clown_keyframe_originals"]) == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------- P4: one restore wrapper for all nodes

def _stacked(wrappers, run):
    """Run wrappers as ComfyUI does (WrapperExecutor: the first-added wrapper is outermost)."""
    def call(i, *args, **kwargs):
        if i == len(wrappers):
            return run(*args, **kwargs)
        return wrappers[i](lambda *a, **k: call(i + 1, *a, **k), *args, **kwargs)
    return lambda *args, **kwargs: call(0, *args, **kwargs)


def test_merged_restore_matches_stacked_wrappers():
    """Layers that disagree on a slot, and one whose latent doesn't fit, come out as separate wrappers did."""
    v, a = split(av_latent(T, A))
    x, shapes = comfy.utils.pack_latents([v, a])
    full = lambda val: torch.full((1, 24, 1, 4, 6), float(val))   # noqa: E731
    layers = [({0: full(7), 2: full(8), 4: torch.zeros(1, 24, 1, 9, 9)}, "Geiru Context Noise"),
              ({0: full(9), 4: full(10)}, "Geiru Keystone"),
              ({1: full(11)}, "Geiru Late Lock")]
    stacked = _stacked([kf._restore_wrapper(o, w) for o, w in layers], lambda **k: x.clone())(latent_shapes=shapes)
    merged = kf._restore_wrapper(layers, "Geiru Late Lock")(lambda **k: x.clone(), latent_shapes=shapes)
    assert torch.equal(merged, stacked)
    ov, _ = comfy.utils.unpack_latents(merged, shapes)
    assert ov[0, 0, :5, 0, 0].tolist() == [7.0, 11.0, 8.0, 3.0, 10.0]


def test_noise_keystone_late_lock_share_one_restore(caplog):
    """Context Noise -> Keystone -> Late Lock: one wrapper (one unpack / clone / pack) holding all three, which
    restores exactly what the three stacked wrappers of 1.1.x did."""
    lat, m = noise.H3ClownContextNoise().noise(context_output(), True, 1.0, "linear", False, model=make_patcher())
    lat, m = graft(lat, model=m)
    m, lat = kf.H3ClownLateLock().patch(m, lat, 4, kf.LOCK_SLOTS[1])
    (w,) = wrappers_of(m, OUTER, kf.RESTORE_KEY)
    assert [who for _, who in w._geiru_layers] == ["Geiru Context Noise", "Geiru Keystone", "Geiru Late Lock"]
    v, a = split(av_latent(T, A, video_offset=-50.0))
    x, shapes = comfy.utils.pack_latents([v, a])
    stacked = [kf._restore_wrapper(o, who) for o, who in w._geiru_layers]
    want = _stacked(stacked, lambda **k: x.clone())(latent_shapes=shapes)
    caplog.clear()
    got = w(lambda **k: x.clone(), latent_shapes=shapes)
    assert torch.equal(got, want)
    assert "[Geiru Context Noise] put the original latent(s)" in logged(caplog)


def test_restore_leaves_wrappers_it_did_not_make():
    m = make_patcher()
    foreign = lambda executor, *a, **k: executor(*a, **k)   # noqa: E731
    m.add_wrapper_with_key(OUTER, kf.RESTORE_KEY, foreign)
    m2 = kf._add_restore(m, {"clown_keyframe_originals": {0: torch.zeros(1)}}, "Geiru test")
    ws = wrappers_of(m2, OUTER, kf.RESTORE_KEY)
    assert ws[0] is foreign and len(ws) == 2
    assert wrappers_of(m, OUTER, kf.RESTORE_KEY) == [foreign]          # the model passed in is never changed


# ---------------------------------------------------------------- P3: the source clip is loaded once

def _loader(stamps, calls):
    class MCLoad:
        FUNCTION = "load_it"

        @classmethod
        def IS_CHANGED(cls, latent_path, clip_index):
            return stamps[0]

        def load_it(self, latent_path, clip_index):
            calls.append((latent_path, clip_index))
            return (av_latent(T, A, video_offset=SRC + len(calls)), clip_index, clip_index + 1)
    return MCLoad


def test_source_clip_loaded_once_until_it_changes(monkeypatch):
    kf._SOURCE.clear()
    stamps, calls = ["clip_00001:1"], []
    fake = types.ModuleType("nodes")
    fake.NODE_CLASS_MAPPINGS = {"MiniMaxH3MotionContextLoadLatent": _loader(stamps, calls)}
    monkeypatch.setitem(sys.modules, "nodes", fake)
    for shot in (2, 3, 4):
        out, _ = graft(context_output(), keyframe=None, latent_folder="chain", shot_number=shot)
        assert v0(out)[0].item() == SRC + 1
    assert calls == [("chain", 1)]
    stamps[0] = "clip_00001:2"                                     # re-rolled
    out, _ = graft(context_output(), keyframe=None, latent_folder="chain", shot_number=5)
    assert v0(out)[0].item() == SRC + 2 and len(calls) == 2
    graft(context_output(), keyframe=None, latent_folder="chain", shot_number=5, source_clip=2)
    assert calls[-1] == ("chain", 2)                                # another clip: loaded


@pytest.mark.parametrize("stamp", [float("nan"), None])
def test_source_clip_not_kept_when_the_loader_cant_tell(monkeypatch, stamp):
    kf._SOURCE.clear()
    calls = []
    cls = _loader([stamp], calls)
    if stamp is None:
        del cls.IS_CHANGED
    fake = types.ModuleType("nodes")
    fake.NODE_CLASS_MAPPINGS = {"MiniMaxH3MotionContextLoadLatent": cls}
    monkeypatch.setitem(sys.modules, "nodes", fake)
    for _ in range(2):
        graft(context_output(), keyframe=None, latent_folder="chain")
    assert len(calls) == 2


def test_source_clip_from_geiru_load_latent_reloads_after_a_re_roll(out_dirs, monkeypatch):
    kf._SOURCE.clear()
    monkeypatch.setitem(sys.modules, "nodes", types.ModuleType("nodes"))
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {}
    reads, real = [], io._st_load
    monkeypatch.setattr(io, "_st_load", lambda p: reads.append(p) or real(p))
    path = io.GeiruSaveLatent().save(source_clip(), "chain/clip", clip_index=1)
    for _ in range(3):
        out, _ = graft(context_output(), keyframe=None, latent_folder="chain")
        assert v0(out)[0].item() == SRC
    assert len(reads) == 1
    io.GeiruSaveLatent().save(av_latent(T, A, video_offset=SRC * 2), "chain/clip", clip_index=1)
    out, _ = graft(context_output(), keyframe=None, latent_folder="chain")
    assert len(reads) == 2 and v0(out)[0].item() == SRC * 2
    assert path is not None


# ---------------------------------------------------------------- P6: held latents found in one go

def test_held_latents_match_the_per_latent_check():
    lat = context_output()
    vm, am = split(lat, "noise_mask")
    vm = vm.clone()
    vm[:, :, 9] = 0.49                                              # below 0.5 everywhere: held
    vm[:, :, 10] = 0.0
    vm[0, 3, 10, 1, 2] = 0.6                                        # one value at 0.5 or more: not held
    lat = dict(lat, noise_mask=type(lat["noise_mask"])((vm, am)))      # NestedTensor, like Geiru Context's
    old = [t for t in range(vm.shape[2]) if float(vm[:, :, t:t + 1].max()) < 0.5]   # the 1.1.x check
    assert old == [0, 1, 2, 3, 4, 5, 6, 9]
    _, values, _ = noise._ramp(lat, 1.0, False, "linear")
    assert list(values) == old[:-1]                                 # the last held latent gets no noise (the join)

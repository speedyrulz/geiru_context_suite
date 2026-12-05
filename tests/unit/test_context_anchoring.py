"""Geiru Context (previous shot's tail -> this shot's head) and Geiru Anchoring (a source's head -> this tail).

Synthetic AV latents: 243-frame clips = 72 video latents and 405 audio steps. Each video latent holds its own index
as a value (plus an offset per clip), each audio step its own index, so the copied ranges can be read back.
"""
import pytest
import torch

from _harness import SERVER, av_latent, load, logged, split

nodes = load("nodes")

T, A = 72, 405            # 243 frames
PREV = 1000.0             # the previous / next shot's values are offset by this


def ctx(latent, prev, **kw):
    args = dict(head_frames=39, drop_last=17, drop_first=0, hold_audio=True, first_shot=1, audio_drop_last=0,
                audio_feather_ticks=0, degradation_protection=True, shot_number=2, previous_shot=prev)
    args.update(kw)
    return nodes.H3ClownContextExperimental().anchor(latent, **args)[0]


def anc(latent, src, **kw):
    args = dict(tail_frames=39, drop_last=17, drop_first=0, hold_audio=True, audio_drop_first=0,
                audio_feather_ticks=0, next_shot=src, first_shot=1, shot_number=2)
    args.update(kw)
    return nodes.H3BlockTailAnchorExperimental().anchor(latent, **args)[0]


def video_index(v):
    return v[0, 0, :, 0, 0].tolist()


def held_latents(mask):
    return [t for t in range(mask.shape[2]) if float(mask[:, :, t].max()) == 0.0]


@pytest.fixture
def shots():
    return av_latent(T, A), av_latent(T, A, video_offset=PREV, audio_offset=PREV)


# ---------------------------------------------------------------- Geiru Context

def test_context_39_drop_last_17(shots):
    """The recommended setup (39 / drop_last 17 / drop_first 0): latents 0..6 <- previous 60..66, 65 audio steps."""
    lat, prev = shots
    out = ctx(lat, prev)
    v, a = split(out)
    vm, am = split(out, "noise_mask")
    assert video_index(v)[:7] == [PREV + i for i in range(60, 67)]
    assert video_index(v)[7:] == list(range(7, T))
    assert held_latents(vm) == list(range(0, 7))
    assert a[0, 0, 0, :65].tolist() == [PREV + i for i in range(340, 405)]
    assert a[0, 0, 0, 65:].tolist() == list(range(65, A))
    assert am[0, 0, 0, :65].eq(0).all() and am[0, 0, 0, 65:].eq(1).all()
    assert out["geiru_held"] is True and out["geiru_protection"] is True


def test_context_defaults_are_the_recommended_setup(shots):
    """B6: 39 / drop_last 17 / drop_first 0, the setup the README, Context Trim and the bundled workflows use."""
    req = nodes.H3ClownContextExperimental.INPUT_TYPES()["required"]
    assert (req["head_frames"][1]["default"], req["drop_last"][1]["default"], req["drop_first"][1]["default"]) == (39, 17, 0)
    lat, prev = shots
    out = nodes.H3ClownContextExperimental().anchor(lat, 39, shot_number=2, previous_shot=prev)[0]
    assert held_latents(split(out, "noise_mask")[0]) == list(range(0, 7))


def test_context_39_drop_first_17(shots):
    """The old default (drop_last 0 / drop_first 17): latents 5..11 <- previous 65..71."""
    lat, prev = shots
    out = ctx(lat, prev, drop_last=0, drop_first=17)
    v, _ = split(out)
    vm, am = split(out, "noise_mask")
    assert held_latents(vm) == list(range(5, 12))
    assert video_index(v)[5:12] == [PREV + i for i in range(65, 72)]
    assert video_index(v)[:5] == list(range(5))
    assert am[0, 0, 0, :65].eq(0).all()          # audio is held for the whole overlap regardless


def test_context_whole_overlap(shots):
    lat, prev = shots
    out = ctx(lat, prev, drop_last=0, drop_first=0)
    assert held_latents(split(out, "noise_mask")[0]) == list(range(12))
    assert video_index(split(out)[0])[:12] == [PREV + i for i in range(60, 72)]


def test_context_audio_drop_last_and_feather(shots):
    lat, prev = shots
    out = ctx(lat, prev, audio_drop_last=6, audio_feather_ticks=8)
    _, am = split(out, "noise_mask")
    held = 65 - 10                               # 6 frames = 10 audio steps
    row = am[0, 0, 0]
    assert row[:held - 8].eq(0).all()
    ramp = row[held - 8:held].tolist()
    assert ramp == sorted(ramp) and 0 < ramp[0] < ramp[-1] < 1
    assert row[held:].eq(1).all()
    assert split(out)[1][0, 0, 0, held - 1].item() == PREV + 340 + held - 1


def test_context_hold_audio_off(shots):
    lat, prev = shots
    out = ctx(lat, prev, hold_audio=False)
    a = split(out)[1]
    am = split(out, "noise_mask")[1]
    assert a[0, 0, 0].tolist() == list(range(A)) and am.eq(1).all()


def test_context_first_shot_passes_through(shots):
    lat, prev = shots
    out = ctx(lat, prev, shot_number=1)
    assert out["samples"] is lat["samples"]
    assert out["geiru_held"] is False


def test_context_no_previous_passes_through(shots):
    lat, _ = shots
    out = ctx(lat, None)
    assert out["samples"] is lat["samples"] and out["geiru_held"] is False


def test_context_protection_flag(shots, caplog):
    lat, prev = shots
    out = ctx(lat, prev, degradation_protection=False)
    assert out["geiru_protection"] is False
    assert "degradation protection off" in logged(caplog)


def test_context_does_not_modify_inputs(shots):
    lat, prev = shots
    before = [p.clone() for p in split(lat)]
    ctx(lat, prev)
    assert all(torch.equal(x, y) for x, y in zip(before, split(lat)))


def test_context_list_inputs_and_video_only(shots):
    _, prev = shots
    lat = av_latent(T, A, packed=False)                          # list form
    out = ctx(lat, {"samples": split(prev)})
    assert video_index(split(out)[0])[:7] == [PREV + i for i in range(60, 67)]
    vonly = {"samples": split(av_latent(T, A))[0]}               # no audio stream
    out = ctx(vonly, prev)
    assert torch.is_tensor(out["samples"]) and torch.is_tensor(out["noise_mask"])
    assert held_latents(out["noise_mask"]) == list(range(7))


def test_context_keeps_existing_mask(shots):
    lat, prev = shots
    v, a = split(lat)
    from comfy.nested_tensor import NestedTensor
    lat = dict(lat, noise_mask=NestedTensor((torch.full_like(v, 0.5), torch.ones_like(a))))
    vm = split(ctx(lat, prev), "noise_mask")[0]
    assert vm[:, :, :7].eq(0).all() and vm[:, :, 7:].eq(0.5).all()


def test_overlap_messages(caplog):
    """B13: an overlap shortened to fit a short clip used to be reported as "doesn't start on a block boundary"."""
    lat = av_latent(T, A)
    ctx(lat, av_latent(7, 37, video_offset=PREV, audio_offset=PREV))      # previous clip of 22 frames
    out = logged(caplog)
    assert "overlap 39 is longer than the clips allow (this shot 243 frames, previous shot 22) - using 22" in out
    assert "block boundary" not in out
    ctx(lat, av_latent(T, A, video_offset=PREV, audio_offset=PREV), head_frames=40)
    assert "overlap 40 doesn't start on a block boundary - using 39" in logged(caplog)
    ctx(lat, av_latent(T, A, video_offset=PREV, audio_offset=PREV))
    assert "overlap" not in logged(caplog)
    anc(av_latent(7, 37), av_latent(T, A, video_offset=PREV, audio_offset=PREV))      # this shot of 22 frames
    assert "overlap 39 is longer than the clips allow (this shot 22 frames, source 243) - using 22" in \
        logged(caplog)


def test_context_shorter_previous_clip():
    """Previous clip of 124 frames (37 latents, 207 audio steps): its last 39 frames are latents 25..36."""
    lat = av_latent(T, A)
    prev = av_latent(37, 207, video_offset=PREV, audio_offset=PREV)
    out = ctx(lat, prev)
    assert video_index(split(out)[0])[:7] == [PREV + i for i in range(25, 32)]
    assert split(out)[1][0, 0, 0, 0].item() == PREV + nodes._audio_steps(124 - 39)


def test_context_mismatched_resolution(shots):
    lat, _ = shots
    bad = {"samples": [torch.zeros(1, 24, T, 8, 8), torch.zeros(1, 8, 2, A)]}
    with pytest.raises(ValueError, match="same model and resolution"):
        ctx(lat, bad)


def test_context_lazy_status():
    n = nodes.H3ClownContextExperimental()
    assert n.check_lazy_status(first_shot=1, shot_number=1) == []
    assert n.check_lazy_status(first_shot=1, shot_number=2) == ["previous_shot"]
    assert n.check_lazy_status(first_shot=1, shot_number=None) == ["previous_shot"]
    assert n.check_lazy_status(first_shot=1, shot_number=2, previous_shot={"samples": 1}) == []


def test_context_widget_order():
    """Saved workflows store widget values by position: the order must not change."""
    req = list(nodes.H3ClownContextExperimental.INPUT_TYPES()["required"])
    assert req == ["latent", "head_frames", "drop_last", "drop_first", "hold_audio", "first_shot", "audio_drop_last",
                   "audio_feather_ticks", "degradation_protection"]
    req = list(nodes.H3BlockTailAnchorExperimental.INPUT_TYPES()["required"])
    assert req == ["latent", "tail_frames", "drop_last", "drop_first", "hold_audio", "audio_drop_first",
                   "audio_feather_ticks", "first_shot"]


# ---------------------------------------------------------------- Geiru Anchoring

def test_anchoring_drop_last_17(shots):
    """39 / drop_last 17: this shot's latents 60..66 <- source 0..6; audio: the last 65 steps <- source 0..64."""
    lat, src = shots
    out = anc(lat, src)
    v, a = split(out)
    vm, am = split(out, "noise_mask")
    assert held_latents(vm) == list(range(60, 67))
    assert video_index(v)[60:67] == [PREV + i for i in range(7)]
    assert a[0, 0, 0, 340:].tolist() == [PREV + i for i in range(65)]
    assert am[0, 0, 0, 340:].eq(0).all() and am[0, 0, 0, :340].eq(1).all()
    assert out["geiru_anchored"] is True


def test_anchoring_drop_first_17(shots):
    lat, src = shots
    out = anc(lat, src, drop_last=0, drop_first=17)
    v, _ = split(out)
    assert held_latents(split(out, "noise_mask")[0]) == list(range(65, 72))
    assert video_index(v)[65:72] == [PREV + i for i in range(5, 12)]


def test_anchoring_defaults_mirror_context(shots):
    """39 / drop_last 0 / drop_first 17: the mirror of Context's drop_last 17, as in the bundled Context + Anchoring
    chain. The free 17 frames lead into the held ones; the held ones run to the end of the shot."""
    req = nodes.H3BlockTailAnchorExperimental.INPUT_TYPES()["required"]
    assert (req["tail_frames"][1]["default"], req["drop_last"][1]["default"], req["drop_first"][1]["default"]) == (39, 0, 17)
    lat, src = shots
    out = nodes.H3BlockTailAnchorExperimental().anchor(lat, 39, next_shot=src, shot_number=2)[0]
    assert held_latents(split(out, "noise_mask")[0]) == list(range(65, 72))
    assert video_index(split(out)[0])[65:72] == [PREV + i for i in range(5, 12)]


def test_default_settings_join_without_a_seam():
    """With every node at its defaults, Context Trim cuts this shot right after a frame Anchoring held, and that
    frame is the one just before the first frame Trim keeps of the next shot. (tail_frames 56 would show 17 frames
    twice.)"""
    trim = load("geiru_context_trim").GeiruH3ContextTrimExperimental.INPUT_TYPES()["required"]
    overlap, drop = trim["overlap_frames"][1]["default"], trim["drop_last"][1]["default"]
    anc_req = nodes.H3BlockTailAnchorExperimental.INPUT_TYPES()["required"]
    tail, a_last, a_first = (anc_req[k][1]["default"] for k in ("tail_frames", "drop_last", "drop_first"))
    ctx_req = nodes.H3ClownContextExperimental.INPUT_TYPES()["required"]
    assert ctx_req["head_frames"][1]["default"] == tail == overlap
    L = nodes._frames_of(T)
    last_shown = L - drop - 1                       # Trim cuts the last `drop` frames of this shot
    first_next = overlap - drop                     # ... and the first overlap - drop frames of the next one
    held = range(L - tail + a_first, L - a_last)    # this shot's frames Anchoring holds
    assert last_shown in held
    assert last_shown - (L - tail) == first_next - 1


def test_anchoring_audio_drop_first_and_feather(shots):
    lat, src = shots
    out = anc(lat, src, audio_drop_first=6, audio_feather_ticks=4)
    a = split(out)[1]
    am = split(out, "noise_mask")[1][0, 0, 0]
    held = 65 - 10
    assert am[:A - held].eq(1).all()
    ramp = am[A - held:A - held + 4].tolist()
    assert ramp == sorted(ramp, reverse=True) and 0 < ramp[-1] < ramp[0] < 1
    assert am[A - held + 4:].eq(0).all()
    assert a[0, 0, 0, A - 1].item() == PREV + 64


def test_anchoring_first_shot_and_missing_source(shots):
    lat, src = shots
    out = anc(lat, src, shot_number=1)
    assert out["samples"] is lat["samples"] and "geiru_anchored" not in out
    out = anc(lat, None, shot_number=None)
    assert out["samples"] is lat["samples"]


def test_anchoring_lazy_status():
    n = nodes.H3BlockTailAnchorExperimental()
    assert n.check_lazy_status(first_shot=1, shot_number=1) == []
    assert n.check_lazy_status(first_shot=1, shot_number=None) == ["next_shot"]


# ---------------------------------------------------------------- F7: setting checks before the render


def _warnings():
    return [p for e, p in SERVER.sent if e == nodes.WARN_EVENT]


@pytest.fixture
def popups():
    SERVER.sent.clear()
    yield _warnings
    SERVER.sent.clear()


def test_held_audio_off_the_grid_is_said_before_the_render(caplog, popups):
    """F7: a 124-frame previous shot puts the held audio's start (frame 85) between two of H3's audio steps."""
    lat, prev = av_latent(T, A), av_latent(37, 207, video_offset=PREV, audio_offset=PREV)
    ctx(lat, prev)
    text = logged(caplog)
    assert "WARNING" in text and "[Geiru Context] the held audio starts at frame 85 of the previous shot" in text
    assert "multiples of 3 (141, 192, 243, 294 or 345 frames) with head_frames 39" in text
    assert popups() == [{"who": "Geiru Context", "text": popups()[0]["text"]}]
    assert popups()[0]["text"].startswith("the held audio starts at frame 85")


def test_held_audio_on_the_grid_says_nothing(shots, caplog, popups):
    ctx(*shots)                                   # 243 frames, 39 held: starts at frame 204
    anc(*shots)
    assert "audio grid" not in logged(caplog) and popups() == []


def test_audio_grid_not_checked_without_held_audio(caplog, popups):
    ctx(av_latent(T, A), av_latent(37, 207), hold_audio=False)
    assert popups() == []


def test_anchoring_checks_this_shots_length(caplog, popups):
    lat, src = av_latent(37, 207), av_latent(T, A, video_offset=PREV, audio_offset=PREV)
    anc(lat, src)
    assert "[Geiru Anchoring] the held audio starts at frame 85 of this shot" in logged(caplog)
    assert "with tail_frames 39" in popups()[0]["text"]


def _trim(overlap=39, drop_last=17):
    return {"7": {"class_type": "KSampler", "inputs": {"seed": 1}},
            "12": {"class_type": nodes.TRIM_CLASS, "inputs": {"overlap_frames": overlap, "drop_last": drop_last,
                                                              "images": ["9", 0]}}}


@pytest.mark.parametrize("trim, kw, expect", [
    (_trim(), {}, None),                                                       # the recommended setup
    (_trim(56), {}, "has overlap_frames 56, but head_frames here is 39, so every join skips 17 frames"),
    (_trim(22, 0), {}, "has overlap_frames 22, but head_frames here is 39, so every join repeats 17 frames"),
    (_trim(39, 0), {}, "has drop_last 0, but drop_last here is 17: each join cuts from the previous clip to "
                       "frames this clip made fresh"),
    (_trim(39, 34), {}, None),                     # cut inside the held copies: still seamless
    (_trim(39, 17), {"drop_last": 0, "drop_first": 17}, None),                 # the older 0 / 17 setup
    (_trim(39, 34), {"drop_last": 0, "drop_first": 17}, "has drop_last 34: each join starts this clip before the "
                                                         "frames it holds (drop_first 17)"),
    (_trim(["3", 0], ["4", 0]), {}, None),           # linked from other nodes: not known before the run
    ({"1": "not a node", "2": {"inputs": {}}}, {}, None),
    ("not a prompt", {}, None),
])
def test_context_checks_context_trims_settings(shots, caplog, popups, trim, kw, expect):
    """F7: Geiru Context Trim must cut what Context holds. Read from the queued prompt, before the render."""
    ctx(*shots, prompt=trim, **kw)
    found = [p["text"] for p in popups() if "Geiru Context Trim" in p["text"]]
    if expect is None:
        assert found == []
    else:
        assert len(found) == 1 and "(node 12)" in found[0] and expect in found[0]
        assert "WARNING" in logged(caplog)


def test_context_checks_trim_on_the_first_shot_too(shots, popups):
    """Before shot 1 is rendered, not after."""
    ctx(*shots, shot_number=1, prompt=_trim(56))
    assert len(popups()) == 1


def test_anchoring_checks_context_trims_overlap(shots, popups):
    anc(*shots, prompt=_trim(56))
    assert "has overlap_frames 56, but tail_frames here is 39" in popups()[0]["text"]
    SERVER.sent.clear()
    anc(*shots, prompt=_trim(39, 0))                  # drop_last is Context's business
    assert popups() == []


def test_context_and_anchoring_ask_for_the_prompt():
    for cls in (nodes.H3ClownContextExperimental, nodes.H3BlockTailAnchorExperimental):
        assert cls.INPUT_TYPES()["hidden"] == {"prompt": "PROMPT"}

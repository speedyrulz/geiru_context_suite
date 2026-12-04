"""Frame / latent / audio-step arithmetic shared by every node."""
import math

import pytest
import torch

from _harness import load, logged

nodes = load("nodes")
hybrid = load("clown_hybrid_windows")


@pytest.mark.parametrize("latents, frames", [(0, 0), (1, 1), (2, 5), (5, 17), (6, 18), (7, 22), (12, 39), (55, 187), (57, 192),
                                             (72, 243)])
def test_frames_of(latents, frames):
    assert nodes._frames_of(latents) == frames


@pytest.mark.parametrize("frames, latents", [(0, 0), (1, 1), (5, 2), (17, 5), (22, 7), (39, 12), (243, 72)])
def test_latents_in(frames, latents):
    assert nodes._latents_in(frames) == latents


@pytest.mark.parametrize("n", range(0, 80))
def test_latents_in_inverts_frames_of(n):
    assert nodes._latents_in(nodes._frames_of(n)) == n


@pytest.mark.parametrize("frames", [5, 22, 39, 56, 243, 345])
def test_clip_sizes_17n_plus_5(frames):
    lt = hybrid._video_latent_t(frames)
    assert lt == nodes._latents_in(frames)
    assert nodes._frames_of(lt) == frames


@pytest.mark.parametrize("overlap, clip, want", [
    (39, 243, 39),       # 243 - 39 = 204 = 12 blocks
    (40, 243, 39),       # rounded down to a block boundary
    (38, 243, 22),
    (22, 243, 22),
    (5, 243, 5),
    (4, 243, 0),         # nothing fits
    (300, 243, 243),     # never more than the clip
])
def test_aligned_overlap(overlap, clip, want):
    got = nodes._aligned_overlap(overlap, clip)
    assert got == want
    assert (clip - got) % nodes.BLOCK == 0 or got == 0


@pytest.mark.parametrize("value, blocks", [(0, 0), (16, 0), (17, 1), (33, 1), (34, 2), (-5, 0), (True, 1),
                                           (False, 0)])
def test_drop_blocks(value, blocks):
    assert nodes._drop_blocks(value) == blocks


def test_drop_fl_returns_earlier_then_later(caplog):
    assert nodes._drop_fl(17, 0, "Geiru test") == (0, 1)      # drop_last -> later blocks
    assert nodes._drop_fl(0, 17, "Geiru test") == (1, 0)      # drop_first -> earlier blocks
    assert logged(caplog) == ""
    assert nodes._drop_fl(20, 0, "Geiru test") == (0, 1)
    assert "not a multiple of 17" in logged(caplog)


@pytest.mark.parametrize("frames, steps", [(0, 0), (3, 5), (17, 28), (22, 37), (39, 65), (204, 340), (243, 405)])
def test_audio_steps(frames, steps):
    assert nodes._audio_steps(frames) == steps
    assert steps == round(frames * 40 / 24)


def test_feather_half_cosine_release():
    m = torch.zeros(1, 1, 2, 20)
    nodes._feather(m, 2, 10, 4, from_end=True)       # the last 4 of steps 2..11 ease out, the free side highest
    vals = m[0, 0, 0].tolist()
    assert vals[:8] == [0.0] * 8
    assert vals[12:] == [0.0] * 8
    ramp = vals[8:12]
    want = [0.5 - 0.5 * math.cos(math.pi * (4 - k) / 5.0) for k in range(4)][::-1]
    assert ramp == pytest.approx(want)
    assert ramp == sorted(ramp) and 0 < ramp[0] and ramp[-1] < 1

    m = torch.zeros(1, 1, 2, 20)
    nodes._feather(m, 2, 10, 4, from_end=False)      # the first 4 ease in from the free side
    assert m[0, 0, 0, 2:6].tolist() == pytest.approx(want[::-1])


def test_feather_zero_or_too_many_ticks():
    m = torch.zeros(1, 4)
    nodes._feather(m, 0, 4, 0, from_end=True)
    assert m.abs().sum() == 0
    nodes._feather(m, 0, 4, 99, from_end=True)       # clamped to the run length
    assert (m[0] > 0).all()


def test_split_and_has_samples():
    v, a = torch.zeros(1, 2, 3, 4, 4), torch.zeros(1, 2, 2, 5)
    from comfy.nested_tensor import NestedTensor
    assert [p.shape for p in nodes._split(NestedTensor((v, a)))] == [v.shape, a.shape]
    assert [p.shape for p in nodes._split([{"samples": v}, a])] == [v.shape, a.shape]
    assert nodes._split(v)[0] is v
    assert nodes._has_samples({"samples": v})
    assert not nodes._has_samples(None)
    assert not nodes._has_samples({})
    assert not nodes._has_samples({"samples": []})
    assert not nodes._has_samples({"samples": [v, None]})


def test_audio_index():
    v, a = torch.zeros(1, 2, 3, 4, 4), torch.zeros(1, 2, 2, 5)
    assert nodes._audio_index([v, a]) == 1
    assert nodes._audio_index([a, v]) == 0
    assert nodes._audio_index([v]) is None


def test_carry_masks():
    v, a = torch.zeros(1, 2, 3, 4, 4), torch.zeros(1, 2, 2, 5)
    assert all((m == 1).all() for m in nodes._carry_masks({}, [v, a], True, 0))
    old = [torch.full_like(v, 0.25), torch.full_like(a, 0.5)]
    from comfy.nested_tensor import NestedTensor
    kept = nodes._carry_masks({"noise_mask": NestedTensor(old)}, [v, a], True, 0)
    assert kept[0].eq(0.25).all() and kept[1].eq(0.5).all()
    # a mask of the wrong stream count is dropped
    assert nodes._carry_masks({"noise_mask": NestedTensor([old[0]])}, [v, a], True, 0)[0].eq(1).all()
    # an unpacked video-only mask goes to the video stream
    only = nodes._carry_masks({"noise_mask": old[0]}, [v], False, 0)
    assert only[0].eq(0.25).all()


def test_fit_mask_resizes_pixel_masks():
    part = torch.zeros(1, 2, 3, 4, 4)
    m = torch.ones(1, 1, 3, 64, 64)
    fitted = nodes._fit_mask(m, part)
    assert fitted.shape == part.shape


def test_pack_keeps_extra_keys_and_nests():
    v, a = torch.zeros(1, 2, 3, 4, 4), torch.zeros(1, 2, 2, 5)
    out = nodes._pack({"samples": None, "noise_mask": None, "batch_index": [0]}, [v, a],
                      [torch.ones_like(v), torch.ones_like(a)], False, "Geiru test")
    assert out["batch_index"] == [0]
    assert len(out["samples"].unbind()) == 2 and len(out["noise_mask"].unbind()) == 2
    single = nodes._pack({}, [v], [torch.ones_like(v)], False, "Geiru test")
    assert single["samples"] is v

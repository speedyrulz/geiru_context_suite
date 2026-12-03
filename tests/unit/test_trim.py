"""Geiru Context Trim: frames and sound cut so the clips of a chain join back to back."""
import pytest
import torch

from _harness import load

trim_mod = load("geiru_context_trim")
SR, FPS, N = 48000, 24.0, 243


def images(n=N):
    return torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, 4, 4, 3).clone()


def audio(seconds=N / FPS, extra=0):
    n = int(round(seconds * SR)) + extra
    return {"waveform": torch.arange(n, dtype=torch.float32).view(1, 1, n).expand(1, 2, n).clone(), "sample_rate": SR}


def trim(shot, first=1, last=10, overlap=39, drop=17, au=None, imgs=None):
    return trim_mod.GeiruH3ContextTrimExperimental().trim(images() if imgs is None else imgs, overlap, drop, first,
                                                         last, FPS, audio=au, shot_number=shot)


@pytest.mark.parametrize("shot, head, tail", [(1, 0, 17), (2, 22, 17), (5, 22, 17), (10, 22, 0), (None, 22, 17)])
def test_frames(shot, head, tail):
    out, _, h, t = trim(shot)
    assert (h, t) == (head, tail)
    assert out.shape[0] == N - head - tail
    assert out[0, 0, 0, 0].item() == head and out[-1, 0, 0, 0].item() == N - tail - 1


def test_single_clip_keeps_both_ends():
    out, _, h, t = trim(1, first=1, last=1)
    assert (h, t) == (0, 0) and out.shape[0] == N


def test_sound_cut_to_exact_duration():
    _, au, h, t = trim(2, au=audio(extra=17))
    keep = N - h - t
    wave = au["waveform"]
    assert au["sample_rate"] == SR
    assert wave.shape == (1, 2, round(keep / FPS * SR))
    assert wave[0, 0, 0].item() == round(h / FPS * SR)


def test_short_sound_is_padded_with_silence():
    _, au, h, t = trim(10, au=audio(extra=-500))
    keep = N - h - t
    wave = au["waveform"]
    assert wave.shape[-1] == round(keep / FPS * SR)
    assert wave[0, 0, -500:].eq(0).all()


def test_no_audio_passes_none():
    assert trim(2)[1] is None


@pytest.mark.parametrize("kw, msg", [
    (dict(overlap=10, drop=17), "bigger than overlap_frames"),
    (dict(imgs=images(30)), "leaves nothing"),
    (dict(au={"waveform": torch.zeros(1, 2, 10), "sample_rate": SR}), "sound leaves nothing"),
])
def test_errors(kw, msg):
    with pytest.raises(ValueError, match=msg):
        trim(2, **kw)

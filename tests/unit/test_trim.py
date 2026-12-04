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
    out, _, h, t, _, _ = trim(shot)
    assert (h, t) == (head, tail)
    assert out.shape[0] == N - head - tail
    assert out[0, 0, 0, 0].item() == head and out[-1, 0, 0, 0].item() == N - tail - 1


def test_single_clip_keeps_both_ends():
    out, _, h, t, _, _ = trim(1, first=1, last=1)
    assert (h, t) == (0, 0) and out.shape[0] == N


def test_sound_cut_to_exact_duration():
    _, au, h, t, _, _ = trim(2, au=audio(extra=17))
    keep = N - h - t
    wave = au["waveform"]
    assert au["sample_rate"] == SR
    assert wave.shape == (1, 2, round(keep / FPS * SR))
    assert wave[0, 0, 0].item() == round(h / FPS * SR)


def test_short_sound_is_padded_with_silence():
    _, au, h, t, _, _ = trim(10, au=audio(extra=-500))
    keep = N - h - t
    wave = au["waveform"]
    assert wave.shape[-1] == round(keep / FPS * SR)
    assert wave[0, 0, -500:].eq(0).all()


def test_no_audio_passes_none():
    res = trim(2)
    assert res[1] is None and res[5] is None


def test_outputs_keep_their_slots():
    """Saved workflows link outputs by position: the new ones only go on the end."""
    node = trim_mod.GeiruH3ContextTrimExperimental
    assert node.RETURN_NAMES == ("images", "audio", "head_trimmed", "tail_trimmed", "tail_images", "tail_audio")
    assert node.RETURN_TYPES == ("IMAGE", "AUDIO", "INT", "INT", "IMAGE", "AUDIO")
    assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)


# ---------------------------------------------------------------- B7: chains of unknown length

def test_last_shot_defaults_to_unknown():
    assert trim_mod.GeiruH3ContextTrimExperimental.INPUT_TYPES()["required"]["last_shot"][1]["default"] == 0


@pytest.mark.parametrize("shot, head, tail", [(1, 0, 17), (2, 22, 17), (10, 22, 17), (500, 22, 17)])
def test_unknown_last_shot_always_cuts_the_end(shot, head, tail):
    assert trim(shot, last=0)[2:4] == (head, tail)


def test_clips_past_last_shot_are_cut_and_warned(capsys):
    """B7: a chain that goes on past last_shot used to keep the end of every clip from there on."""
    assert trim(10, last=10)[2:4] == (22, 0)
    capsys.readouterr()
    assert trim(11, last=10)[2:4] == (22, 17)
    assert "shot 11 is past last_shot 10" in capsys.readouterr().out
    trim(9, last=10)
    assert "past last_shot" not in capsys.readouterr().out


@pytest.mark.parametrize("shot, last", [(2, 0), (10, 10), (1, 1)])
def test_tail_is_the_clips_last_frames(shot, last):
    out, au, h, t, tail, tail_au = trim(shot, last=last, au=audio(extra=17))
    assert tail.shape[0] == 17
    assert tail[:, 0, 0, 0].tolist() == list(range(N - 17, N))
    if t:                                   # cut: the tail is exactly what comes after the kept frames
        assert torch.equal(torch.cat([out[-5:], tail]), images()[N - 22:])
    wave = tail_au["waveform"]
    assert wave.shape == (1, 2, round(17 / FPS * SR))
    assert wave[0, 0, 0].item() == round((N - 17) / FPS * SR)
    assert tail_au["sample_rate"] == SR


def test_tail_sound_padded_when_the_clip_sound_is_short():
    tail_au = trim(2, au=audio(extra=-1000))[5]
    assert tail_au["waveform"].shape[-1] == round(17 / FPS * SR)
    assert tail_au["waveform"][0, 0, -1000:].eq(0).all()


def test_no_tail_when_drop_last_is_0():
    out, _, h, t, tail, _ = trim(2, overlap=22, drop=0)
    assert (h, t) == (22, 0) and tail.shape[0] == 0 and out.shape[0] == N - 22


@pytest.mark.parametrize("kw, msg", [
    (dict(overlap=10, drop=17), "bigger than overlap_frames"),
    (dict(imgs=images(30)), "leaves nothing"),
    (dict(au={"waveform": torch.zeros(1, 2, 10), "sample_rate": SR}), "sound leaves nothing"),
])
def test_errors(kw, msg):
    with pytest.raises(ValueError, match=msg):
        trim(2, **kw)

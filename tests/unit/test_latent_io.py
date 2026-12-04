"""Geiru Save Latent / Geiru Load Latent: round trip, file naming, metadata and path guards."""
import math
import os

import pytest
import torch
from safetensors import safe_open

from _harness import av_latent, load, split

io = load("geiru_latent_io")
T, A = 12, 65


def save(lat=None, prefix="chain/clip", clip_index=1, **kw):
    return io.GeiruSaveLatent().save(lat or av_latent(T, A), prefix, clip_index, **kw)


def load_latent(path="chain", clip_index=1, **kw):
    return io.GeiruLoadLatent().load(path, clip_index, **kw)


def test_round_trip(out_dirs):
    out, _ = out_dirs
    lat = av_latent(T, A, video_offset=3.0)
    res = save(lat, clip_index=3)
    path = res["result"][0]
    assert path == str(out / "chain" / "clip_00003.safetensors")
    assert res["ui"]["latents"] == [{"filename": "clip_00003.safetensors", "subfolder": "chain", "type": "output"}]
    got, idx, shot = load_latent("chain", 3)
    assert (idx, shot) == (3, 4)
    assert isinstance(got["samples"], list)
    for x, y in zip(got["samples"], split(lat)):
        assert torch.equal(x, y)
    stock, _, _ = load_latent("chain", 3, stock_format=True)
    assert [p.shape for p in split(stock)] == [p.shape for p in split(lat)]
    direct, _, _ = load_latent("chain/clip_00003.safetensors", 0 + 1)
    assert torch.equal(direct["samples"][0], split(lat)[0])


def test_list_form_and_metadata(out_dirs):
    lat = av_latent(T, A, packed=False)
    path = save(lat, pin_frames=22, prompt="a cat", geiru_drop=True)["result"][0]
    with safe_open(path, "pt") as f:
        meta = f.metadata()
        assert set(f.keys()) == {"video", "audio"}
    assert meta == {"format": "h3_motion_context_av_v1", "pin_frames": "22", "prompt": "a cat", "geiru_drop": "17"}


def test_auto_numbered_saves(out_dirs):
    out, _ = out_dirs
    first = save(clip_index=0)["result"][0]
    second = save(clip_index=0)["result"][0]
    assert os.path.basename(first) == "clip_00001_.safetensors"
    assert os.path.basename(second) == "clip_00002_.safetensors"
    assert not [f for f in os.listdir(out / "chain") if f.endswith(".tmp")]


def test_clip_zero_loads_nothing(out_dirs):
    assert load_latent("chain", 0) == (None, 0, 1)


@pytest.mark.parametrize("kw, err", [
    (dict(geiru_drop=5), "Geiru drop is 0 or 17"),
    (dict(pin_frames=-1), "pin_frames is -1"),
])
def test_save_bad_labels(out_dirs, kw, err):
    with pytest.raises(ValueError, match=err):
        save(**kw)


def test_save_needs_audio(out_dirs):
    with pytest.raises(ValueError, match="no audio stream"):
        save({"samples": [split(av_latent(T, A))[0]]})
    with pytest.raises(ValueError, match="no audio stream"):
        save({"samples": split(av_latent(T, A))[0]})          # a plain video tensor
    with pytest.raises(ValueError, match="contains no streams"):
        save({"samples": []})
    with pytest.raises(ValueError, match="expected a MiniMax H3 AV latent"):
        save({"samples": 42})


def test_save_outside_output_is_refused(out_dirs):
    with pytest.raises(Exception, match="outside the output folder"):
        save(prefix="../evil/clip")


@pytest.mark.parametrize("path", ["../outside", "../output_evil", "/"])
def test_load_path_guards(out_dirs, path):
    out, _ = out_dirs
    evil = out.parent / "output_evil"
    evil.mkdir()
    (evil / "clip_00001.safetensors").write_bytes(b"x")
    (out.parent / "outside").mkdir()
    with pytest.raises(FileNotFoundError):
        load_latent(path, 1)


def test_under_root():
    root = os.path.realpath("/srv/output")
    assert io._under_root(root, "a/b") == os.path.join(root, "a", "b")
    assert io._under_root(root, "") is None
    assert io._under_root(root, "", "dflt") == os.path.join(root, "dflt")
    assert io._under_root(root, "../output2") is None
    assert io._under_root(root, ' "a" ') == os.path.join(root, "a")
    assert io._under_root(root, root) == root


def test_missing_clip_and_auto_numbered_hint(out_dirs):
    save(clip_index=0)
    with pytest.raises(FileNotFoundError, match="rename it to clip_00001.safetensors"):
        load_latent("chain", 1)
    with pytest.raises(FileNotFoundError, match="neither a file nor a folder"):
        load_latent("nope", 1)


def test_newest_file_wins_and_legacy_names(out_dirs):
    out, _ = out_dirs
    save(av_latent(T, A, video_offset=1.0), prefix="chain/a", clip_index=2)
    newer = save(av_latent(T, A, video_offset=2.0), prefix="chain/b", clip_index=2)["result"][0]
    os.utime(newer, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
    got, _, _ = load_latent("chain", 2)
    assert got["samples"][0].flatten()[0].item() == 2.0
    legacy = save(prefix="old/x", clip_index=1)["result"][0]
    os.replace(legacy, os.path.join(os.path.dirname(legacy), "x_clip007.safetensors"))
    assert load_latent("old", 7)[0] is not None


def test_input_folder(out_dirs):
    out, inp = out_dirs
    path = save(clip_index=1)["result"][0]
    os.replace(path, inp / "mine.safetensors")
    assert load_latent("mine.safetensors", 1, folder="input")[0] is not None
    with pytest.raises(FileNotFoundError):
        load_latent("../output/chain", 1, folder="input")
    with pytest.raises(ValueError, match="folder must be one of"):
        load_latent("mine.safetensors", 1, folder="temp")


def test_is_changed(out_dirs):
    cls = io.GeiruLoadLatent
    assert cls.IS_CHANGED("chain", 0) == "disabled"
    assert math.isnan(cls.IS_CHANGED("chain", 1))
    path = save()["result"][0]
    key = cls.IS_CHANGED("chain", 1)
    assert key.startswith(path + ":") and key.endswith(":owned")
    assert cls.IS_CHANGED("chain", 1, True).endswith(":owned:stock")
    os.utime(path, ns=(1, 1))
    assert cls.IS_CHANGED("chain", 1) != key


def test_wrong_file_contents(out_dirs):
    out, _ = out_dirs
    from safetensors.torch import save_file
    (out / "chain").mkdir()
    save_file({"latent_tensor": torch.zeros(1)}, str(out / "chain" / "clip_00001.safetensors"))
    with pytest.raises(ValueError, match="no video/audio streams"):
        load_latent("chain", 1)


def test_loaded_latent_does_not_hold_the_file(out_dirs):
    """P5 (kept): safetensors' load_file maps the file (0.8 does), so its tensors are the file. Load Latent's clone is
    the one real copy: without it, a re-roll couldn't overwrite the clip on Windows while it's loaded, and a write to
    the file would change the loaded latent."""
    save()
    lat = load_latent()[0]
    v, a = split(lat)
    before = v.clone()
    out, _ = out_dirs
    path = os.path.join(str(out), "chain", "clip_00001.safetensors")
    with open(path, "r+b") as f:                                     # overwrite the stored tensors in place
        n = int.from_bytes(f.read(8), "little")
        size = os.path.getsize(path) - 8 - n
        f.seek(8 + n)
        f.write(b"\xff" * size)
    assert torch.equal(v, before)
    os.remove(path)                                                  # and the file can go while it's loaded
    assert torch.equal(v, before)

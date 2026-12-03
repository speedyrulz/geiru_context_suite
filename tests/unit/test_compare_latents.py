"""tools/compare_latents.py: the A/B check for changes that must leave the output unchanged."""
import importlib.util

import pytest
import torch
from safetensors.torch import save_file

from _harness import REPO

spec = importlib.util.spec_from_file_location("compare_latents", REPO / "tools" / "compare_latents.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)


def write(path, video, audio, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"video": video, "audio": audio}, str(path), metadata={"format": "h3_motion_context_av_v1", **meta})
    return str(path)


@pytest.fixture
def pair():
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, 24, 12, 4, 6, generator=g), torch.randn(1, 8, 2, 65, generator=g)


def run(*argv):
    lines = []
    code = cl.main([str(a) for a in argv], out=lines.append)
    return code, "\n".join(lines)


def test_identical(tmp_path, pair):
    a = write(tmp_path / "a.safetensors", *pair)
    b = write(tmp_path / "b.safetensors", *pair, prompt="other")
    code, text = run(a, b)
    assert code == 0
    assert "video: identical" in text and "audio: identical" in text
    assert "metadata 'prompt' differs" in text


def test_different_reports_where(tmp_path, pair):
    v, a = pair
    v2 = v.clone()
    v2[:, :, 7:9] += 0.5
    code, text = run(write(tmp_path / "a.safetensors", v, a), write(tmp_path / "b.safetensors", v2, a))
    assert code == 1
    assert "video: DIFFERENT" in text and "max abs diff 0.5" in text and "time index 7..8" in text
    assert "audio: identical" in text


def test_tolerance(tmp_path, pair):
    v, a = pair
    pa = write(tmp_path / "a.safetensors", v, a)
    pb = write(tmp_path / "b.safetensors", v + 1e-6, a)
    assert run(pa, pb)[0] == 1
    code, text = run(pa, pb, "--atol", "1e-5")
    assert code == 0 and "within tolerance" in text


def test_shape_dtype_keys_and_missing(tmp_path, pair):
    v, a = pair
    pa = write(tmp_path / "a.safetensors", v, a)
    assert run(pa, write(tmp_path / "s.safetensors", v[:, :, :5].contiguous(), a))[0] == 1
    code, text = run(pa, write(tmp_path / "h.safetensors", v.half(), a))
    assert code == 1 and "dtypes differ" in text
    save_file({"video": v}, str(tmp_path / "k.safetensors"))
    assert run(pa, tmp_path / "k.safetensors")[0] == 2
    assert run(pa, tmp_path / "missing.safetensors")[0] == 2
    (tmp_path / "bad.safetensors").write_bytes(b"not a file")
    assert run(pa, tmp_path / "bad.safetensors")[0] == 2


def test_nan_handling(tmp_path, pair):
    v, a = pair
    v[0, 0, 0, 0, 0] = float("nan")
    pa = write(tmp_path / "a.safetensors", v, a)
    assert run(pa, write(tmp_path / "b.safetensors", v.clone(), a))[0] == 0
    v2 = v.clone()
    v2[0, 0, 0, 0, 0] = 0.0
    assert run(pa, write(tmp_path / "c.safetensors", v2, a), "--atol", "1")[0] == 1


def test_folders(tmp_path, pair):
    v, a = pair
    for name in ("clip_00001.safetensors", "clip_00002.safetensors"):
        write(tmp_path / "before" / name, v, a)
        write(tmp_path / "after" / name, v, a)
    code, text = run(tmp_path / "before", tmp_path / "after")
    assert code == 0 and "2 of 2 file(s) match" in text
    write(tmp_path / "after" / "clip_00002.safetensors", v + 1, a)
    assert run(tmp_path / "before", tmp_path / "after")[0] == 1
    write(tmp_path / "after" / "clip_00003.safetensors", v, a)
    code, text = run(tmp_path / "before", tmp_path / "after")
    assert code == 2 and "only in the second folder: clip_00003.safetensors" in text
    (tmp_path / "empty").mkdir()
    assert run(tmp_path / "before", tmp_path / "empty")[0] == 2

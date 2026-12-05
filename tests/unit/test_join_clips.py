"""Geiru Join Clips (F8): finding a chain's clips, the Context Trim cut, the sound on the whole video's timeline with
cross-faded joins, and whole joins written to an mp4 and read back."""
import os
from fractions import Fraction

import pytest
import torch

from _harness import load, logged

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
jc = load("geiru_join_clips")
io = load("geiru_latent_io")

FPS = 24
SR = 16000                      # 666.67 samples a frame: the rounding has to come out right
W, H = 64, 32


# ---------------------------------------------------------------- fakes: the chain's VAEs, and clips on disk

def colour(clip, t):
    """Clip's frame t: red marks the clip, green the frame, far enough apart to tell after two rounds of H.264."""
    return (50 * clip, 20 * t, 128)


class VideoVAE:
    """Decodes latent frame t to one flat picture (H3's own VAE makes several frames a latent; the join doesn't
    care). Its colour comes from the latent, so it shows which clip and frame it was."""
    def decode(self, latent):
        rgb = latent[0, :3, :, 0, 0].T                                    # [T, 3]
        img = rgb.view(1, -1, 1, 1, 3).expand(1, rgb.shape[0], H, W, 3) / 255.0
        return img.clone()                                                # [1, T, H, W, 3]: VAE Decode flattens it


class AudioVAE:
    """Decodes an audio latent [1, 1, S] to stereo sound [1, S, 2], one sample a step, at SR."""
    audio_sample_rate = SR

    def decode(self, latent):
        x = latent[0, 0]                                                  # [S]
        return torch.stack([x, -x], dim=-1).unsqueeze(0).clone()


def sound_of(clip, frames):
    """The fake sound of a clip: a quiet tone, its level marking the clip."""
    n = int(round(frames / FPS * SR))
    t = torch.arange(n, dtype=torch.float32) / SR
    return 0.02 * clip * torch.sin(2 * torch.pi * 440 * t)


def save_clip(out, n, frames=12, prefix="chain/clip", sound=True):
    """Clip n as Geiru Save Latent saves it."""
    video = torch.zeros(1, 4, frames, 2, 2)
    video[0, :3, :, 0, 0] = torch.tensor([colour(n, t) for t in range(frames)], dtype=torch.float32).T
    audio = sound_of(n, frames).view(1, 1, -1) if sound else torch.zeros(1, 1, 0)
    path = out / f"{prefix}_{n:05d}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    io._write_safetensors(str(path), {"video": video, "audio": audio})
    return path


def write_video(path, clip, frames=12, sound=True, level=None, fps=FPS, size=(W, H)):
    """A clip saved as a video (as VHS or Save Video would): marked frames, and the fake sound."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="mp4") as c:
        v = c.add_stream("libx264", rate=Fraction(fps))
        v.width, v.height, v.pix_fmt = size[0], size[1], "yuv420p"
        v.options = {"crf": "0"}
        a = c.add_stream("aac", rate=SR, layout="stereo") if sound else None
        for t in range(frames):
            img = np.empty((size[1], size[0], 3), np.uint8)
            img[:] = (level, level, level) if level is not None else colour(clip, t)
            f = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")    # untagged BT.601, as VHS
            f.pts, f.time_base = t, Fraction(1, fps)
            for p in v.encode(f):
                c.mux(p)
        for p in v.encode(None):
            c.mux(p)
        if a is not None:
            s = sound_of(clip, frames)
            arr = torch.stack([s, -s]).numpy()
            f = av.AudioFrame.from_ndarray(arr, format="fltp", layout="stereo")
            f.sample_rate, f.pts, f.time_base = SR, 0, Fraction(1, SR)
            for p in a.encode(f):
                c.mux(p)
            for p in a.encode(None):
                c.mux(p)


def read_back(path):
    """-> (colour of each frame, samples of sound, frame rate) of a joined video."""
    with av.open(path) as c:
        rate = c.streams.video[0].average_rate
        levels = [tuple(int(x) for x in f.to_ndarray(format="rgb24")[H // 2, W // 2]) for f in c.decode(video=0)]
    samples = 0
    with av.open(path) as c:
        if c.streams.audio:
            a = c.streams.audio[0]
            samples = sum(f.samples for f in c.decode(audio=0))
            if a.duration:                  # read to the length the file gives, as a player does: older PyAV (18)
                samples = min(samples, round(a.duration * a.time_base * a.rate))   # returns AAC's padding too
    return levels, samples, rate


def same_length(samples, n):
    """The sound is n samples long, give or take 1 ms: older FFmpeg (PyAV 18) times an mp4 in whole milliseconds."""
    return abs(samples - n) <= SR // 1000


def which(levels):
    """The (clip, frame) each colour came from (H.264 can be off by a little)."""
    return [(round(r / 50), round(g / 20)) for r, g, _ in levels]


def colours_close(levels, frames, tol=4):
    """Every joined frame within tol of the colour it was made with: a wrong colour matrix shows here."""
    worst = max(abs(a - b) for lv, (c, t) in zip(levels, frames) for a, b in zip(lv, colour(c, t)))
    assert worst <= tol, worst


def join(**kw):
    args = dict(clips="chain/clip", source="latents", overlap_frames=5, drop_last=2, fps=FPS, first_clip=0,
                last_clip=0, audio_blend_ms=0, filename_prefix="joined/take", crf=0, vae=VideoVAE(),
                audio_vae=AudioVAE())
    args.update(kw)
    return jc.GeiruJoinClips().join(**args)


def expected(clips, frames=12, held=3, drop=2):
    """(clip, frame) of every frame of a good join: the first keeps its front, the last its end."""
    out = []
    for k, n in enumerate(clips):
        head = 0 if k == 0 else held
        tail = 0 if k == len(clips) - 1 else drop
        out += [(n, t) for t in range(head, frames - tail)]
    return out


# ---------------------------------------------------------------- the sound

def test_sound_is_cut_on_the_whole_videos_timeline():
    """Each clip's kept sound starts where its kept frames start, and the lengths add up to the whole video's
    frames / fps exactly (16000 / 24 isn't a whole number of samples a frame)."""
    j = jc._SoundJoin(FPS, 0)
    waves = [torch.arange(9000, dtype=torch.float32).repeat(2, 1) + 100000 * k for k in range(3)]
    plan = [(0, 10), (3, 7), (3, 9)]                            # (head, keep) frames
    parts = [j.add(w, SR, head, keep, k == 2) for k, (w, (head, keep)) in enumerate(zip(waves, plan))]
    assert sum(p.shape[1] for p in parts) == round(26 / FPS * SR)
    frames = 0
    for k, (p, (head, keep)) in enumerate(zip(parts, plan)):
        n = round((frames + keep) / FPS * SR) - round(frames / FPS * SR)
        c0 = round(head / FPS * SR)
        assert p.shape == (2, n) and torch.equal(p, waves[k][:, c0:c0 + n])
        frames += keep


def test_sound_too_short_is_padded_with_silence_and_none_is_silence():
    j = jc._SoundJoin(FPS, 0)
    a = j.add(torch.ones(2, 100), SR, 0, 3, False)
    assert a.shape == (2, 2000) and a[:, :100].eq(1).all() and a[:, 100:].eq(0).all()
    b = j.add(None, SR, 0, 3, True)
    assert b.shape == (2, 2000) and b.eq(0).all()
    other = jc._SoundJoin(FPS, 0)
    other.add(torch.ones(2, 5), SR, 0, 1, False)
    with pytest.raises(ValueError, match="1 channels at 16000 Hz, the first clip's 2 at 16000 Hz"):
        other.add(torch.ones(1, 5), SR, 0, 1, True)


def test_joins_are_cross_faded_with_the_sound_the_cut_takes_away():
    """The clip before carries on past the join (its cut end), the clip after starts before it (its cut front):
    the cross-fade runs over both, so the length and the place of the join don't change."""
    blend_ms, frames = 40, 12
    a = torch.ones(2, round(frames / FPS * SR))                 # the clip before: all 1
    b = torch.full((2, round(frames / FPS * SR)), -1.0)         # the clip after: all -1
    j = jc._SoundJoin(FPS, blend_ms)
    first = j.add(a, SR, 0, 10, False)
    second = j.add(b, SR, 3, 9, True)
    whole = torch.cat([first, second], dim=1)
    seam = round(10 / FPS * SR)
    h = round(blend_ms / 2000 * SR)                             # 320 samples each side
    assert whole.shape[1] == round(19 / FPS * SR) and j.blends == 1
    assert whole[:, :seam - h].eq(1).all() and whole[:, seam + h:].eq(-1).all()
    w = jc._fade(2 * h)
    assert torch.allclose(whole[0, seam - h:seam + h], w * 1 + (1 - w) * -1)
    assert torch.allclose(w + w.flip(0), torch.ones(2 * h))      # the two fades always add up to 1
    assert whole[0, seam - 1] > 0 > whole[0, seam]               # the middle of the fade is on the join


def test_a_blend_is_only_as_wide_as_the_sound_there_is():
    """The clip after's cut front is only 1 frame of sound here (667 samples), the clip before's end 2: the fade is
    as wide as the narrower side allows, and blend_ms 0 or a missing side means a straight cut."""
    j = jc._SoundJoin(FPS, 500)                                  # 250 ms a side: far more than either has
    a = torch.ones(2, round(12 / FPS * SR))
    first = j.add(a, SR, 0, 10, False)
    second = j.add(-a, SR, 1, 11, True)
    whole = torch.cat([first, second], dim=1)
    seam = round(10 / FPS * SR)
    h = round(1 / FPS * SR)                                      # the clip after's cut front
    assert whole.shape[1] == round(21 / FPS * SR)
    assert whole[:, :seam - h].eq(1).all() and whole[:, seam + h:].eq(-1).all()
    assert not whole[:, seam - h:seam + h].eq(1).any()

    straight = jc._SoundJoin(FPS, 0)
    whole = torch.cat([straight.add(a, SR, 0, 10, False), straight.add(-a, SR, 3, 9, True)], dim=1)
    assert whole[:, :seam].eq(1).all() and whole[:, seam:].eq(-1).all() and straight.blends == 0


# ---------------------------------------------------------------- finding the clips

def test_finds_the_chains_latents_and_only_its_name(out_dirs):
    out, _ = out_dirs
    for n in (1, 2, 3):
        save_clip(out, n)
    save_clip(out, 1, prefix="chain/other")
    (out / "chain" / "clip_00004_.safetensors").write_bytes(b"x")        # an auto-numbered save, not a chain clip
    shown, files = jc._find_clips("chain/clip", "latents")
    assert shown == "chain/clip" and sorted(files) == [1, 2, 3]
    with pytest.raises(ValueError, match="'chain' has clips under 2 names \\(clip, other\\): add the name, e.g. chain/clip"):
        jc._find_clips("chain", "latents")
    shown, files = jc._find_clips("chain/other", "latents")
    assert sorted(files) == [1]


def test_finds_videos_and_prefers_the_one_with_sound(out_dirs):
    """VHS saves clip_00001.mp4 and, with sound, clip_00001-audio.mp4; Save Video saves clip_00001_.mp4."""
    out, _ = out_dirs
    d = out / "vids"
    d.mkdir()
    for f in ("clip_00001.mp4", "clip_00001-audio.mp4", "clip_00001.png", "clip_00002-audio.mp4", "clip_00002.mp4",
              "clip_00004_.mp4", "clip_00003.MOV", "notes.txt"):
        (d / f).write_bytes(b"x")
    _, files = jc._find_clips("vids", "videos")
    assert {n: os.path.basename(p) for n, p in files.items()} == {
        1: "clip_00001-audio.mp4", 2: "clip_00002-audio.mp4", 3: "clip_00003.MOV", 4: "clip_00004_.mp4"}


@pytest.mark.parametrize("clips,error", [
    ("../elsewhere/clip", "inside ComfyUI's output folder"),
    ("", "inside ComfyUI's output folder"),
    ("nowhere/clip", "there's no folder 'nowhere'"),
    ("chain/clap", "no Save Latent files .* for 'chain/clap'"),
])
def test_finding_refuses(out_dirs, clips, error):
    out, _ = out_dirs
    save_clip(out, 1)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        jc._find_clips(clips, "latents")


def test_pick_the_clips_to_join():
    files = {1: "a", 2: "b", 3: "c", 5: "e"}
    assert jc._pick(files, 0, 3, "latents", "x") == [1, 2, 3]
    assert jc._pick(files, 2, 3, "latents", "x") == [2, 3]
    with pytest.raises(FileNotFoundError, match="'x' has no clip 4, so the join would skip it"):
        jc._pick(files, 0, 0, "latents", "x")
    assert jc._pick(files, 0, 0, "videos", "x") == [1, 2, 3, 5]          # videos: numbered by run, gaps are fine
    with pytest.raises(ValueError, match="no clips 7-9 in 'x' \\(it has 1-5\\)"):
        jc._pick(files, 7, 9, "videos", "x")


# ---------------------------------------------------------------- whole joins

def test_join_the_saved_latents(out_dirs, caplog):
    """Each clip decoded with the chain's VAEs and cut like Context Trim: the first keeps its front, the last its
    end, the rest lose the held frames at the front and the redrawn ones at the end."""
    out, _ = out_dirs
    for n in (1, 2, 3):
        save_clip(out, n)
    caplog.set_level("INFO")
    res = join()
    path = res["result"][0]
    assert path == str(out / "joined" / "take_00001_.mp4")
    assert res["ui"] == {"images": [{"filename": "take_00001_.mp4", "subfolder": "joined", "type": "output"}],
                         "animated": (True,)}
    levels, samples, rate = read_back(path)
    assert which(levels) == expected([1, 2, 3])
    colours_close(levels, expected([1, 2, 3]))
    assert rate == FPS and same_length(samples, round(26 / FPS * SR))
    assert sorted(os.listdir(out / "joined")) == ["take_00001_.mp4"]           # nothing half-written left
    text = logged(caplog)
    assert "clip 2 (2 of 3): kept frames 3-9 of 12" in text
    assert "3 clips joined: 26 frames (1.1 s), 1.1 s of sound" in text
    # the next join gets its own file
    assert join(first_clip=2)["result"][0].endswith("take_00002_.mp4")


def test_join_a_part_of_the_chain(out_dirs):
    """first_clip / last_clip: the first and last clip joined keep their front and end."""
    out, _ = out_dirs
    for n in (1, 2, 3, 4):
        save_clip(out, n)
    levels, _, _ = read_back(join(first_clip=2, last_clip=3)["result"][0])
    assert which(levels) == expected([2, 3])


def test_join_with_cross_faded_sound(out_dirs, caplog):
    out, _ = out_dirs
    for n in (1, 2, 3):
        save_clip(out, n)
    caplog.set_level("INFO")
    _, samples, _ = read_back(join(audio_blend_ms=40)["result"][0])
    assert same_length(samples, round(26 / FPS * SR))                         # the same length as a straight cut
    assert "2 joins cross-faded" in logged(caplog)


def test_join_without_the_audio_vae_has_no_sound(out_dirs, caplog):
    out, _ = out_dirs
    for n in (1, 2):
        save_clip(out, n)
    levels, samples, _ = read_back(join(audio_vae=None)["result"][0])
    assert which(levels) == expected([1, 2]) and samples == 0
    assert "no audio_vae: the joined video has no sound" in caplog.text


def test_join_saved_videos_cut_here(out_dirs):
    """Videos not cut yet: cut here. The VHS file with sound is used, not the one without."""
    out, _ = out_dirs
    d = out / "vids"
    for n in (1, 2, 3):
        write_video(d / f"clip_{n:05d}-audio.mp4", n)
        write_video(d / f"clip_{n:05d}.mp4", n, sound=False, level=250)      # VHS's copy without sound
    levels, samples, rate = read_back(join(clips="vids/clip", source="videos", vae=None, audio_vae=None)["result"][0])
    assert which(levels) == expected([1, 2, 3]) and rate == FPS
    # read as BT.601 (untagged, as VHS saves), written as BT.709: off by twice the 8-bit rounding at most (a wrong
    # colour matrix is off by 10-30)
    colours_close(levels, expected([1, 2, 3]), tol=6)
    assert same_length(samples, round(26 / FPS * SR))


def test_join_trimmed_videos_as_they_are(out_dirs, caplog):
    """Already cut by Context Trim: nothing more comes off, and there's nothing to cross-fade over."""
    out, _ = out_dirs
    d = out / "vids"
    write_video(d / "clip_00007_.mp4", 1, frames=10)
    write_video(d / "clip_00009_.mp4", 2, frames=7)
    caplog.set_level("INFO")
    levels, samples, _ = read_back(join(clips="vids", source="trimmed videos", audio_blend_ms=40, vae=None)["result"][0])
    assert which(levels) == [(1, t) for t in range(10)] + [(2, t) for t in range(7)]
    assert same_length(samples, round(17 / FPS * SR)) and "cross-faded" not in logged(caplog)


def test_videos_use_their_own_frame_rate(out_dirs, caplog):
    out, _ = out_dirs
    for n in (1, 2):
        write_video(out / "vids" / f"clip_{n:05d}.mp4", n, fps=30)
    caplog.set_level("INFO")
    _, _, rate = read_back(join(clips="vids/clip", source="videos", vae=None)["result"][0])
    assert rate == 30 and "the videos are 30 fps: using that, not fps 24" in caplog.text


@pytest.mark.parametrize("kw,error", [
    ({"vae": None}, "decoding the saved latents needs the chain's video VAE"),
    ({"drop_last": 6}, "drop_last 6 is bigger than overlap_frames 5"),
    ({"overlap_frames": 13, "drop_last": 2}, "clip 2 has 12 frames: cutting 11 \\+ 2 leaves nothing"),
    ({"source": "films"}, "source is one of latents, videos, trimmed videos"),
    ({"filename_prefix": "../escape/take"}, "filename_prefix has to stay inside ComfyUI's output folder"),
])
def test_join_refuses(out_dirs, kw, error):
    out, _ = out_dirs
    for n in (1, 2, 3):
        save_clip(out, n)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        join(**kw)
    assert not os.path.exists(out / "joined") or not os.listdir(out / "joined")      # no half-written file


def test_clips_of_another_size_or_rate_are_refused(out_dirs):
    out, _ = out_dirs
    write_video(out / "a" / "clip_00001.mp4", 1)
    write_video(out / "a" / "clip_00002.mp4", 2, size=(48, 32))
    with pytest.raises(ValueError, match="a clip is 48x32, the first clip 64x32"):
        join(clips="a/clip", source="videos")
    write_video(out / "b" / "clip_00001.mp4", 1)
    write_video(out / "b" / "clip_00002.mp4", 2, fps=30)
    with pytest.raises(ValueError, match="clip_00002.mp4 is 30 fps, the first clip 24 fps"):
        join(clips="b/clip", source="videos")
    assert os.listdir(out / "joined") == []                             # no half-written file


def test_cancel_leaves_no_file(out_dirs):
    """ComfyUI's Cancel stops the join between frames; the file being written is removed."""
    import comfy.model_management as mm
    out, _ = out_dirs
    for n in (1, 2, 3):
        save_clip(out, n, frames=12)
    real = jc._interrupted
    calls = []

    def cancel_on_third():
        calls.append(1)
        if len(calls) == 3:
            mm.interrupt_current_processing(True)
        real()

    jc._interrupted = cancel_on_third
    try:
        with pytest.raises(mm.InterruptProcessingException):
            join()
    finally:
        jc._interrupted = real
        mm.interrupt_current_processing(False)
    assert os.listdir(out / "joined") == []


def test_join_again_when_a_clip_changes(out_dirs):
    """ComfyUI runs the node again (instead of showing the last join) once a clip is re-rolled, added or removed."""
    out, _ = out_dirs
    for n in (1, 2):
        save_clip(out, n)
    before = jc.GeiruJoinClips.IS_CHANGED("chain/clip", "latents")
    assert before == jc.GeiruJoinClips.IS_CHANGED("chain/clip", "latents")
    p = save_clip(out, 2)
    os.utime(p, ns=(os.stat(p).st_atime_ns, os.stat(p).st_mtime_ns + 10 ** 9))
    after = jc.GeiruJoinClips.IS_CHANGED("chain/clip", "latents")
    save_clip(out, 3)
    assert len({before, after, jc.GeiruJoinClips.IS_CHANGED("chain/clip", "latents")}) == 3
    nan = jc.GeiruJoinClips.IS_CHANGED("nowhere/clip", "latents")
    assert nan != nan                                                   # can't tell: always run


def test_decodes_with_comfyuis_own_vae_decode(out_dirs):
    """`from nodes import VAEDecode` has to reach ComfyUI's nodes.py (or its stub), not this pack's nodes.py."""
    import sys
    import _harness
    out, _ = out_dirs
    save_clip(out, 1)
    join()
    mod = sys.modules["nodes"]
    assert os.path.realpath(mod.__file__) != os.path.realpath(_harness.REPO / "nodes.py")
    want = _harness.COMFYUI_PATH if _harness.REAL_COMFY else str(_harness.STUBS)
    assert os.path.realpath(mod.__file__).startswith(os.path.realpath(want))

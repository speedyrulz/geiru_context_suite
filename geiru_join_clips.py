"""Geiru Join Clips.

Joins a chain's clips into one video file, cut with Geiru Context Trim's math, one clip at a time: only one clip's
frames are in memory, and each is written to the file as soon as it's cut. Replaces the sane_clown_combiner
workflow, which loads every clip at once.

Where the clips come from (`source`):
    latents          the chain's Geiru Save Latent files (clip_00001.safetensors, ...), decoded here with the
                     chain's video and audio VAE. The best source: each clip is whole (the final clip's end too,
                     which Context Trim cuts when the chain's length isn't known) and is compressed only once.
    videos           the clips' saved videos, not cut yet: cut here like Context Trim.
    trimmed videos   the clips' saved videos, already cut by Context Trim: joined as they are.

The cut, as in Context Trim (overlap_frames 39, drop_last 17): every clip but the first loses its first 22 frames
(the previous clip's, held), every clip but the last loses its last 17 (the next clip makes them again).

Sound is cut by the same frames on the whole video's timeline, so it can't drift from the picture however long the
chain. Each join can be cross-faded over a few milliseconds, made from the sound the cut takes away (the end of
the clip before, the start of the clip after), so the length and sync stay exactly the same.
"""

import logging
import os
import re
from fractions import Fraction

import torch

import folder_paths

from .geiru_latent_io import _st_load, _under_root
from .nodes import CATEGORY

WHO = "Geiru Join Clips"
SOURCES = ["latents", "videos", "trimmed videos"]
LATENT_FILE = re.compile(r"^(.+?)_(\d{5})\.safetensors$")      # Geiru Save Latent, clip_index > 0
VIDEO_FILE = re.compile(r"^(.+?)_(\d{5,})_?(-audio)?\.(mp4|mov|mkv|webm|m4v)$", re.IGNORECASE)   # VHS, Save Video


# ---------------------------------------------------------------- finding the clips

def _find_clips(clips, source):
    """The clips under ComfyUI's output folder. clips is a folder and file name ("h3_ref2va/clip", as in Save
    Latent or the video save node), or only the folder when one name is used in it. -> (shown name, {number: path})."""
    out = folder_paths.get_output_directory()
    p = _under_root(out, clips)
    if not p:
        raise ValueError(f"{WHO}: clips must name a folder (and file name) inside ComfyUI's output folder, "
                         "e.g. h3_ref2va/clip.")
    folder, name = (p, None) if os.path.isdir(p) else (os.path.dirname(p), os.path.basename(p))
    shown = os.path.relpath(p, out).replace(os.sep, "/")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{WHO}: there's no folder '{os.path.dirname(shown) or shown}' in ComfyUI's output "
                                "folder.")
    pattern = LATENT_FILE if source == "latents" else VIDEO_FILE
    found = {}
    for f in sorted(os.listdir(folder)):
        m = pattern.match(f)
        if not m or (name is not None and m.group(1) != name):
            continue
        files = found.setdefault(m.group(1), {})
        n = int(m.group(2))
        if source != "latents" and n in files and not m.group(3):
            continue                     # VHS saves clip_00001.mp4 and, with sound, clip_00001-audio.mp4: keep that
        files[n] = os.path.join(folder, f)
    what = "Save Latent files (name_00001.safetensors)" if source == "latents" else "videos (name_00001.mp4)"
    if not found:
        raise FileNotFoundError(f"{WHO}: no {what} for '{shown}' in ComfyUI's output folder.")
    if len(found) > 1:
        names = sorted(found)
        raise ValueError(f"{WHO}: '{shown}' has clips under {len(names)} names ({', '.join(names)}): add the "
                         f"name, e.g. {shown.rstrip('/')}/{names[0]}.")
    name, files = found.popitem()
    shown = os.path.relpath(os.path.join(folder, name), out).replace(os.sep, "/")
    return shown, files


def _pick(files, first_clip, last_clip, source, shown):
    """The numbers to join, in order: first_clip to last_clip (0 = the first / last there)."""
    nums = sorted(files)
    lo = int(first_clip) or nums[0]
    hi = int(last_clip) or nums[-1]
    picked = [n for n in nums if lo <= n <= hi]
    if not picked:
        raise ValueError(f"{WHO}: no clips {lo}-{hi} in '{shown}' (it has {nums[0]}-{nums[-1]}).")
    if source == "latents":                 # a chain's clips are numbered 1, 2, 3, ...: a gap would skip a clip
        missing = sorted(set(range(lo, hi + 1)) - set(picked))
        if missing:
            more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
            raise FileNotFoundError(f"{WHO}: '{shown}' has no clip {', '.join(map(str, missing[:5]))}{more}, so the "
                                    "join would skip it. Set first_clip / last_clip to join the clips around it.")
    return picked


# ---------------------------------------------------------------- one clip: frames and sound

class _Clip:
    """A clip's frame count and sound ([channels, samples] float, sample rate), and its frames from start to stop as
    H x W x 3 uint8 arrays, read only when they're written."""
    frames = 0
    rate = None                # the video file's own frame rate (videos)
    wave = None
    sr = None

    def read(self, start, stop):
        raise NotImplementedError


def _to_uint8(img):
    return (img[..., :3] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


class _LatentClip(_Clip):
    def __init__(self, path, vae, audio_vae):
        data = _st_load(path)
        if "video" not in data or "audio" not in data:
            raise ValueError(f"{WHO}: {os.path.basename(path)} has no video/audio streams. Was it saved by the stock "
                             "Save Latent node instead of Geiru Save Latent?")
        self.images = _decode_video(vae, data["video"])
        self.frames = int(self.images.shape[0])
        if audio_vae is not None:
            self.wave, self.sr = _decode_audio(audio_vae, data["audio"])

    def read(self, start, stop):
        for i in range(start, stop):
            yield _to_uint8(self.images[i])


def _decode_video(vae, video):
    """ComfyUI's own VAE Decode, as the chain's workflow decodes its clips."""
    from nodes import VAEDecode                       # ComfyUI's nodes.py, not this pack's
    return VAEDecode().decode(vae, {"samples": video})[0]


def _decode_audio(audio_vae, audio):
    """ComfyUI's own VAE Decode Audio. -> ([channels, samples], sample rate)."""
    from comfy_extras import nodes_audio
    out = nodes_audio.vae_decode_audio(audio_vae, {"samples": audio})
    return out["waveform"][0].float().cpu(), int(out["sample_rate"])


class _VideoClip(_Clip):
    """A saved video: its sound is read first (and its frames counted), the frames when they're written."""

    def __init__(self, path):
        import av
        self.path = path
        with av.open(path) as c:
            if not c.streams.video:
                raise ValueError(f"{WHO}: {os.path.basename(path)} has no picture.")
            vs = c.streams.video[0]
            self.rate = vs.average_rate or vs.guessed_rate
            a = c.streams.audio[0] if c.streams.audio else None
            chunks, n, to_float = [], 0, None
            for packet in c.demux(*([vs] + ([a] if a is not None else []))):
                if packet.stream is vs:
                    n += packet.size > 0                          # one picture per packet; the last is empty
                    continue
                for fr in packet.decode():
                    if to_float is None:                          # any sample format -> float, one row a channel
                        to_float = av.AudioResampler(format="fltp", layout=fr.layout, rate=fr.sample_rate)
                        self.sr = fr.sample_rate
                    chunks += [torch.from_numpy(f.to_ndarray().copy()) for f in to_float.resample(fr)]
            if to_float is not None:
                chunks += [torch.from_numpy(f.to_ndarray().copy()) for f in to_float.resample(None)]
            self.frames = n
            if chunks:
                self.wave = torch.cat(chunks, dim=1).float()

    def read(self, start, stop):
        import av
        with av.open(self.path) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i >= stop:
                    break
                if i >= start:
                    yield fr.to_ndarray(format="rgb24")


# ---------------------------------------------------------------- sound

class _SoundJoin:
    """Joins the clips' sound as they come. Each clip's sound is cut to exactly its kept frames, placed on the whole
    video's timeline (frames / fps, rounded once), so the sound can't drift from the picture. With blend_ms, each
    join is cross-faded over blend_ms, made from the sound the cut takes away: the end of the clip before carries on
    past the join, the start of the clip after begins before it. The length doesn't change."""

    def __init__(self, fps, blend_ms):
        self.fps = float(fps)
        self.blend_ms = max(0, int(blend_ms))
        self.sr = self.ch = None
        self.frames = 0          # picture frames joined so far
        self.held = None         # the end of the clip before's kept sound, kept back to blend with the next clip
        self.after = None        # the clip before's sound just after its kept part (cut off, used for the blend)
        self.blends = 0

    def _at(self, frames):
        return int(round(frames / self.fps * self.sr))

    def add(self, wave, sr, head, keep, last):
        """One clip's sound ([channels, samples], or None: silence), head = frames cut off its front, keep = frames
        kept. -> the sound to write now, [channels, samples]."""
        if self.sr is None:
            self.sr, self.ch = int(sr), int(wave.shape[0])
        n = self._at(self.frames + keep) - self._at(self.frames)      # samples for the kept frames
        self.frames += keep
        if wave is None:
            wave = torch.zeros(self.ch, 0)
        elif int(sr) != self.sr or int(wave.shape[0]) != self.ch:
            raise ValueError(f"{WHO}: a clip's sound is {wave.shape[0]} channels at {sr} Hz, the first clip's "
                             f"{self.ch} at {self.sr} Hz.")
        c0 = self._at(head) if head else 0
        kept = _fit(wave[:, c0:c0 + n], n)
        out = []
        if self.held is not None:
            reach = int(round(self.blend_ms / 2000.0 * self.sr))
            h = min(reach, self.held.shape[1], self.after.shape[1], c0, kept.shape[1], wave.shape[1] - c0)
            if self.held.shape[1] > h:
                out.append(self.held[:, :self.held.shape[1] - h])
            if h > 0:
                before = torch.cat([self.held[:, self.held.shape[1] - h:], self.after[:, :h]], dim=1)
                after = torch.cat([wave[:, c0 - h:c0], kept[:, :h]], dim=1)
                w = _fade(2 * h)
                out.append(before * w + after * (1.0 - w))
                kept = kept[:, h:]
                self.blends += 1
        self.held = self.after = None
        if last or self.blend_ms <= 0:
            out.append(kept)
        else:
            reach = min(int(round(self.blend_ms / 2000.0 * self.sr)), kept.shape[1])
            out.append(kept[:, :kept.shape[1] - reach])
            self.held = kept[:, kept.shape[1] - reach:]
            self.after = wave[:, c0 + n:c0 + n + reach]
        return torch.cat(out, dim=1) if out else torch.zeros(self.ch, 0)


def _fit(wave, n):
    """wave cut or padded with silence to n samples."""
    if wave.shape[1] >= n:
        return wave[:, :n]
    return torch.nn.functional.pad(wave, (0, n - wave.shape[1]))


def _fade(n):
    """1 -> 0 over n samples, a raised cosine: with its mirror it always adds up to 1."""
    t = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    return 0.5 * (1.0 + torch.cos(torch.pi * t))


# ---------------------------------------------------------------- the video file

class _Writer:
    """One mp4 (H.264 + AAC), written frame by frame. Opened on the first clip, which sets the size and sound."""

    def __init__(self, path, fps, crf):
        self.path, self.fps, self.crf = path, fps, int(crf)
        self.c = self.v = self.a = None
        self.size = None
        self.frames = self.samples = 0

    def open(self, width, height, sr, channels):
        import av
        self.size = (width, height)
        self.c = av.open(self.path, mode="w", format="mp4")
        rate = self.rate = Fraction(self.fps).limit_denominator(1001000)
        self.tb = 1 / rate
        self.v = self.c.add_stream("libx264" if "libx264" in av.codecs_available else "h264", rate=rate)
        self.v.width, self.v.height = width - width % 2, height - height % 2     # 4:2:0 needs even sides
        self.v.pix_fmt = "yuv420p"
        self.v.options = {"crf": str(self.crf)}
        for attr in ("color_primaries", "color_trc", "colorspace"):           # BT.709, as ComfyUI's Save Video
            try:
                setattr(self.v.codec_context, attr, 1)
            except Exception:
                pass
        if sr:
            self.layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(channels, "stereo")
            self.a = self.c.add_stream("aac", rate=int(sr), layout=self.layout)
            self.sr = int(sr)

    def frame(self, img):
        import av
        if (img.shape[1], img.shape[0]) != self.size:
            raise ValueError(f"{WHO}: a clip is {img.shape[1]}x{img.shape[0]}, the first clip "
                             f"{self.size[0]}x{self.size[1]}. Every clip has to be the same size.")
        img = img[:self.v.height, :self.v.width]
        f = av.VideoFrame.from_ndarray(img if img.flags["C_CONTIGUOUS"] else img.copy(), format="rgb24")
        f = f.reformat(format="yuv420p", dst_colorspace=1)                   # BT.709
        f.pts, f.time_base = self.frames, self.tb
        for packet in self.v.encode(f):
            self.c.mux(packet)
        self.frames += 1

    def sound(self, wave):
        import av
        if self.a is None or wave.shape[1] == 0:
            return
        arr = wave[:, :].float().clamp(-1, 1).contiguous().numpy()
        f = av.AudioFrame.from_ndarray(arr, format="fltp", layout=self.layout)
        f.sample_rate, f.pts, f.time_base = self.sr, self.samples, Fraction(1, self.sr)
        for packet in self.a.encode(f):
            self.c.mux(packet)
        self.samples += wave.shape[1]

    def close(self):
        if self.c is None:
            return
        for packet in self.v.encode(None):
            self.c.mux(packet)
        if self.a is not None:
            for packet in self.a.encode(None):
                self.c.mux(packet)
        self.c.close()
        self.c = None

    def abandon(self):
        try:
            if self.c is not None:
                self.c.close()
        except Exception:
            pass
        self.c = None


def _secs(s):
    s = float(s)
    return f"{int(s // 60)} min {s % 60:04.1f} s" if s >= 60 else f"{s:.1f} s"


def _interrupted():
    import comfy.model_management
    comfy.model_management.throw_exception_if_processing_interrupted()


# ---------------------------------------------------------------- the node

class GeiruJoinClips:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_TOOLTIPS = ("The joined video's file.",)
    FUNCTION = "join"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Joins a chain's clips into one video, cut like Geiru Context Trim: one clip at a time, straight into the "
        "file, so a long chain doesn't need the RAM for every frame. Best from the chain's saved latents (each clip "
        "whole, compressed once), decoded with the chain's video and audio VAE. Saved videos work too.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clips": ("STRING", {
                    "default": "h3_ref2va/clip",
                    "tooltip": "The chain's clips under ComfyUI's output folder: the folder and file name, the same "
                               "as Geiru Save Latent's filename_prefix (latents) or the video save node's (videos). "
                               "Only the folder is enough when its clips all have one name."}),
                "source": (SOURCES, {
                    "default": "latents",
                    "tooltip": "latents: the Save Latent files, decoded here with vae and audio_vae (best: every "
                               "clip whole, and compressed only once). videos: saved videos not cut yet, cut here. "
                               "trimmed videos: saved videos already cut by Context Trim, joined as they are. "
                               "Videos are numbered by run, not by clip: delete the re-rolls you didn't keep."}),
                "overlap_frames": ("INT", {
                    "default": 39, "min": 0, "max": 4096,
                    "tooltip": "The chain's overlap, same as Geiru Context head_frames and Context Trim (39)."}),
                "drop_last": ("INT", {
                    "default": 17, "min": 0, "max": 4096, "step": 17,
                    "tooltip": "Same as Geiru Context drop_last (17): this many frames come off the end of every clip "
                               "but the last, and overlap_frames - drop_last (22) off the front of every clip but "
                               "the first. Not used for trimmed videos."}),
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                    "tooltip": "The chain's frame rate (latents). Videos use their own."}),
                "first_clip": ("INT", {
                    "default": 0, "min": 0, "max": 99999,
                    "tooltip": "The first clip to join: its number in the file name. 0 = the first one there."}),
                "last_clip": ("INT", {
                    "default": 0, "min": 0, "max": 99999,
                    "tooltip": "The last clip to join. 0 = the last one there. The first and last clip joined keep "
                               "their front and end."}),
                "audio_blend_ms": ("INT", {
                    "default": 40, "min": 0, "max": 500,
                    "tooltip": "Cross-fade the sound over this long at each join, so it doesn't click. Made from "
                               "the sound the cut takes away, so the length and sync don't change. 0 = a straight "
                               "cut. Trimmed videos have nothing to fade over: always a straight cut."}),
                "filename_prefix": ("STRING", {
                    "default": "geiru_joined/joined",
                    "tooltip": "Folder and name of the joined video under ComfyUI's output folder."}),
                "crf": ("INT", {
                    "default": 19, "min": 0, "max": 51,
                    "tooltip": "H.264 quality: lower is better and bigger. 19 is close to the clips."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "The chain's video VAE (latents)."}),
                "audio_vae": ("VAE", {"tooltip": "The chain's audio VAE (latents). Without it, no sound."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, clips, source, **kw):
        """Join again when a clip is re-rolled, added or removed."""
        try:
            _, files = _find_clips(clips, source)
            return ";".join(f"{n}:{os.path.basename(p)}:{os.stat(p).st_mtime_ns}" for n, p in sorted(files.items()))
        except Exception:
            return float("NaN")

    def join(self, clips, source, overlap_frames, drop_last, fps, first_clip, last_clip, audio_blend_ms,
             filename_prefix, crf, vae=None, audio_vae=None):
        if source not in SOURCES:
            raise ValueError(f"{WHO}: source is one of {', '.join(SOURCES)}, got {source!r}.")
        overlap, drop = int(overlap_frames), int(drop_last)
        held = overlap - drop
        if source != "trimmed videos" and (drop < 0 or held < 0):
            raise ValueError(f"{WHO}: drop_last {drop} is bigger than overlap_frames {overlap}.")
        if source == "latents" and vae is None:
            raise ValueError(f"{WHO}: decoding the saved latents needs the chain's video VAE: connect vae (and "
                             "audio_vae for the sound).")
        if source == "trimmed videos":
            held = drop = 0
        shown, files = _find_clips(clips, source)
        picked = _pick(files, first_clip, last_clip, source, shown)
        if source == "latents" and audio_vae is None:
            logging.warning(f"[{WHO}] no audio_vae: the joined video has no sound")

        out_dir = folder_paths.get_output_directory()
        try:
            folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
            if not _under_root(out_dir, folder):
                raise ValueError("outside")
        except Exception:
            raise ValueError(f"{WHO}: filename_prefix has to stay inside ComfyUI's output folder.") from None
        os.makedirs(folder, exist_ok=True)
        fname = f"{name}_{counter:05}_.mp4"
        path = os.path.join(folder, fname)
        tmp = os.path.join(folder, f".{fname}.tmp")
        logging.info(f"[{WHO}] joining {len(picked)} clips of '{shown}' ({source}, clips {picked[0]}-{picked[-1]})")

        try:
            import comfy.utils
            bar = comfy.utils.ProgressBar(len(picked))
        except Exception:
            bar = None
        writer = sound = None
        rate = None
        try:
            for k, n in enumerate(picked):
                _interrupted()
                clip = (_LatentClip(files[n], vae, audio_vae) if source == "latents" else _VideoClip(files[n]))
                if source != "latents":
                    if not clip.rate:
                        raise ValueError(f"{WHO}: {os.path.basename(files[n])} has no frame rate.")
                    if rate is None:
                        rate = clip.rate
                        if abs(float(rate) - float(fps)) > 0.01:
                            logging.info(f"[{WHO}] the videos are {float(rate):g} fps: using that, not fps "
                                         f"{float(fps):g}")
                    elif abs(float(clip.rate) - float(rate)) > 0.01:
                        raise ValueError(f"{WHO}: {os.path.basename(files[n])} is {float(clip.rate):g} fps, the "
                                         f"first clip {float(rate):g} fps.")
                first, last = k == 0, k == len(picked) - 1
                head = 0 if first else held
                tail = 0 if last else drop
                keep = clip.frames - head - tail
                if keep <= 0:
                    raise ValueError(f"{WHO}: clip {n} has {clip.frames} frames: cutting {head} + {tail} leaves "
                                     "nothing.")
                if writer is None:
                    sample = next(clip.read(0, 1))
                    use_fps = rate if rate is not None else Fraction(round(float(fps) * 1000), 1000)   # 23.976 too
                    writer = _Writer(tmp, use_fps, crf)
                    writer.open(sample.shape[1], sample.shape[0], clip.sr if clip.wave is not None else None,
                                int(clip.wave.shape[0]) if clip.wave is not None else 0)
                    sound = _SoundJoin(float(use_fps), audio_blend_ms if source != "trimmed videos" else 0)
                    if writer.a is None and source != "latents":
                        logging.warning(f"[{WHO}] {os.path.basename(files[n])} has no sound: the joined video has "
                                        "none")
                wave = None
                if writer.a is not None:
                    if clip.wave is None:
                        logging.warning(f"[{WHO}] clip {n} has no sound: silence in its place")
                    wave = sound.add(clip.wave, clip.sr if clip.wave is not None else writer.sr, head, keep, last)
                _write(writer, clip, head, keep, wave)
                logging.info(f"[{WHO}] clip {n} ({k + 1} of {len(picked)}): kept frames {head}-{head + keep - 1} "
                             f"of {clip.frames}")
                del clip
                if bar is not None:
                    bar.update(1)
            writer.close()
            os.replace(tmp, path)
        except BaseException:
            if writer is not None:
                writer.abandon()
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        secs = writer.frames / float(writer.rate)
        blends = f", {sound.blends} joins cross-faded" if sound and sound.blends else ""
        sound_note = f", {_secs(writer.samples / writer.sr)} of sound{blends}" if writer.a is not None else ", no sound"
        logging.info(f"[{WHO}] {len(picked)} clips joined: {writer.frames} frames ({_secs(secs)}){sound_note} -> {path}")
        return {"ui": {"images": [{"filename": fname, "subfolder": subfolder, "type": "output"}],
                       "animated": (True,)},
                "result": (path,)}


def _write(writer, clip, head, keep, wave):
    """The clip's kept frames, with its sound handed to the file alongside (so the two stay interleaved)."""
    done = 0                                          # samples of this clip's sound written
    total = 0 if wave is None else int(wave.shape[1])
    start_frames = writer.frames
    for i, img in enumerate(clip.read(head, head + keep)):
        writer.frame(img)
        if total and (i % 12 == 11):
            upto = min(total, int(round((writer.frames - start_frames) / float(writer.rate) * writer.sr)))
            if upto > done:
                writer.sound(wave[:, done:upto])
                done = upto
        if i % 32 == 31:
            _interrupted()
    if writer.frames - start_frames != keep:
        raise ValueError(f"{WHO}: a clip gave {writer.frames - start_frames} of its {keep} frames: is its file "
                         "complete?")
    if total > done:
        writer.sound(wave[:, done:])


NODE_CLASS_MAPPINGS = {"GeiruJoinClips": GeiruJoinClips}
NODE_DISPLAY_NAME_MAPPINGS = {"GeiruJoinClips": "Geiru Join Clips"}

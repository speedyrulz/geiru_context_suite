"""Geiru Context Trim.

Cuts a decoded clip so the clips of a Geiru Context chain join back to
back, picture and sound together.

With overlap 39 / drop_last 17, each clip's first 39 frames line up with
the previous clip's last 39. Its first 22 are the previous clip's frames
(held), and the previous clip's last 17 get redrawn by this clip. So:

    every clip but the first   drop its first 22 frames (the held ones)
    every clip but the last    drop its last 17 frames (the next clip redraws them)

A chain that runs until Stop has no known last clip: leave last_shot at 0
and every clip's end is cut. tail_images / tail_audio carry the cut end, so
the final clip's ending can be added once the chain stops.

Audio is cut by the same durations. The kept sound is set to exactly
frames / fps (a long tail truncated, a short one padded with silence):
H3 rounds its audio grid to the nearest 40 Hz step, so each clip is off
by about 8 ms and that adds up down a chain. That part follows the Trim
node in NikoDemon80's ComfyUI-H3-Motion-Context (GPL-3.0).
"""

import logging

import torch

from .nodes import CATEGORY

WHO = "Geiru Context Trim"


class GeiruH3ContextTrimExperimental:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio", "head_trimmed", "tail_trimmed", "tail_images", "tail_audio")
    OUTPUT_TOOLTIPS = (
        "The clip, cut to join the clips before and after it.",
        "Its sound, cut to the same frames.",
        "Frames cut off the front.",
        "Frames cut off the end.",
        "The clip's last drop_last frames: what comes off the end of every clip but the last. Save the "
        "latest one; once a chain of unknown length stops, add it after the final clip.",
        "The sound of tail_images.",
    )
    FUNCTION = "trim"
    DESCRIPTION = (
        "Cuts a decoded clip of a Geiru Context chain so the clips join back to back: drops the held "
        "frames (overlap_frames - drop_last, e.g. 22) off the front of every clip but the first, and "
        "drop_last (e.g. 17) off the end of every clip but the last. Sound is cut to match. Connect "
        "shot_number so it knows the first and last clip. last_shot 0 = not known (a chain that runs "
        "until Stop): every end is cut, and tail_images / tail_audio hold it for the final clip."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "overlap_frames": ("INT", {
                    "default": 39, "min": 0, "max": 4096,
                    "tooltip": "The chain's overlap, same as Geiru Context head_frames (39)."}),
                "drop_last": ("INT", {
                    "default": 17, "min": 0, "max": 4096, "step": 17,
                    "tooltip": "Same as Geiru Context drop_last (17). This many frames come off the END of "
                               "every clip but the last; overlap_frames - drop_last (22) come off the "
                               "FRONT of every clip but the first."}),
                "first_shot": ("INT", {
                    "default": 1, "min": -9999, "max": 99999,
                    "tooltip": "Number of the first clip. Its front is kept. Needs shot_number."}),
                "last_shot": ("INT", {
                    "default": 0, "min": -9999, "max": 99999,
                    "tooltip": "Number of the last clip: its end is kept. 0 = not known (a chain that runs "
                               "until Stop): every clip's end is cut, and tail_images / tail_audio hold it. "
                               "Needs shot_number."}),
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                    "tooltip": "Frame rate, to turn frames into sound duration. Match Create Video."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Decoded sound for the same clip. Cut to match."}),
                "shot_number": ("INT", {
                    "forceInput": True,
                    "tooltip": "Your Shot Counter's shot_number. Without it both ends are always cut."}),
            },
        }

    def trim(self, images, overlap_frames, drop_last, first_shot, last_shot, fps, audio=None,
             shot_number=None):
        overlap, drop = int(overlap_frames), int(drop_last)
        held = overlap - drop
        if drop < 0 or held < 0:
            raise ValueError(f"{WHO}: drop_last {drop} is bigger than overlap_frames {overlap}.")
        is_first = is_last = False
        first, last = int(first_shot), int(last_shot)
        if shot_number is not None:
            shot = int(shot_number)
            # last_shot 0: not known. Only the last clip itself keeps its end; one after it is a middle clip
            # (keeping its end too would repeat drop_last frames at every join from there on).
            is_first, is_last = shot <= first, last != 0 and shot == last
            where = "first clip" if is_first else ("last clip" if is_last else "middle clip")
            logging.info(f"[{WHO}] shot {shot} of {first}..{last if last else '?'}: {where}")
            if last != 0 and shot > last:
                logging.warning(f"[{WHO}] shot {shot} is past last_shot {last}, so its end is cut. Shot {last} kept "
                      f"its end, and the join after it repeats {drop} frames. Raise last_shot, or set it to 0 "
                      "when the chain's length isn't known.")
        else:
            logging.info(f"[{WHO}] no shot_number: cutting both ends (connect your Shot Counter so the first "
                  "and last clip keep theirs)")
        head = 0 if is_first else held
        tail = 0 if is_last else drop

        total = int(images.shape[0])
        keep = total - head - tail
        if keep <= 0:
            raise ValueError(f"{WHO}: cutting {head} + {tail} frames leaves nothing of a {total}-frame clip.")
        out_images = images[head:total - tail]
        end = min(drop, total - head)              # the clip's end: cut here unless this is the last clip
        tail_images = images[total - end:]

        out_audio = tail_audio = audio
        note = ""
        if audio is not None:
            sr = int(audio["sample_rate"])
            if int(round(head / float(fps) * sr)) >= int(audio["waveform"].shape[-1]):
                raise ValueError(f"{WHO}: cutting {head} frames of sound leaves nothing. Check fps.")
            out_audio, pad = _sound(audio, head, keep, fps)
            tail_audio, _ = _sound(audio, total - end, end, fps)
            want = int(out_audio["waveform"].shape[-1])
            note = f"; sound {want / sr:.4f}s for {keep / float(fps):.4f}s of picture"
            if pad:
                note += f", sound padded {pad} samples of silence"
        logging.info(f"[{WHO}] kept frames {head}..{total - tail - 1} of {total} (cut {head} off the front, "
              f"{tail} off the end){note}")
        return (out_images, out_audio, head, tail, tail_images, tail_audio)


def _sound(audio, start, frames, fps):
    """The sound of `frames` frames from frame `start`, exactly frames / fps long (padded with silence if the
    clip's sound runs out). Returns (audio, samples padded)."""
    sr = int(audio["sample_rate"])
    cut = int(round(start / float(fps) * sr))
    want = int(round(frames / float(fps) * sr))
    waveform = audio["waveform"][..., cut:cut + want]
    pad = want - int(waveform.shape[-1])
    if pad > 0:
        waveform = torch.nn.functional.pad(waveform, (0, pad))
    return {"waveform": waveform, "sample_rate": sr}, max(pad, 0)


NODE_CLASS_MAPPINGS = {"GeiruH3ContextTrimExperimental": GeiruH3ContextTrimExperimental}
NODE_DISPLAY_NAME_MAPPINGS = {"GeiruH3ContextTrimExperimental": "Geiru Context Trim"}

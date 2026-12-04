# Geiru Save Latent / Geiru Load Latent.
# Copies of NikoDemon80's H3 Motion Context Save Latent and Load Latent
# (https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context, GPL-3.0,
# commit 81f782e), renamed. Same file format, so files saved here load in
# Motion Context's nodes and the other way round.

import gc
import logging
import os

import folder_paths

try:
    from safetensors.torch import load_file as _st_load, save_file as _st_save
except ImportError:
    _st_load = _st_save = None

_LOG = logging.getLogger("geiru_latent_io")
CATEGORY = "Geiru Context Suite"
GEIRU_FRAMES = 17
LATENT_FOLDERS = ("output", "input")


def _streams_from_latent(latent):
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError("Geiru Save Latent: expected a MiniMax H3 AV latent "
                         "(a nested video/audio pair), got %r" % type(samples))
    if not parts:
        raise ValueError("Geiru Save Latent: AV latent contains no streams")
    return parts


def _drop_frames(geiru_drop):
    if geiru_drop is None or geiru_drop is False:
        return 0
    if geiru_drop is True:
        return GEIRU_FRAMES
    value = int(geiru_drop)
    if value not in (0, GEIRU_FRAMES):
        raise ValueError("Geiru Save Latent: Geiru drop is 0 or %d frames, "
                         "got %d." % (GEIRU_FRAMES, value))
    return value


def _under_root(root, path, default=""):
    """Resolve `path` (relative to `root`, or absolute) inside the folder `root`: the real path, or None if it is
    empty or would land outside. Real paths (so links can't lead out), the platform's case rules, and a separator
    after the folder name (so ../output_x is outside). The pack's one folder check: Load / Save Latent, Clown Chain
    and the Shot Counter all use it."""
    root = os.path.realpath(root)
    p = (path or "").strip().strip('"').strip("'") or default
    if not p:
        return None
    resolved = os.path.realpath(p if os.path.isabs(p) else os.path.join(root, p))
    r, c = os.path.normcase(root), os.path.normcase(resolved)
    if c != r and not c.startswith(r.rstrip(os.sep) + os.sep):
        return None
    return resolved


def _resolve_input_latent(path):
    c = _under_root(folder_paths.get_input_directory(), path)
    if not c:
        raise FileNotFoundError("Geiru Load Latent: path must name a file "
                                "inside the ComfyUI input folder.")
    if not os.path.isfile(c):
        raise FileNotFoundError("Geiru Load Latent: no latent file %r in the "
                                "ComfyUI input folder." % (path or "").strip())
    return c


def _resolve_latent_path(path, clip_index=0, folder="output"):
    if folder == "input":
        return _resolve_input_latent(path)
    if folder != "output":
        raise ValueError("Geiru Load Latent: folder must be one of %s, got %r."
                         % (", ".join(LATENT_FOLDERS), folder))
    c = _under_root(folder_paths.get_output_directory(), path, "h3_context")
    if not c:
        raise FileNotFoundError("Geiru Load Latent: path must stay inside the "
                                "ComfyUI output folder.")
    if os.path.isfile(c):
        return c
    if os.path.isdir(c):
        idx = int(clip_index)
        if idx <= 0:
            raise FileNotFoundError("Geiru Load Latent: clip_index 0 does not "
                                    "load a file.")
        endings = ("_%05d.safetensors" % idx, "_clip%03d.safetensors" % idx)
        files = [os.path.join(c, f) for f in os.listdir(c) if f.endswith(endings)]
        if not files:
            near = [f for f in os.listdir(c)
                    if f.endswith("_%05d_.safetensors" % idx)]
            hint = ""
            if near:
                hint = (" Found %s, an auto-numbered save (trailing underscore "
                        "= numbered by run). If it really is clip %d, rename it "
                        "to %s" % (near[0], idx,
                                   near[0].replace("_%05d_" % idx, "_%05d" % idx)))
            raise FileNotFoundError("Geiru Load Latent: no saved latent for "
                                    "clip %d (no *_%05d.safetensors in %s).%s"
                                    % (idx, idx, c, hint))
        return max(files, key=os.path.getmtime)
    raise FileNotFoundError("Geiru Load Latent: %r is neither a file nor a "
                            "folder under the ComfyUI output directory."
                            % ((path or "").strip() or "h3_context"))


def _write_safetensors(path, tensors, metadata=None):
    # same format label as Motion Context, so either pack can read the file
    labels = {"format": "h3_motion_context_av_v1"}
    labels.update({str(k): str(v) for k, v in (metadata or {}).items()})
    tmp = path + ".tmp"
    try:
        _st_save(tensors, tmp, metadata=labels)
        try:
            os.replace(tmp, path)
        except OSError:
            gc.collect()
            os.replace(tmp, path)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


class GeiruSaveLatent:
    """Copy of H3 Motion Context Save Latent (NikoDemon80)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "The sampler's output, the same one you decode."}),
                "filename_prefix": ("STRING", {
                    "default": "h3_context/clip",
                    "tooltip": "Folder and name under ComfyUI's output folder. "
                               "Keep every clip of a chain in one folder."}),
                "clip_index": ("INT", {
                    "default": 1, "min": 0, "max": 9999, "step": 1,
                    "tooltip": "Which clip of the chain this is, starting at 1. "
                               "Re-rolling a clip overwrites its own file. "
                               "0 saves a new file every run, outside any chain."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("latent_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ("Saves this clip so the next one can continue from it. Copy of "
                   "H3 Motion Context Save Latent by NikoDemon80.")

    def save(self, latent, filename_prefix, clip_index=0, pin_frames=None,
             prompt=None, geiru_drop=None):
        if _st_save is None:
            raise RuntimeError("Geiru Save Latent: safetensors is not available.")
        parts = _streams_from_latent(latent)
        if len(parts) < 2:
            raise ValueError("Geiru Save Latent: latent has no audio stream; wire "
                             "the sampler output of an H3 AV graph.")
        video = parts[0].cpu().contiguous()
        audio = parts[1].cpu().contiguous()
        folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        if int(clip_index) > 0:
            path = os.path.join(folder, "%s_%05d.safetensors" % (filename, int(clip_index)))
        else:
            path = os.path.join(folder, "%s_%05d_.safetensors" % (filename, counter))
        labels = {}
        if pin_frames is not None:
            if int(pin_frames) < 0:
                raise ValueError("Geiru Save Latent: pin_frames is %d; wire it from "
                                 "Motion Context's trim_frames." % int(pin_frames))
            labels["pin_frames"] = int(pin_frames)
        if prompt is not None:
            labels["prompt"] = str(prompt)
        if geiru_drop is not None:
            labels["geiru_drop"] = _drop_frames(geiru_drop)
        _write_safetensors(path, {"video": video, "audio": audio}, labels)
        _LOG.info("Geiru Save Latent: saved AV latent to %s (video %s, audio %s)",
                  path, tuple(video.shape), tuple(audio.shape))
        print("[Geiru Save Latent] saved %s" % path)
        subfolder = os.path.relpath(os.path.dirname(path), folder_paths.get_output_directory())
        subfolder = "" if subfolder == "." else subfolder.replace(os.sep, "/")
        return {"ui": {"latents": [{"filename": os.path.basename(path),
                                    "subfolder": subfolder, "type": "output"}]},
                "result": (path,)}


class GeiruLoadLatent:
    """Copy of H3 Motion Context Load Latent (NikoDemon80)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_path": ("STRING", {
                    "default": "h3_context",
                    "tooltip": "The chain folder, or one saved file, under ComfyUI's "
                               "output folder. Use the same folder as Save Latent."}),
                "clip_index": ("INT", {
                    "default": 0, "min": 0, "max": 9999, "step": 1,
                    "tooltip": "The clip to continue from. 0 on the first clip, "
                               "which loads nothing."}),
            },
            "optional": {
                "stock_format": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Off: only for Motion Context's context_latent. On: a "
                               "standard H3 latent that stock nodes accept."}),
                "folder": (list(LATENT_FOLDERS), {
                    "default": "output",
                    "tooltip": "output: the normal chain folder. input: one file in "
                               "ComfyUI's input folder."}),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("LATENT", "clip_index", "shot")
    OUTPUT_TOOLTIPS = (
        "Into Motion Context's context_latent. Empty on the first clip.",
        "The clip being continued from. 0 on the first clip.",
        "The clip being made, starting at 1.",
    )
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Loads the previous clip for Motion Context. Copy of H3 Motion "
                   "Context Load Latent by NikoDemon80.")

    @classmethod
    def IS_CHANGED(cls, latent_path, clip_index=0, stock_format=False, folder="output"):
        if int(clip_index) <= 0:
            return "disabled"
        try:
            p = _resolve_latent_path(latent_path, clip_index, folder)
            return "%s:%d:owned" % (p, os.stat(p).st_mtime_ns) + (":stock" if stock_format else "")
        except Exception:
            return float("NaN")

    def load(self, latent_path, clip_index=0, stock_format=False, folder="output"):
        index = max(0, int(clip_index))
        shot = index + 1
        if index <= 0:
            return (None, index, shot)
        if _st_load is None:
            raise RuntimeError("Geiru Load Latent: safetensors is not available.")
        path = _resolve_latent_path(latent_path, clip_index, folder)
        data = _st_load(path)
        if "video" not in data or "audio" not in data:
            raise ValueError("Geiru Load Latent: %s has no video/audio streams. Was "
                             "it saved by the stock Save Latent node instead?" % path)
        # safetensors maps the file: these clones are the one real copy, and they let the file be overwritten
        # (a re-roll) or deleted while the latent is in use, Windows included
        video = data.pop("video").contiguous().clone()
        audio = data.pop("audio").contiguous().clone()
        print("[Geiru Load Latent] loaded %s" % path)
        if stock_format:
            import comfy.nested_tensor
            return ({"samples": comfy.nested_tensor.NestedTensor((video, audio))}, index, shot)
        return ({"samples": [video, audio]}, index, shot)


NODE_CLASS_MAPPINGS = {
    "GeiruSaveLatent": GeiruSaveLatent,
    "GeiruLoadLatent": GeiruLoadLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GeiruSaveLatent": "Geiru Save Latent",
    "GeiruLoadLatent": "Geiru Load Latent",
}

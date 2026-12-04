"""Stub of comfy.quant_ops. `ck` stands in for comfy_kitchen with only the names the pack looks for: there are no
kernels here, so the rope path is only tested against real ComfyUI."""
import types


def _no_kernel(*args, **kwargs):
    raise NotImplementedError("the stub has no comfy_kitchen kernels; the rope path is tested against real ComfyUI")


ck = types.SimpleNamespace(rms_rope_split_half=_no_kernel, rms_rope_split_half_=_no_kernel)

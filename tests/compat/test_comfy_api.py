"""ComfyUI compatibility: the ComfyUI internals the pack relies on are still there, with the parameters it passes.

Runs only against a real ComfyUI checkout (COMFYUI_PATH). CI runs it on the pinned commit (blocking) and on master
(early warning). A failure here names the API that moved; see docs/UPDATE_PLAN.md, R5.
"""
import importlib.util
import inspect
import os

import pytest
import torch
from torch import nn

from _harness import STUBS, load, make_patcher

pytestmark = pytest.mark.real_comfy


def params(fn):
    return list(inspect.signature(fn).parameters)


def has_params(fn, *names):
    p = params(fn)
    missing = [n for n in names if n not in p]
    assert not missing, f"{getattr(fn, '__qualname__', fn)} lost parameter(s) {missing}; has {p}"


# ---------------------------------------------------------------- context windows (Geiru Hybrid Windows)

def test_context_window_handler_api():
    import comfy.context_windows as cw
    H = cw.IndexListContextHandler
    has_params(H.__init__, "context_schedule", "fuse_method", "context_length", "context_overlap", "context_stride",
               "closed_loop", "dim", "freenoise", "cond_retain_index_list", "split_conds_to_windows",
               "latent_retain_index_list", "causal_window_fix")
    has_params(H.should_use_context, "model", "conds", "x_in", "timestep", "model_options")
    has_params(H.execute, "calc_cond_batch", "model", "conds", "x_in", "timestep", "model_options")
    has_params(H.set_step, "timestep", "model_options")
    has_params(H._build_window_state, "x_in", "conds", "model")
    has_params(H.get_context_windows, "model", "x_in", "model_options")
    assert params(H.evaluate_context_windows)[1:8] == ["calc_cond_batch", "model", "x_in", "conds", "timestep",
                                                       "enumerated_context_windows", "model_options"]
    has_params(H.evaluate_context_windows, "window_state", "total_windows")
    has_params(H._apply_freenoise, "noise", "conds", "seed", "model")
    has_params(H._get_latent_shapes, "conds")


def test_context_window_helpers():
    import comfy.context_windows as cw
    assert params(cw.create_windows_static_standard) == ["num_frames", "handler", "model_options"]
    assert set(cw.WindowingState.__dataclass_fields__) >= {"latents", "guide_latents", "is_multimodal"}
    assert set(cw.ContextResults._fields) >= {"sub_conds_out", "window"}
    assert hasattr(cw.IndexListContextWindow, "get_window_for_modality")
    assert cw.ContextSchedules.STATIC_STANDARD
    assert cw.ContextFuseMethods.PYRAMID in cw.ContextFuseMethods.LIST_STATIC
    for name in ("get_matching_context_schedule", "get_matching_fuse_method", "create_prepare_sampling_wrapper"):
        assert callable(getattr(cw, name))


def test_minimax_h3_model_base():
    import comfy.model_base as mb
    M = mb.MiniMaxH3
    has_params(M.context_window_modality_dims, "latent_shapes", "dim")
    has_params(M.map_context_window_to_modalities, "primary_indices", "latent_shapes", "dim")
    has_params(M._denoise_mask_values, "denoise_mask", "latent_shapes")
    assert callable(M._window_payload)


def _fake_h3_base():
    import comfy.model_base as mb

    class FakeH3(nn.Module):
        pass

    for name in ("context_window_modality_dims", "map_context_window_to_modalities", "_denoise_mask_values",
                 "_window_payload"):
        setattr(FakeH3, name, getattr(mb.MiniMaxH3, name))
    base = FakeH3()
    base.diffusion_model = nn.Module()
    return base


@pytest.mark.parametrize("keystone_attention", [False, True])
def test_hybrid_windows_builds_on_this_comfyui(keystone_attention):
    """The node builds ComfyUI's context handler with the arguments it passes, and installs its wrappers."""
    hw = load("clown_hybrid_windows")
    import comfy.context_windows as cw
    import comfy.patcher_extension as pe
    m = make_patcher(_fake_h3_base())
    (out,) = hw.H3ClownHybridWindows().patch(m, keystone_swap=True, back_capstone=True,
                                             keystone_attention=keystone_attention)
    h = out.model_options["context_handler"]
    assert isinstance(h, cw.IndexListContextHandler) and type(h).__name__ == "ClownContextHandler"
    assert (h.context_length, h.context_overlap, h.dim) == (37, 12, 2)
    assert h.cond_retain_index_list == []
    assert out.get_wrappers(pe.WrappersMP.SAMPLER_SAMPLE, "ClownHybridWindows_sampler_sample")
    assert out.get_wrappers(pe.WrappersMP.OUTER_SAMPLE, "ClownHybridWindows_outer_sample")
    assert out.model_options["model_function_wrapper"] is not None
    assert "context_handler" not in m.model_options


# ---------------------------------------------------------------- H3 model, attention, sampling

def test_h3_attention_block():
    import comfy.ldm.minimax.model as h3
    assert params(h3.Attention.forward) == ["self", "x", "rope_freqs", "transformer_options"]
    src = inspect.getsource(h3.Attention.forward)
    for needle in ("qkv_proj", "q_norm", "k_norm", "out_proj", "rms_rope_split_half_", "optimized_attention",
                   "skip_reshape=True", "preferred_attention=self.comfy_attention"):
        assert needle in src, (f"H3 Attention.forward no longer uses {needle}: keystone attention's copy of this "
                               "forward (used under other nodes' attention patches) needs updating")
    a = h3.Attention(32, 4, 8, 1e-6, operations=__import__("comfy.ops").ops.disable_weight_init)
    for name in ("heads", "head_dim", "qkv_proj", "q_norm", "k_norm", "out_proj", "comfy_attention"):
        assert hasattr(a, name)
    assert hasattr(a.q_norm, "eps")


def test_h3_attention_goes_through_the_override():
    """On stock blocks keystone attention gets q, k and v from inside ComfyUI's attention override (R2): one call
    per forward, raw [1, heads, tokens, head_dim] tensors, no mask, skip_reshape, and H3 squeezes the result."""
    import comfy.ldm.minimax.model as h3
    import comfy.ops
    ba = load("geiru_balanced_attention")
    a = h3.Attention(32, 4, 8, 1e-6, operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for p in a.parameters():
            p.fill_(0.1)
    seen = []

    def override(func, q, k, v, heads, mask=None, **kw):
        seen.append(([tuple(t.shape) for t in (q, k, v)], all(torch.is_tensor(t) for t in (q, k, v)), heads, mask,
                     kw.get("skip_reshape"), kw.get("skip_output_reshape", False)))
        return torch.zeros(1, 29, 32)

    with torch.no_grad():
        out = a(torch.randn(29, 32), transformer_options={"optimized_attention_override": override})
    assert seen == [([(1, 4, 29, 8)] * 3, True, 4, None, True, False)]
    assert out.shape == (29, 32)
    assert ba._override_reaches(a) and ba._override_fits(a) and ba._copy_fits(a)


def test_h3_layout_and_options():
    import comfy.ldm.minimax.model as h3
    lay = h3.PackedLayout(3, 4, 4, 4, 5)
    assert lay.seq_len == 3 + 10 + 16
    assert lay.segments == [(0, 3, "text"), (3, 13, "audio"), (13, 29, "video")]
    src = inspect.getsource(h3)
    assert "minimax_h3_layout" in src and "block_index" in src


def test_sampling_sets_the_options_the_pack_reads():
    """Late Lock and the tack-on read transformer_options["sample_sigmas"] and the model call's latent_shapes."""
    import comfy.model_base as mb
    import comfy.samplers
    assert '["sample_sigmas"] = sigmas' in inspect.getsource(comfy.samplers.CFGGuider.inner_sample)
    src = inspect.getsource(mb.MiniMaxH3.extra_conds)
    assert "out['latent_shapes']" in src or 'out["latent_shapes"]' in src


def test_attention_entry_point():
    import comfy.ldm.modules.attention as att
    has_params(att.optimized_attention, "mask", "skip_reshape")
    q = torch.randn(1, 2, 5, 8)
    out = att.optimized_attention(q, q, q, 2, mask=torch.zeros(1, 5), skip_reshape=True, transformer_options={})
    assert out.shape == (1, 5, 16)


def test_quant_ops_rope_kernels():
    import comfy.quant_ops
    assert hasattr(comfy.quant_ops.ck, "rms_rope_split_half_") and hasattr(comfy.quant_ops.ck, "rms_rope_split_half")


def test_model_management():
    import comfy.model_management as mm
    for name in ("OOM_EXCEPTION", "cast_to", "in_training", "soft_empty_cache", "free_memory", "get_torch_device",
                 "is_oom"):
        assert hasattr(mm, name), name


def test_model_patcher():
    import comfy.model_patcher
    import comfy.patcher_extension as pe
    P = comfy.model_patcher.ModelPatcher
    for name in ("clone", "add_wrapper_with_key", "remove_wrappers_with_key", "get_wrappers",
                 "set_model_unet_function_wrapper", "add_object_patch", "get_model_object"):
        assert hasattr(P, name), name
    for name in ("OUTER_SAMPLE", "SAMPLER_SAMPLE", "DIFFUSION_MODEL"):
        assert hasattr(pe.WrappersMP, name), name


def test_latent_format_and_nested_tensor():
    import comfy.latent_formats
    import comfy.nested_tensor
    f = comfy.latent_formats.MiniMaxH3Video
    assert len(f.latent_rgb_factors) == 24 and len(f.latent_rgb_factors[0]) == 3
    assert len(f.latent_rgb_factors_bias) == 3
    nt = comfy.nested_tensor.NestedTensor((torch.zeros(1, 2, 3, 4, 4), torch.zeros(1, 2, 2, 5)))
    assert [p.shape for p in nt.unbind()] == [(1, 2, 3, 4, 4), (1, 2, 2, 5)]


def test_folder_paths():
    import folder_paths
    for name in ("get_output_directory", "get_input_directory", "get_save_image_path"):
        assert callable(getattr(folder_paths, name))


# ---------------------------------------------------------------- the test stubs still behave like upstream

def _stub(rel):
    path = os.path.join(STUBS, rel)
    spec = importlib.util.spec_from_file_location("stub_" + rel.replace(os.sep, "_").replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stub_utils_match_upstream():
    import comfy.utils
    stub = _stub("comfy/utils.py")
    parts = [torch.randn(1, 3, 4, 2, 2), torch.randn(1, 5, 2, 7)]
    a, sa = comfy.utils.pack_latents(parts)
    b, sb = stub.pack_latents(parts)
    assert torch.equal(a, b) and sa == sb
    for x, y in zip(comfy.utils.unpack_latents(a, sa), stub.unpack_latents(b, sb)):
        assert torch.equal(x, y)
    m = torch.rand(1, 1, 9, 32, 32)
    assert torch.equal(comfy.utils.reshape_mask(m, (1, 24, 3, 4, 4)), stub.reshape_mask(m, (1, 24, 3, 4, 4)))


def test_stub_constants_match_upstream():
    import comfy.context_windows as cw
    import comfy.patcher_extension as pe
    s_cw, s_pe = _stub("comfy/context_windows.py"), _stub("comfy/patcher_extension.py")
    assert s_cw.ContextFuseMethods.LIST_STATIC == cw.ContextFuseMethods.LIST_STATIC
    assert s_cw.ContextFuseMethods.PYRAMID == cw.ContextFuseMethods.PYRAMID
    assert s_cw.ContextSchedules.STATIC_STANDARD == cw.ContextSchedules.STATIC_STANDARD
    for name in ("OUTER_SAMPLE", "SAMPLER_SAMPLE", "DIFFUSION_MODEL"):
        assert getattr(s_pe.WrappersMP, name) == getattr(pe.WrappersMP, name)


def test_stub_save_path_matches_upstream(tmp_path):
    import folder_paths
    stub = _stub("folder_paths.py")
    (tmp_path / "chain").mkdir()
    for f in ("clip_00001_.safetensors", "clip_00004_.safetensors", "clip_00009.safetensors"):
        (tmp_path / "chain" / f).write_bytes(b"x")
    for prefix in ("chain/clip", "new/clip", "clip"):
        assert stub.get_save_image_path(prefix, str(tmp_path)) == folder_paths.get_save_image_path(prefix,
                                                                                                   str(tmp_path))


def test_stub_decodes_match_upstream():
    """Geiru Join Clips decodes with ComfyUI's VAE Decode and VAE Decode Audio; the stubs copy them."""
    import comfy.model_management as mm
    import nodes
    from comfy_extras import nodes_audio
    stub_nodes, stub_audio = _stub("nodes.py"), _stub("comfy_extras/nodes_audio.py")

    class VideoVAE:
        def decode(self, x):                          # (B, C, T, H, W) -> (B, T*4, H*2, W*2, 3): 5-D, which the node flattens
            return x[:, :3].movedim(1, -1).repeat_interleave(4, 1).repeat_interleave(2, 2).repeat_interleave(2, 3)

    class AudioVAE:
        audio_sample_rate = 32000

        def decode(self, x):                          # (B, C, T) -> (B, T*8, 2)
            return x[:, :2].movedim(1, -1).repeat_interleave(8, 1) * 3

    v = torch.randn(1, 4, 3, 2, 5)
    a, b = nodes.VAEDecode().decode(VideoVAE(), {"samples": v})[0], stub_nodes.VAEDecode().decode(VideoVAE(),
                                                                                                    {"samples": v})[0]
    assert a.shape == b.shape == (12, 4, 10, 3) and torch.equal(a, b)
    s = torch.randn(1, 4, 6)
    a, b = (m.vae_decode_audio(AudioVAE(), {"samples": s.clone()}) for m in (nodes_audio, stub_audio))
    assert torch.equal(a["waveform"], b["waveform"]) and a["sample_rate"] == b["sample_rate"] == 32000
    for name in ("throw_exception_if_processing_interrupted", "InterruptProcessingException"):
        assert hasattr(mm, name)


def test_stub_attention_and_layout_match_upstream():
    import comfy.ldm.minimax.model as h3
    import comfy.ops
    stub_att = _stub("comfy/ldm/modules/attention.py")
    real = h3.Attention(32, 4, 8, 1e-6, operations=comfy.ops.disable_weight_init)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in real.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    x = torch.randn(29, 32)
    q, k, v = (torch.randn(1, 4, 29, 8) for _ in range(3))
    import comfy.ldm.modules.attention as att
    for mask in (None, torch.randn(1, 29)):
        assert torch.allclose(att.optimized_attention(q, k, v, 4, mask=mask, skip_reshape=True),
                              stub_att.optimized_attention(q, k, v, 4, mask=mask, skip_reshape=True), atol=1e-5)
    import sys
    saved = sys.modules.get("comfy.ldm.modules.attention")
    sys.modules["comfy.ldm.modules.attention"] = stub_att
    try:
        stub_model = _stub("comfy/ldm/minimax/model.py")
    finally:
        sys.modules["comfy.ldm.modules.attention"] = saved
    fake = stub_model.Attention(32, 4, 8, 1e-6)
    fake.load_state_dict(real.state_dict())
    with torch.no_grad():
        assert torch.allclose(fake(x), real(x), atol=1e-5)
    # H3 pads the latent to the 2x2 patch size before it builds the layout, so the sizes are always even
    for args in ((3, 4, 4, 4, 5), (0, 2, 6, 4, 0), (7, 1, 46, 80, 2)):
        assert stub_model.PackedLayout(*args).segments == h3.PackedLayout(*args).segments
        assert stub_model.PackedLayout(*args).seq_len == h3.PackedLayout(*args).seq_len



def test_first_added_wrapper_runs_outermost():
    """The merged Keystone restore (P4) applies its layers in the order separate wrappers ran: this order."""
    import comfy.patcher_extension as pe
    seen = []

    def wrap(name):
        def w(executor, *args, **kwargs):
            seen.append(name + " in")
            out = executor(*args, **kwargs)
            seen.append(name + " out")
            return out
        return w

    pe.WrapperExecutor.new_executor(lambda: seen.append("sample"), [wrap("first"), wrap("second")]).execute()
    assert seen == ["first in", "second in", "sample", "second out", "first out"]

"""The balanced attention (geiru_balanced_attention), as Geiru Keystone Attention and Hybrid Windows' keystone
attention put it on a model, checked against a brute-force softmax.

Reference: the q / k / v the block's stock forward makes (captured from it, so a change upstream in how H3 builds
q / k / v (norms, rope) shows up here as a mismatch), then
  - context slice: inside the slice shared by the keystone keys K and the context keys C, each keystone weight is
    multiplied by `balance` and the slice renormalised to its own total; every other weight is unchanged.
  - whole pie: the keystone logits get + log(balance) and the whole row is renormalised.

Tiny sizes: 4 heads of 8, hidden 32. Packed sequence = 3 text rows, 5 audio steps (10 rows), then the video:
4 latents of 4x4 (2x2 patches = 4 rows each). Video latent 0 is the keystone (held), latent 1 the carried
context (held), latents 2-3 are new.
"""
import math
import sys
import types

import pytest
import torch
from torch import nn

from _harness import REAL_COMFY, load, make_patcher

ba = load("geiru_balanced_attention")
ka = load("keystone_attention")
hw = load("clown_hybrid_windows")

import comfy.ldm.minimax.model as h3  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402

HIDDEN, HEADS, HEAD_DIM = 32, 4, 8
TEXT, AUDIO_T, LT, LH, LW = 3, 5, 4, 4, 4
VIDEO0 = TEXT + 2 * AUDIO_T
SEQ = VIDEO0 + LT * (LH // 2) * (LW // 2)
K_ROWS = list(range(VIDEO0, VIDEO0 + 4))          # video latent 0
C_ROWS = list(range(VIDEO0 + 4, VIDEO0 + 8))      # video latent 1
FORWARD = "diffusion_model.blocks.0.attn.forward"


class _Caller:
    """One of the engine's two users. Each has its own patch key; everything else is the one engine."""
    def __init__(self, key):
        self.KEY = key


NODE = _Caller(ka.KEY)            # Geiru Keystone Attention
HYBRID = _Caller(hw.KA_KEY)       # Hybrid Windows' keystone_attention
MODULES = {"keystone_attention": NODE, "hybrid": HYBRID}


def hybrid_patch(m, balance, anchors_fn, whole=False, head_chunks=0):
    return ba.add_keystone_attention(m, balance, [0], anchors_fn, whole=whole, head_chunks=head_chunks,
                                     patch_key=hw.KA_KEY, who=hw.KA_WHO)


# ---------------------------------------------------------------- building blocks

def make_attention(seed=0):
    if REAL_COMFY:
        import comfy.ops
        attn = h3.Attention(HIDDEN, HEADS, HEAD_DIM, 1e-6, operations=comfy.ops.disable_weight_init)
    else:
        attn = h3.Attention(HIDDEN, HEADS, HEAD_DIM, 1e-6)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
    return attn.requires_grad_(False)                          # as ComfyUI loads its models


def make_model(attn):
    model = nn.Module()
    model.diffusion_model = nn.Module()
    block = nn.Module()
    block.attn = attn
    model.diffusion_model.blocks = nn.ModuleList([block])
    return model


def tokens(seed=1):
    return torch.randn(SEQ, HIDDEN, generator=torch.Generator().manual_seed(seed))


def rope_table(seed=2):
    angles = torch.randn(SEQ, 4, generator=torch.Generator().manual_seed(seed))
    angles = torch.cat([angles[:, :2], angles[:, :2]], dim=-1)     # duplicated halves, like H3's
    return h3.rope_rotation_table(angles, torch.float32)


def denoise_mask():
    m = torch.ones(1, 1, LT, LH, LW)
    m[:, :, 0:2] = 0.0
    return m


def patch(mod, model, balance=20.0, whole=False, head_chunks=0):
    """The module's patch on block 0 -> the patched model."""
    if mod is NODE:
        latent = {"clown_keyframe_slots": [0]}
        take = "whole pie" if whole else "context slice"
        return ka.GeiruKeystoneAttention().patch(model, latent, balance, "custom blocks", "0", True, take,
                                                 head_chunks)[0]
    return hybrid_patch(model.clone(), balance, lambda lt: [0], whole=whole, head_chunks=head_chunks)


def call_options(mod, m, mask=None, layout=True):
    """Run the module's DIFFUSION_MODEL wrapper as ComfyUI would, then add H3's layout -> transformer_options."""
    wrapper = m.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, mod.KEY)
    assert len(wrapper) == 1
    topts = {}
    seen = {}

    def executor(x, timestep, context, transformer_options, *args, **kwargs):
        seen["topts"] = transformer_options
        return "done"

    x = torch.zeros(1, 24, LT, LH, LW)
    assert wrapper[0](executor, x, torch.zeros(1), None, topts,
                      denoise_mask=denoise_mask() if mask is None else mask) == "done"
    assert seen["topts"] is topts
    if layout:
        topts["minimax_h3_layout"] = h3.PackedLayout(TEXT, LT, LH, LW, AUDIO_T)
    return topts


def run_block(m, x, topts, rope=None):
    fwd = m.object_patches[FORWARD]
    with torch.no_grad():
        return fwd(x, rope_freqs=rope, transformer_options=topts)


def stock(attn, x, rope=None):
    with torch.no_grad():
        return type(attn).forward(attn, x.clone(), rope_freqs=rope, transformer_options={})


def reference(attn, x, balance, whole, rope=None, monkeypatch=None):
    """Brute-force balanced attention from the q / k / v the stock forward builds."""
    cap = {}

    def capture(q, k, v, heads, **kw):
        cap["qkv"] = [getattr(t, "tensor", t).detach().clone() for t in (q, k, v)]
        q0 = cap["qkv"][0]
        return torch.zeros(q0.shape[0], q0.shape[2], heads * q0.shape[3])

    monkeypatch.setattr(h3, "optimized_attention", capture)
    stock(attn, x, rope)
    monkeypatch.undo()
    q, k, v = (t.double() for t in cap["qkv"])                      # [1, H, S, D]
    logits = q @ k.transpose(-1, -2) * HEAD_DIM ** -0.5
    if whole:
        logits[..., K_ROWS] += math.log(balance)
        p = torch.softmax(logits, dim=-1)
    else:
        p = torch.softmax(logits, dim=-1)
        pk = p[..., K_ROWS].sum(-1, keepdim=True)
        pc = p[..., C_ROWS].sum(-1, keepdim=True)
        f = (pk + pc) / (balance * pk + pc)
        p[..., K_ROWS] *= balance * f
        p[..., C_ROWS] *= f
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)))
    o = (p @ v)[0].transpose(0, 1).reshape(SEQ, HEADS * HEAD_DIM)
    with torch.no_grad():
        return attn.out_proj(o.float())


def ref_lse(q, k, v, scale):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    return (torch.softmax(s, dim=-1) @ v.float()).to(q.dtype), torch.logsumexp(s, dim=-1)


def fake_sage():
    mod = types.ModuleType("sageattention")

    def sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False):
        o, lse = ref_lse(q, k, v, sm_scale or q.shape[-1] ** -0.5)
        return (o, lse) if return_lse else o

    mod.sageattn = sageattn
    return mod


def non_comfy_forward(name):
    """An attention patch that doesn't go through ComfyUI's attention (e.g. some other node's own kernel)."""
    def forward(self, x, rope_freqs=None, transformer_options={}):
        return type(self).forward(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
    forward.__name__ = name
    return forward


# ---------------------------------------------------------------- the routes

ROUTES = ["own", "old way", "torch", "torch fails on CPU", "flash", "sage", "sage without lse"]


def setup_route(route, mod, model, monkeypatch):
    attn = model.diffusion_model.blocks[0].attn
    m = make_patcher(model)
    if route == "old way":
        for k in ba._WORKS:
            ba._WORKS[k] = False
    elif route in ("torch", "torch fails on CPU"):
        m.add_object_patch(FORWARD, types.MethodType(non_comfy_forward("other_attention"), attn))
        if route == "torch":
            monkeypatch.setattr(ba, "_torch_lse", ref_lse)
    elif route == "flash":
        real = ba.comfy_attention.optimized_attention

        def attention_pytorch(*args, **kwargs):
            return real(*args, **kwargs)

        monkeypatch.setattr(ba.comfy_attention, "optimized_attention", attention_pytorch)
        monkeypatch.setattr(ba, "_flash_lse", ref_lse)
        monkeypatch.setattr(ba, "_has_flash", lambda q: True)
        monkeypatch.setattr(ba, "_torch_lse", ref_lse)
    elif route.startswith("sage"):
        monkeypatch.setitem(sys.modules, "sageattention", fake_sage())
        monkeypatch.setattr(ba, "_torch_lse", ref_lse)          # Sage's two small passes use PyTorch's kernel
        m.add_object_patch(FORWARD, types.MethodType(non_comfy_forward("sage_attention_forward"), attn))
        if route == "sage without lse":
            ba._WORKS["sage"] = False
    return m


@pytest.mark.parametrize("whole", [False, True], ids=["context slice", "whole pie"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_balanced_attention_matches_reference(mod, route, whole, monkeypatch):
    attn = make_attention()
    model = make_model(attn)
    x = tokens()
    want = reference(attn, x, 20.0, whole, monkeypatch=monkeypatch)
    m = setup_route(route, mod, model, monkeypatch)
    m2 = patch(mod, m, 20.0, whole)
    calls = spy_on_h3(monkeypatch)
    got = run_block(m2, x, call_options(mod, m2))
    assert torch.allclose(got, want, atol=2e-5, rtol=1e-4), (got - want).abs().max()
    # H3's own forward (and its attention call) on the stock block; the copy under another node's patch
    assert calls == ([True] if route in ("own", "old way", "flash") else [])
    assert (got - stock(attn, x)).abs().max() > 1e-3            # the balance did change something
    if route == "torch fails on CPU":
        assert ba._WORKS["torch"] is False                     # switched off, the old way took over
    if route == "flash" and not whole:
        assert ba._WORKS["flash"] is True
    if route == "sage" and not whole:
        assert ba._WORKS["sage"] is True


@pytest.mark.parametrize("balance", [0.25, 3.0, 1000.0])
@pytest.mark.parametrize("whole", [False, True], ids=["context slice", "whole pie"])
def test_balance_values(balance, whole, monkeypatch):
    attn = make_attention(seed=3)
    x = tokens(4)
    want = reference(attn, x, balance, whole, monkeypatch=monkeypatch)
    m2 = patch(NODE, make_patcher(make_model(attn)), balance, whole)
    assert torch.allclose(run_block(m2, x, call_options(NODE, m2)), want, atol=2e-5, rtol=1e-4)


@pytest.mark.real_comfy
@pytest.mark.parametrize("whole", [False, True], ids=["context slice", "whole pie"])
@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_balanced_attention_with_rope(mod, whole, monkeypatch):
    """H3's fused norm + rope path (comfy_kitchen). Also the check that the node builds q / k / v like upstream."""
    attn = make_attention()
    x, rope = tokens(), rope_table()
    want = reference(attn, x, 20.0, whole, rope=rope, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, whole)
    calls = spy_on_h3(monkeypatch)
    got = run_block(m2, x.clone(), call_options(mod, m2), rope=rope)
    assert torch.allclose(got, want, atol=2e-5, rtol=1e-4), (got - want).abs().max()
    assert calls == [True]                                         # through H3's own forward


@pytest.mark.real_comfy
@pytest.mark.parametrize("whole", [False, True], ids=["context slice", "whole pie"])
def test_copy_with_rope_matches_the_override(whole, monkeypatch):
    """The copy of H3's forward (used under other nodes' patches) against H3's own, on the rope path."""
    attn = make_attention()
    x, rope = tokens(), rope_table()
    m2 = patch(NODE, make_patcher(make_model(attn)), 20.0, whole)
    via_h3 = run_block(m2, x.clone(), call_options(NODE, m2), rope=rope)
    monkeypatch.setattr(ba, "_override_reaches", lambda attn: False)
    m3 = patch(NODE, make_patcher(make_model(attn)), 20.0, whole)
    assert torch.equal(run_block(m3, x.clone(), call_options(NODE, m3), rope=rope), via_h3)


@pytest.mark.parametrize("head_chunks, kijai", [(1, None), (3, None), (64, None), (0, 2), (0, None)])
@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_head_chunks_give_the_same_result(mod, head_chunks, kijai, monkeypatch):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False, head_chunks)
    topts = call_options(mod, m2)
    if kijai:
        topts["minimax_head_chunks"] = kijai
    assert torch.allclose(run_block(m2, x, topts), want, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_low_vram_list_input(mod, monkeypatch):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    assert torch.allclose(run_block(m2, [x.clone()], call_options(mod, m2)), want, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_attention_override_is_used(mod, monkeypatch):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    topts = call_options(mod, m2)
    calls = []

    def override(func, *args, **kwargs):
        calls.append(1)
        return func(*args, **kwargs)

    topts["optimized_attention_override"] = override
    assert torch.allclose(run_block(m2, x, topts), want, atol=2e-5, rtol=1e-4)
    assert calls


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_sparse_attention_override_is_skipped_on_its_blocks(mod, monkeypatch):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    topts = call_options(mod, m2)

    def make_sparse(previous):
        def override(func, *args, **kwargs):
            if previous is not None:
                return previous(func, *args, **kwargs)
            raise AssertionError("the sparse override must not run on a balanced block")
        override.__module__ = "comfy_extras.nodes_sparse_attention"
        return override

    topts["optimized_attention_override"] = make_sparse(None)
    assert torch.allclose(run_block(m2, x, topts), want, atol=2e-5, rtol=1e-4)


# ---------------------------------------------------------------- how it gets at q, k and v (R2)

def spy_on_h3(monkeypatch, ignore_override=False):
    """Count H3's own attention calls: [whether this engine's override was set on each]. With ignore_override, H3's
    attention drops transformer_options, like a node that swapped H3's attention for one without the override."""
    real = h3.optimized_attention
    calls = []

    def optimized_attention(*args, **kwargs):
        topts = kwargs.get("transformer_options") or {}
        calls.append("optimized_attention_override" in topts)
        if ignore_override:
            kwargs.pop("transformer_options", None)
        return real(*args, **kwargs)

    monkeypatch.setattr(h3, "optimized_attention", optimized_attention)
    return calls


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_stock_blocks_run_h3s_own_forward(mod, monkeypatch):
    """On H3's own forward, nothing of it is copied: it runs, and its attention call comes to the engine."""
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    calls = spy_on_h3(monkeypatch)
    assert torch.allclose(run_block(m2, x, call_options(mod, m2)), want, atol=2e-5, rtol=1e-4)
    assert calls == [True]
    calls.clear()
    run_block(m2, x, {})                                           # off-calls: H3's forward without the override
    assert calls == [False]


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_attention_that_skips_the_override_falls_back_to_the_copy(mod, monkeypatch, caplog):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    calls = spy_on_h3(monkeypatch, ignore_override=True)            # another node replaced H3's attention afterwards
    for _ in range(2):
        assert torch.allclose(run_block(m2, x, call_options(mod, m2)), want, atol=2e-5, rtol=1e-4)
    assert calls == [True]                                          # the second call went straight to the copy
    assert caplog.text.count("didn't come through ComfyUI's attention override") == 1
    assert "using this pack's copy" in caplog.text


def test_attention_that_skips_the_override_without_a_copy(monkeypatch, caplog):
    """Neither way works: the block keeps H3's normal output (no balance) instead of failing in the sampler."""
    attn = make_attention()
    x = tokens()
    monkeypatch.setattr(ba.comfy.quant_ops, "ck", None)            # the copy's fused norm + rope isn't there
    m2 = patch(NODE, make_patcher(make_model(attn)), 20.0, False)
    spy_on_h3(monkeypatch, ignore_override=True)
    assert torch.allclose(run_block(m2, x, call_options(NODE, m2)), stock(attn, x))
    assert torch.allclose(run_block(m2, x, call_options(NODE, m2)), stock(attn, x))
    assert caplog.text.count("the balance is off until ComfyUI restarts") == 1


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_without_the_override_stock_blocks_use_the_copy(mod, monkeypatch):
    attn = make_attention()
    x = tokens()
    want = reference(attn, x, 20.0, False, monkeypatch=monkeypatch)
    monkeypatch.setattr(ba, "_override_reaches", lambda attn: False)
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    calls = spy_on_h3(monkeypatch)
    assert torch.allclose(run_block(m2, x, call_options(mod, m2)), want, atol=2e-5, rtol=1e-4)
    assert calls == []                                             # H3's forward didn't run: the copy did


def test_capability_check_passes_through(monkeypatch, capsys):
    """Neither way fits this ComfyUI: the node passes through with a message, before any sampling."""
    monkeypatch.setattr(ba, "_override_reaches", lambda attn: False)
    monkeypatch.setattr(ba.comfy.quant_ops, "ck", types.SimpleNamespace())
    m = make_patcher(make_model(make_attention()))
    assert ka.GeiruKeystoneAttention().patch(m, {"clown_keyframe_slots": [0]}, 20.0, "custom blocks", "0",
                                             True)[0] is m
    assert "so the balance isn't added" in capsys.readouterr().out
    m2 = m.clone()
    assert hybrid_patch(m2, 20.0, lambda lt: [0]) is None
    assert FORWARD not in m2.object_patches and not m2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, HYBRID.KEY)


def test_a_patched_block_needs_the_copy(monkeypatch, capsys):
    """A forward from another node can only take the balance through the copy; without it, that block is left out."""
    attn = make_attention()
    m = make_patcher(make_model(attn))
    m.add_object_patch(FORWARD, types.MethodType(non_comfy_forward("other_attention"), attn))
    monkeypatch.setattr(ba.comfy.quant_ops, "ck", None)
    assert hybrid_patch(m.clone(), 20.0, lambda lt: [0]) is None
    assert "doesn't fit this ComfyUI" in capsys.readouterr().out


def test_override_probe():
    assert ba._override_reaches(make_attention())

    class Elsewhere:                                               # a class whose module's attention has no override
        __module__ = "geiru_test_no_override"

    mod = types.ModuleType("geiru_test_no_override")
    mod.optimized_attention = lambda q, k, v, heads, **kw: q
    sys.modules[mod.__name__] = mod
    try:
        assert not ba._override_reaches(Elsewhere())
    finally:
        del sys.modules[mod.__name__]


# ---------------------------------------------------------------- when it stays out of the way

@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_passes_through_without_state_or_layout(mod):
    attn = make_attention()
    x = tokens()
    m2 = patch(mod, make_patcher(make_model(attn)), 20.0, False)
    plain = stock(attn, x)
    assert torch.allclose(run_block(m2, x, {}), plain)
    assert torch.allclose(run_block(m2, x, call_options(mod, m2, layout=False)), plain)
    longer = torch.randn(SEQ + 1, HIDDEN)                          # not the sequence the layout describes
    assert torch.allclose(run_block(m2, longer, call_options(mod, m2)), stock(attn, longer))


def _state(mod, m2, mask):
    return call_options(mod, m2, mask=mask)[mod.KEY]


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_wrapper_finds_keystone_and_context_rows(mod):
    m2 = patch(mod, make_patcher(make_model(make_attention())), 20.0, False)
    st = _state(mod, m2, denoise_mask())
    assert torch.nonzero(st["key"]).flatten().tolist() == [0, 1, 2, 3]
    assert torch.nonzero(st["ctx"]).flatten().tolist() == [4, 5, 6, 7]
    only_key = torch.ones(1, 1, LT, LH, LW)
    only_key[:, :, 0] = 0
    assert _state(mod, m2, only_key)["key"] is None              # nothing to balance against
    none = torch.ones(1, 1, LT, LH, LW)
    assert _state(mod, m2, none)["key"] is None
    partial = denoise_mask()
    partial[:, :, 0, 0, 0] = 1.0                                  # latent 0 not fully held: not a keystone
    assert _state(mod, m2, partial)["key"] is None


def test_wrapper_without_mask():
    m2 = patch(NODE, make_patcher(make_model(make_attention())), 20.0, False)
    wrapper = m2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, NODE.KEY)[0]
    topts = {}
    wrapper(lambda *a, **k: None, torch.zeros(1, 24, LT, LH, LW), torch.zeros(1), None, topts)
    assert topts[NODE.KEY]["key"] is None


@pytest.mark.parametrize("mod", list(MODULES.values()), ids=list(MODULES))
def test_wrapper_without_transformer_options_keeps_no_state(mod):
    """B10: called without transformer_options, the wrapper wrote its state into a shared default dict."""
    m2 = patch(mod, make_patcher(make_model(make_attention())), 20.0, False)
    wrapper = m2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, mod.KEY)[0]
    seen = []

    def executor(x, timestep, context, transformer_options, *args, **kwargs):
        seen.append(transformer_options)

    x = torch.zeros(1, 24, LT, LH, LW)
    wrapper(executor, x, torch.zeros(1), None, denoise_mask=denoise_mask())
    wrapper(executor, x, torch.zeros(1), None)
    assert seen[0] is not seen[1]
    assert seen[0][mod.KEY]["key"] is not None and seen[1][mod.KEY]["key"] is None
    import inspect
    assert inspect.signature(wrapper).parameters["transformer_options"].default is None


def test_capstone_from_the_back():
    """Keystone's back latent tacked on: the model sees one more latent than the mask, and that one is the anchor."""
    m = make_patcher(make_model(make_attention()))
    m2 = ka.GeiruKeystoneAttention().patch(m, {"clown_keyframe_back": torch.zeros(1)}, 20.0, "custom blocks", "0",
                                           True)[0]
    mask = torch.ones(1, 1, LT - 1, LH, LW)
    mask[:, :, 1] = 0                                             # carried context at latent 1
    st = call_options(NODE, m2, mask=mask)[NODE.KEY]
    assert torch.nonzero(st["key"]).flatten().tolist() == [12, 13, 14, 15]
    assert torch.nonzero(st["ctx"]).flatten().tolist() == [4, 5, 6, 7]


def test_hybrid_anchors_off_for_the_call():
    m = make_patcher(make_model(make_attention()))
    m2 = hybrid_patch(m.clone(), 20.0, lambda lt: None)
    assert call_options(HYBRID, m2)[HYBRID.KEY]["key"] is None
    m3 = hybrid_patch(m.clone(), 20.0, lambda lt: [] if lt is None else [-LT])
    assert torch.nonzero(call_options(HYBRID, m3)[HYBRID.KEY]["key"]).flatten().tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("kw, latent", [
    (dict(enabled=False), {"clown_keyframe_slots": [0]}),
    (dict(balance=1.0), {"clown_keyframe_slots": [0]}),
    ({}, {"clown_keyframe_slots": [0], "geiru_protection": False}),
    ({}, {}),
    (dict(block_mode="custom blocks", blocks=""), {"clown_keyframe_slots": [0]}),
])
def test_node_passes_through(kw, latent):
    m = make_patcher(make_model(make_attention()))
    args = dict(balance=20.0, block_mode="custom blocks", blocks="0", enabled=True)
    args.update(kw)
    assert ka.GeiruKeystoneAttention().patch(m, latent, **args)[0] is m


def test_node_on_a_model_that_is_not_h3(capsys):
    m = make_patcher(nn.Module())
    m.model.diffusion_model = nn.Module()
    assert ka.GeiruKeystoneAttention().patch(m, {"clown_keyframe_slots": [0]}, 20.0, "custom blocks", "0",
                                             True)[0] is m
    assert "[Geiru Keystone Attention] model doesn't look like MiniMax H3" in capsys.readouterr().out
    m2 = m.clone()
    assert hybrid_patch(m2, 20.0, lambda lt: [0]) is None        # nothing added to the model
    assert FORWARD not in m2.object_patches and not m2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, HYBRID.KEY)


def test_lighting_blocks_beyond_the_model_are_skipped():
    m = make_patcher(make_model(make_attention()))
    m2 = ka.GeiruKeystoneAttention().patch(m, {"clown_keyframe_slots": [0]}, 20.0, "lighting blocks", "", True)[0]
    assert m2 is not m and not m2.object_patches


def test_sits_on_top_of_another_patch(capsys):
    attn = make_attention()
    m = make_patcher(make_model(attn))
    m.add_object_patch(FORWARD, types.MethodType(non_comfy_forward("my_patch"), attn))
    m2 = patch(NODE, m, 20.0, False)
    assert "my_patch" in capsys.readouterr().out
    x = tokens()
    assert torch.allclose(run_block(m2, x, {}), stock(attn, x))    # off-calls go to the earlier patch


def test_keep_dense_wraps_block_replacements():
    m2 = patch(NODE, make_patcher(make_model(make_attention())), 20.0, False)
    seen = {}

    def replacement(args, extra):
        return extra["original_block"](args)

    topts = {"patches_replace": {"dit": {("double_block", 0): replacement, ("double_block", 5): replacement}}}
    wrapper = m2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, NODE.KEY)[0]
    wrapper(lambda *a, **k: None, torch.zeros(1, 24, LT, LH, LW), torch.zeros(1), None, topts,
            denoise_mask=denoise_mask())
    dit = topts["patches_replace"]["dit"]
    assert getattr(dit[("double_block", 0)], "_geiru_keeps_dense", False)
    assert dit[("double_block", 5)] is replacement                # not one of the chosen blocks

    def original(a):
        seen["args"] = a
        return "ran"

    args = {"attention": "sparse", "transformer_options": topts}
    assert dit[("double_block", 0)](args, {"original_block": original}) == "ran"
    assert "attention" not in seen["args"]


# ---------------------------------------------------------------- small helpers

def test_try_switches_a_way_off_only_before_it_has_worked():
    mod = ba
    assert mod._try("torch", "x", lambda: 1 / 0) is None and mod._WORKS["torch"] is False
    assert mod._try("torch", "x", lambda: 5) is None                 # stays off
    assert mod._try("own", "x", lambda: 5) == 5 and mod._WORKS["own"] is True
    with pytest.raises(ZeroDivisionError):
        mod._try("own", "x", lambda: 1 / 0)
    with pytest.raises(RuntimeError):
        mod._try("mask", "x", lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    assert mod._WORKS["mask"] is None                                # out of memory says nothing about the way


def test_by_head_groups(caplog):
    mod = ba
    done = []
    mod._by_head_groups(lambda a, b: (a, b), lambda a, b, o: done.append(o), [2, 1, 1])
    assert done == [(0, 2), (2, 3), (3, 4)]

    def oom(a, b):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        mod._by_head_groups(oom, None, [2, 2])
    assert "Raise head_chunks (try 4)" in caplog.text


def test_flat():
    mod = ba
    out = torch.randn(1, 3, 10, 4)
    want = out.transpose(1, 2).reshape(1, 10, 12)
    assert torch.equal(mod._flat(out), want)
    into = torch.empty(10, 12)
    assert mod._flat(out, into) is None and torch.equal(into, want[0])


def test_streamed_block_detection():
    mod = ba
    def plain(args, extra):
        return None
    assert not mod._skips_attention(plain)
    cfg = {"q_chunk": 1, "kv_block": 0}

    def streamed(args, extra):
        return cfg
    streamed.__module__ = "custom_nodes.vram_lab.blocks"
    assert mod._skips_attention(streamed)
    assert mod._stream_cfg(streamed) is cfg and mod._stream_takes_override(cfg)
    assert not mod._stream_takes_override({"q_chunk": 1, "kv_block": 4})
    assert not mod._stream_takes_override({"q_chunk": 1, "kv_block": 0, "kv_int8": True})
    assert mod._stream_cfg(plain) is None

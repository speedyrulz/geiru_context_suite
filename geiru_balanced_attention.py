"""Balanced attention: the engine behind Geiru Keystone Attention and Hybrid Windows' keystone_attention.

Every token's attention is one pie that adds up to 100%: prompt, reference pictures, audio, the new frames,
the carried context (held frames from the last clip, or the overlap from the windows before) and the keystone.
Only the slice shared by the keystone and the carried context changes: inside it, `balance` moves attention from
the context to the keystone (balance > 1) or back (balance < 1). Prompt, references, audio and the new frames keep
exactly what they would normally get. With "whole pie" the keystone's extra pull comes from everything instead.

How it works (per attention call, per token, per head, exact):
- One normal attention pass, with two extra value channels that read out the keystone's share (pK) and the
  context's share (pC) of each token's attention.
- Two small passes over only the keystone keys and only the context keys give what each part contributes.
- Inside the shared slice S = pK + pC, the keystone gets S * b*pK / (b*pK + pC) instead of pK; the context
  gets the rest of S. The output is corrected by that shift. Everything outside S is untouched.

add_keystone_attention() puts it on a model. Each caller passes its own patch_key (so Keystone Attention and Hybrid
Windows' keystone attention can be on the same model) and its own name for the console.
"""

import logging
import math
import re
import sys
import types

import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management
import comfy.patcher_extension
import comfy.quant_ops

WHO = "Geiru Keystone Attention"
KEY = "geiru_keystone_balance"

# Which ways of doing the balanced attention work on this machine: None = not tried yet, True / False once known.
# One table for every caller: a way that fails for one fails for all.
_WORKS = {"sage": None, "own": None, "torch": None, "mask": None, "flash": None}
_HAS_FLASH = {}


def _skips_attention(fn):
    """True for a whole-block replacement that does its own attention and never calls the block's attention forward
    (MAINodes' H3 Streamed Blocks), so an attention patch on that block would be skipped."""
    f = getattr(fn, "__func__", fn)
    mod = str(getattr(f, "__module__", "") or "") + " " + str(getattr(getattr(f, "__code__", None), "co_filename", "") or "")
    return "vram_lab" in mod

def _stream_cfg(fn):
    """The settings of a MAINodes H3 Streamed Blocks replacement (read from its closure), or None."""
    f = getattr(fn, "__func__", fn)
    for cell in getattr(f, "__closure__", None) or ():
        try:
            c = cell.cell_contents
        except ValueError:
            continue
        if isinstance(c, dict) and "q_chunk" in c and "kv_block" in c:
            return c
    return None


def _stream_takes_override(cfg):
    """True when the streamed block does its attention through ComfyUI's attention function (its exact bf16 mode),
    where an attention override is honoured. Its approximate K/V stores and kv_block use their own kernels."""
    return cfg is not None and not cfg.get("kv_block") and not any(
        cfg.get(k) for k in ("kv_int8", "kv_sage", "kv_fp4", "kv_mix"))


def _torch_lse(q, k, v, scale):
    """PyTorch's memory-efficient attention kernel, which also returns each row's log-sum-exp. q, k, v: [B, H, T, D]."""
    o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False, scale=scale)[:2]
    return o, lse.float()[..., :q.shape[2]]


def _flash_lse(q, k, v, scale):
    """PyTorch's flash attention kernel, which also returns each row's log-sum-exp. It's what ComfyUI's PyTorch
    attention runs on for fp16 / bf16 where PyTorch is built with it (Linux; the Windows builds are not), so the
    balanced attention takes one full pass there instead of two. From claudia (TSC). q, k, v: [B, H, T, D]."""
    r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    return r[0], r[1].float()[..., :q.shape[2]]


def _has_flash(q):
    """Whether PyTorch's flash kernel runs for this device and dtype (checked once, quietly, with a tiny call)."""
    ck = (str(q.device), str(q.dtype))
    if ck not in _HAS_FLASH:
        try:
            t = torch.zeros(1, 1, 8, 8, device=q.device, dtype=q.dtype)
            _flash_lse(t, t, t, 8 ** -0.5)
            _HAS_FLASH[ck] = True
        except Exception:
            _HAS_FLASH[ck] = False
    return _HAS_FLASH[ck]


def _sage_lse(q, k, v, scale):
    """Sage attention that also returns each row's log-sum-exp (natural log, of the scaled scores)."""
    from sageattention import sageattn
    o, lse = sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale, return_lse=True)
    return o, lse.float().reshape(q.shape[0], q.shape[1], -1)[..., :q.shape[2]]


def _sage_plain(q, k, v):
    """Plain Sage attention, for cards where Sage can't return the log-sum-exp. q, k, v and the output: [B, H, T, D]."""
    from sageattention import sageattn
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False)


def _under_sparse(override):
    """ComfyUI's Model Sparse Attention puts its own attention override on the hook. Returns (it is that one,
    the override that was there before it or None)."""
    if not getattr(override, "__module__", "").endswith("nodes_sparse_attention"):
        return False, None
    try:
        under = override.__closure__[override.__code__.co_freevars.index("previous")].cell_contents
    except Exception:
        under = None
    return True, under


def _override_reaches(attn):
    """Whether the attention function H3's forward calls hands the call to an optimized_attention_override in
    transformer_options, as ComfyUI's wrap_attn does. That's how the stock blocks get the balance. Checked with a tiny
    call whose override answers without attending."""
    fn = getattr(sys.modules.get(type(attn).__module__), "optimized_attention", None)
    fn = fn or comfy_attention.optimized_attention
    came = []

    def probe(func, q, *args, **kwargs):
        came.append(True)
        return q

    q = torch.zeros(1, 1, 1, 8)
    try:
        fn(q, q, q, 1, mask=None, skip_reshape=True, transformer_options={"optimized_attention_override": probe})
    except Exception:
        pass
    return bool(came)


def _override_fits(attn):
    """The parts of an H3 attention block the override way reads."""
    return isinstance(getattr(attn, "heads", None), int) and isinstance(getattr(attn, "head_dim", None), int)


def _copy_fits(attn):
    """Whether this engine's copy of H3's attention forward fits this block and this ComfyUI: the block has the parts
    it uses, and comfy_kitchen has the fused norm + rope it calls."""
    if not _override_fits(attn) or not all(hasattr(attn, n) for n in ("qkv_proj", "q_norm", "k_norm", "out_proj")):
        return False
    ck = getattr(comfy.quant_ops, "ck", None)
    return all(callable(getattr(ck, n, None)) for n in ("rms_rope_split_half_", "rms_rope_split_half"))


def _flat(out, into=None):
    """[B, H, T, d] -> [B, T, H*d]. With `into` (the block's output for these heads, [T, H*d]) it is written there
    in slices of tokens instead, so no second full-size copy is made (from TSC)."""
    B, H, T, d = out.shape
    if into is None:
        return out.transpose(1, 2).reshape(B, T, H * d)
    for t0 in range(0, T, BLEND_SLICE):
        into[t0:t0 + BLEND_SLICE] = out[0, :, t0:t0 + BLEND_SLICE].transpose(0, 1).reshape(-1, H * d)
    return None


def _is_oom(exc):
    return isinstance(exc, getattr(comfy.model_management, "OOM_EXCEPTION", ())) or "out of memory" in str(exc).lower()


def _by_head_groups(run, put, sizes, heads=None, where="head_chunks", who=WHO):
    """Do the attention one head group at a time (heads are independent, so the result is the same), in the groups
    the user's head_chunks gives. If a group doesn't fit on the card, the out-of-memory error is passed on as it is
    (nothing is caught and carried on with: that aborted ComfyUI on PyTorch's cudaMallocAsync allocator, seen by TSC),
    with one line in the console saying which setting to raise."""
    heads = heads or sum(sizes)
    chunks = len(sizes)
    hs = 0
    for size in sizes:
        a, b = hs, hs + size
        try:
            o = run(a, b)
        except Exception as exc:
            if _is_oom(exc):
                if size <= 1:
                    logging.warning("[%s] out of memory in this node's attention, already at one head at a time: "
                                    "this clip doesn't fit on the card with these settings", who)
                else:
                    logging.warning("[%s] out of memory in this node's attention with %s at %d (%d heads at a "
                                    "time). Raise %s (try %d) so it's done in smaller pieces and needs less "
                                    "memory", who, where, chunks, size, where, min(heads, chunks * 2))
            raise
        put(a, b, o)
        del o
        hs = b


def _try(name, what, fn, who=WHO):
    """Run one way of doing the balanced attention. The first time it fails it's switched off (and the next way is
    used); once it has worked, a later error is a real one and is raised."""
    if _WORKS[name] is False:
        return None
    try:
        r = fn()
    except Exception as exc:
        if _WORKS[name] or _is_oom(exc):    # running out of memory says nothing about whether this way works
            raise
        _WORKS[name] = False
        logging.warning("[%s] %s doesn't work here (%s), using the next way (slower) until ComfyUI restarts",
                        who, what, exc)
        return None
    if _WORKS[name] is None:
        _WORKS[name] = True
        logging.info("[%s] balanced attention: %s", who, what)
    return r


class _Skip(Exception):
    pass


BLEND_SLICE = 8192      # tokens per slice in the last step of the balance (keeps its temporaries small)

# The blocks found to carry brightness on H3 (block search, Nov 2026): balance on these 13 holds a chain's brightness.
LIGHTING_BLOCKS = "31-33, 36-44, 47"
BLOCK_MODES = ["lighting blocks", "custom blocks"]
TAKE_FROM = ["context slice", "whole pie"]


def parse_blocks(text, who=WHO):
    """'31-33, 36-44, 47' or '31,32,33' or '31 - 33 ,47' -> sorted list of block numbers. Spaces don't matter."""
    text = re.sub(r"\s*-\s*", "-", str(text or ""))
    out = set()
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(f"[{who}] can't read '{part}' in blocks. Use numbers and ranges, like 31-33, 36-44, 47")
    return sorted(out)


def _ranges(blocks):
    out, i = [], 0
    while i < len(blocks):
        j = i
        while j + 1 < len(blocks) and blocks[j + 1] == blocks[j] + 1:
            j += 1
        out.append(str(blocks[i]) if i == j else f"{blocks[i]}-{blocks[j]}")
        i = j + 1
    return ", ".join(out)


def _held_video_latents(denoise_mask, latent_t):
    """bool [latent_t, H, W] (latent grid) - True where the video latent is held, or None."""
    if denoise_mask is None:
        return None
    m = denoise_mask[0, 0].to(torch.float32)
    if m.dim() != 3:
        return None
    if m.shape[0] == latent_t - 1:            # a back latent tacked on by Geiru Keystone's model patch: held
        m = torch.cat([m, torch.zeros_like(m[:1])], dim=0)
    if m.shape[0] != latent_t:
        return None
    return m < 0.5


def add_keystone_attention(m, balance, chosen, anchors_fn, whole=False, head_chunks=0, patch_key=KEY,
                           who=WHO):
    """Put keystone attention on model patcher m (already a clone), on blocks `chosen`. Returns m, or None (m is
    left as it was, and the console says why) when the model isn't MiniMax H3 or neither way of getting at q, k and v
    fits this ComfyUI.
    anchors_fn(lt): the latents that are keystones on this model call, as indexes into its lt video latents
    (negative counts from the back), or None = off for this call. anchors_fn(None) is asked first, as a quick on/off
    check.
    whole: take the keystone's extra pull from the whole attention, not only from the context slice.
    patch_key: the key of this caller's wrapper and per-call state. who: its name in the console."""
    diffusion_model = m.get_model_object("diffusion_model")
    h3_blocks = getattr(diffusion_model, "blocks", None)
    if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
        logging.warning(f"[{who}] model doesn't look like MiniMax H3, so the balance isn't added")
        return None
    b = float(balance)
    stats = {"logged": False}

    # ComfyUI's Model Sparse Attention swaps a block's whole attention for its sparse one, which would skip this
    # node. On model calls where the balance applies, this node's blocks run with their normal attention instead;
    # every other block stays sparse.
    def keep_dense(topts):
        replace = topts.get("patches_replace")
        dit = replace.get("dit") if isinstance(replace, dict) else None
        if not dit:
            return
        new = None
        for i in chosen:
            fn = dit.get(("double_block", i))
            if fn is None or getattr(fn, "_geiru_keeps_dense", False):
                continue

            def run(args, extra, _fn=fn, _i=i):
                original = extra["original_block"]
                if _skips_attention(_fn):
                    # a whole-block replacement that does its own attention (MAINodes' H3 Streamed Blocks)
                    topts = args.get("transformer_options") or {}
                    st = topts.get(patch_key)
                    if not (st and st.get("on", True) and st.get("key") is not None):
                        return _fn(args, extra)
                    idx = indices(topts, args["img"].shape[0], args["img"].device)
                    if idx is None:
                        return _fn(args, extra)
                    if _stream_takes_override(_stream_cfg(_fn)):
                        # the streamed block stays as it is (chunked, low memory); each chunk's attention
                        # comes here through ComfyUI's attention override and gets the balance
                        if not stats.get("stream_note"):
                            stats["stream_note"] = True
                            logging.info("[%s] H3 Streamed Blocks is on: this node's blocks (%s) stay streamed, "
                                         "with the balance applied to each chunk's attention", who, _ranges(chosen))
                        ki, ci = idx
                        before = topts.get("optimized_attention_override")
                        if before is not None:
                            sparse, under = _under_sparse(before)
                            if sparse:
                                before = under

                        def override(func, q, k, v, heads, mask=None, _before=before, **kw):
                            def plain(qg, kg, vg, hh, mk):
                                if _before is not None:
                                    return _before(func, qg, kg, vg, hh, mask=mk, **kw)
                                return func(qg, kg, vg, hh, mask=mk, **kw)
                            if mask is not None or not kw.get("skip_reshape") or q.dim() != 4:
                                return plain(q, k, v, heads, mask)

                            def own(qg, kg, vg, mask=None):
                                hh = qg.shape[1]
                                o = plain(qg, kg, vg, hh, mask)
                                return o.reshape(qg.shape[0], qg.shape[2], hh, -1).transpose(1, 2)
                            name = getattr(func, "__name__", "")
                            if _before is not None:
                                route = "own"
                            elif name == "attention_sage":
                                route = "sage"
                            elif name == "attention_pytorch":
                                # no flash (Windows): PyTorch's efficient kernel in one pass. A little slower
                                # than two passes of the model's own attention, but it needs no extra
                                # value-sized tensor per chunk, and streamed blocks are there to save memory
                                route = "flash" if _has_flash(q) else "torch"
                            else:
                                route = "own"
                            return balanced(q, k, v, ki, ci, _i, route, own)

                        return _fn({**args, "transformer_options": {**topts, "optimized_attention_override": override}},
                                   extra)
                    # its approximate modes use their own attention kernels: on calls where the balance
                    # applies, this block runs H3's normal block so this node's attention is used (more
                    # memory on those blocks); every other call stays on the replacement
                    if not stats.get("stream_note"):
                        stats["stream_note"] = True
                        logging.info("[%s] H3 Streamed Blocks is on: on keystone calls this node's blocks "
                                     "(%s) run H3's normal block so the balance applies (more memory on "
                                     "those blocks); every other block stays streamed", who, _ranges(chosen))
                    # run the block itself (not ComfyUI's original_block, which also passes attention=,
                    # a keyword some block patches, e.g. Kijai's Low VRAM block, don't take)
                    blk = m.get_model_object("diffusion_model").blocks[_i]
                    return {"img": blk(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                       transformer_options=topts)}

                def plain(a):
                    st = (a.get("transformer_options") or {}).get(patch_key)
                    if a.get("attention") is not None and st and st.get("on", True) and st.get("key") is not None:
                        a = {k: v for k, v in a.items() if k != "attention"}
                        if not stats.get("sparse_note"):
                            stats["sparse_note"] = True
                            logging.info("[%s] sparse attention is on: this node's blocks (%s) stay on normal "
                                         "attention so the balance applies; the other blocks stay sparse",
                                         who, _ranges(chosen))
                    return original(a)
                return _fn(args, {**extra, "original_block": plain})
            run._geiru_keeps_dense = True
            if new is None:
                new = dict(dit)
            new[("double_block", i)] = run
        if new is not None:
            topts["patches_replace"] = {**replace, "dit": new}

    # 1) wrapper: per model call, find the keystone rows and the context rows (video rows only)
    def wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
        if transformer_options is None:            # a fresh dict each call: state is written to it
            transformer_options = {}
        state = {"key": None, "ctx": None, "cache": {}, "on": True}
        try:
            if anchors_fn(None) is None:              # nothing to balance on this call (blend steps, window 1, ...)
                raise _Skip()
            v = x[0] if isinstance(x, (list, tuple)) else x
            lt, lh, lw = v.shape[2], v.shape[3] + (v.shape[3] % 2), v.shape[4] + (v.shape[4] % 2)
            held = _held_video_latents(kwargs.get("denoise_mask"), lt)
            if held is not None:
                held = F.pad(held.float(), (0, lw - held.shape[-1], 0, lh - held.shape[-2]), mode="replicate") > 0.5
                held = held.reshape(lt, lh // 2, 2, lw // 2, 2).all(dim=4).all(dim=2)   # [lt, rows_h, rows_w]
                anchor = torch.zeros(lt, dtype=torch.bool)
                for s in (anchors_fn(lt) or []):
                    if -lt <= s < lt:
                        anchor[s] = True
                anchor &= held.reshape(lt, -1).all(dim=1).cpu()   # only fully held latents count as anchors
                rows = held.reshape(lt, -1).cpu()
                key = (anchor[:, None] & rows).reshape(-1)
                ctx = (~anchor[:, None] & rows).reshape(-1)
                if bool(key.any()) and bool(ctx.any()):
                    state["key"], state["ctx"] = key, ctx
        except _Skip:
            pass
        except Exception as exc:
            logging.warning("[%s] could not read the noise mask: %s", who, exc)
        transformer_options[patch_key] = state
        if state["key"] is not None:
            try:
                keep_dense(transformer_options)
            except Exception as exc:
                logging.warning("[%s] could not keep its blocks off sparse attention: %s", who, exc)
        return executor(x, timestep, context, transformer_options, *args, **kwargs)

    def indices(topts, seq_len, device):
        state = topts.get(patch_key)
        layout = topts.get("minimax_h3_layout")
        if not state or not state.get("on", True) or state["key"] is None or layout is None or getattr(layout, "seq_len", None) != seq_len:
            return None
        ck = (id(layout), str(device))
        if ck in state["cache"]:
            return state["cache"][ck]
        res = None
        for a, z, kind in layout.segments:
            if kind == "video" and state["key"].numel() == z - a:
                ki = torch.nonzero(state["key"]).flatten() + a
                ci = torch.nonzero(state["ctx"]).flatten() + a
                res = (ki.to(device), ci.to(device))
                break
        state["cache"][ck] = res
        return res

    # 2) the balanced attention, for one head group: q, k, v are [1, h, T, D]. Whichever way is used, it needs
    #    the normal output, each token's keystone share and context share, and what the keystone and the context
    #    each contribute (two small passes over only those keys). The ways, fastest that fits first:
    #    - "sage": where Sage is this block's attention. One Sage pass that also returns each row's log-sum-exp;
    #      the shares are exp(log-sum-exp of that part - log-sum-exp of everything).
    #    - "flash": ComfyUI's PyTorch attention where PyTorch has its flash kernel. One flash pass that also returns
    #      each row's log-sum-exp, like Sage.
    #    - "own": any other attention the model is set to (PyTorch, Comfy Kitchen, ...). That attention runs
    #      twice: the normal pass, and once more over two marker channels, which reads the shares straight out.
    #    - "torch": PyTorch's memory-efficient kernel for everything (it returns the log-sum-exp too).
    #    - the old way: PyTorch attention with two extra value channels. Works everywhere, slowest.
    def balanced(qb, kb, vb, ki, ci, blk, route="torch", own=None, into=None):
        d = qb.shape[-1]
        scale = d ** -0.5
        B, H, T, _ = qb.shape
        S_len = kb.shape[2]
        if whole and own is not None and route in ("own", "flash", "torch"):
            # whole pie on an attention that takes a bias: the keystone's scores get +log(balance), one pass
            def with_bias():
                row = torch.zeros([1, S_len], dtype=kb.dtype, device=kb.device)
                row[0, ki] = math.log(max(b, 1e-6))
                return own(qb, kb, vb, mask=row)
            out = _try("mask", "a bias on the keystone, in the attention the model is set to", with_bias, who)
            if out is not None:
                if not stats["logged"]:
                    stats["logged"] = True
                    try:                                    # one extra measuring pass, once, for the console
                        _, lse = _torch_lse(qb, kb, vb, scale)
                        _, lseK = _torch_lse(qb, kb.index_select(2, ki), vb.index_select(2, ki), scale)
                        pK = torch.exp(lseK - lse)
                        log_shares(blk, ki, pK, b * pK / (1.0 + (b - 1.0) * pK))
                    except Exception:
                        logging.info("[%s] balance x%.2f from the whole pie on block %s", who, b, blk)
                return _flat(out, into)
        kK, vK = kb.index_select(2, ki), vb.index_select(2, ki)
        kC, vC = (None, None) if whole else (kb.index_select(2, ci), vb.index_select(2, ci))

        def with_lse(main, small=_torch_lse):
            out, lse = main()
            oK, lseK = small(qb, kK, vK, scale)
            if whole:                                # whole pie: the context's part isn't needed
                return out, oK, None, torch.exp(lseK - lse).unsqueeze(-1), None
            oC, lseC = small(qb, kC, vC, scale)
            return out, oK, oC, torch.exp(lseK - lse).unsqueeze(-1), torch.exp(lseC - lse).unsqueeze(-1)

        def with_own():
            out = own(qb, kb, vb)
            mark = vb.new_zeros(B, H, S_len, d)
            mark[:, :, ki, 0] = 1.0
            mark[:, :, ci, 1] = 1.0
            shares = own(qb, kb, mark)
            del mark
            pK = shares[..., 0:1].float().clamp_(0.0, 1.0)
            pC = shares[..., 1:2].float().clamp_(0.0, 1.0)
            del shares
            oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
            oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
            return out, oK, oC, pK, pC

        r = None
        if route == "flash":
            r = _try("flash", "PyTorch's flash kernel, one pass",
                     lambda: with_lse(lambda: _flash_lse(qb, kb, vb, scale), _flash_lse), who)
        if route == "sage":
            r = _try("sage", "Sage", lambda: with_lse(lambda: _sage_lse(qb, kb, vb, scale)), who)
        if r is None and own is not None and route in ("sage", "own", "flash"):
            r = _try("own", "the attention the model is set to", with_own, who)
        if r is None:
            r = _try("torch", "PyTorch's memory-efficient kernel", lambda: with_lse(lambda: _torch_lse(qb, kb, vb, scale)),
                     who)
        if r is not None:
            out, oK, oC, pK, pC = r
            return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into)
        # the old way: full pass, two extra value channels = keystone share and context share
        ind = vb.new_zeros(S_len, 2)
        ind[ki, 0] = 1.0
        ind[ci, 1] = 1.0
        pad = (-(d + 2)) % 8
        v2 = torch.cat([vb, ind.view(1, 1, S_len, 2).expand(B, H, S_len, 2), vb.new_zeros(B, H, S_len, pad)], dim=-1)
        full = F.scaled_dot_product_attention(qb, kb, v2, scale=scale)
        out = full[..., :d]
        pK = full[..., d:d + 1].float()
        pC = full[..., d + 1:d + 2].float()
        del full, v2
        oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
        oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
        return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into)

    def log_shares(blk, ki, pK, new_pK, pC=None, new_pC=None):
        a, n = float(pK.float().mean()), float(new_pK.float().mean())
        msg = (f"[{who}] balance x{b:g} ({'whole pie' if whole else 'context slice'}), block {blk}, first step: "
               f"keystone gets {a * 100:.1f}% -> {n * 100:.1f}% of the attention ({n / max(a, 1e-9):.1f}x)")
        if pC is not None:
            msg += f", carried frames {float(pC.mean()) * 100:.1f}% -> {float(new_pC.mean()) * 100:.1f}%"
        logging.info(msg)

    def finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d, into=None):
        if whole:
            # the keystone's weights x balance, then everything renormalised: every other part gives up a little
            z = 1.0 + (b - 1.0) * pK
            # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
            for t0 in range(0, T, BLEND_SLICE):
                sl = slice(t0, t0 + BLEND_SLICE)
                o = out[:, :, sl].float()
                o.add_((b - 1.0) * pK[:, :, sl] * oK[:, :, sl].float()).div_(z[:, :, sl])
                out[:, :, sl] = o.to(out.dtype)
                del o
            if not stats["logged"]:
                stats["logged"] = True
                log_shares(blk, ki, pK, b * pK / z)
            return _flat(out, into)
        sh = pK + pC
        denom = b * pK + pC
        new_pK = torch.where(denom > 1e-12, sh * b * pK / denom.clamp_min(1e-12), pK)
        delta = new_pK - pK                                         # keystone gains delta, context loses delta
        # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
        for t0 in range(0, T, BLEND_SLICE):
            sl = slice(t0, t0 + BLEND_SLICE)
            o = oK[:, :, sl].float()
            o.sub_(oC[:, :, sl].float()).mul_(delta[:, :, sl]).add_(out[:, :, sl].float())
            out[:, :, sl] = o.to(out.dtype)
            del o
        if not stats["logged"]:
            stats["logged"] = True
            log_shares(blk, ki, pK, new_pK, pC, sh - new_pK)
        return _flat(out, into)

    def chunks(attn, topts):
        # head groups keep the memory down (heads are independent, so the result is the same);
        # this node's head_chunks, or on auto (0) Kijai's low VRAM head_chunks when it's set
        return max(1, min(int(head_chunks) or int(topts.get("minimax_head_chunks", 4) or 4), attn.heads))

    def attend(attn, q, k, v, ki, ci, blk, route, own, n, out):
        """The balanced attention of one block, one head group at a time: q, k, v [1, heads, s, head_dim] -> written
        into out [s, heads * head_dim]."""
        if route == "flash" and not _has_flash(q):
            route = "own"
        hd = attn.head_dim

        def run(a, z):
            return balanced(q[:, a:z], k[:, a:z], v[:, a:z], ki, ci, blk, route, own, into=out[:, a * hd:z * hd])

        def put(a, z, o):
            if o is not None:               # None: balanced() wrote it straight into out
                out[:, a * hd:z * hd] = o.squeeze(0)

        _by_head_groups(run, put, [attn.heads // n + (1 if i < attn.heads % n else 0) for i in range(n)],
                        heads=attn.heads, who=who)

    # 3) on each chosen block, a forward that only acts on calls where the balance applies; every other call goes to
    #    the forward that was there before, untouched. Two ways to get at the block's q, k and v:
    #    - "override", on H3's own forward: H3's forward runs as it is, and its one attention call comes to this
    #      engine through ComfyUI's attention override, set for that call only (an override that was already there
    #      still does the attention passes). Nothing of H3's forward is copied, so a change upstream in how H3 builds
    #      q, k and v carries over.
    #    - "copy", on a forward another node put there (Kijai's low VRAM or Sage patches, ...), which may not go
    #      through ComfyUI's attention: this engine's own copy of H3's forward makes q, k and v. Takes the input as a
    #      tensor or as Kijai's one-item list.
    def make_forward(prev, blk, stock, path, copy_ok):
        prev_fn = getattr(prev, "__func__", prev)
        prev_sage = "sage" in getattr(prev_fn, "__name__", "").lower()                 # Kijai's Sage patch
        through_comfy = stock or bool(getattr(prev_fn, "_uses_optimized_attention", False))  # H3's own / low VRAM

        def how(attn, topts):
            """Which attention this block would use without this node -> (route, own attention or None)."""
            if prev_sage:
                # a Sage patch (Kijai's, the AMD one): Sage with the log-sum-exp when that works on this card,
                # else plain Sage twice
                return "sage", _sage_plain
            if not through_comfy:
                return "torch", None                 # some other attention patch: can't call it, so PyTorch
            override = topts.get("optimized_attention_override")
            if override is not None:
                sparse, under = _under_sparse(override)
                if sparse:                           # this block stays dense: call what is under the sparse override
                    topts = dict(topts)
                    if under is None:
                        topts.pop("optimized_attention_override", None)
                    else:
                        topts["optimized_attention_override"] = under
            pref = getattr(attn, "comfy_attention", None) if stock else None
            kw = {"preferred_attention": pref} if pref is not None else {}

            def own(qg, kg, vg, mask=None):
                h = qg.shape[1]
                o = comfy_attention.optimized_attention(qg, kg, vg, h, mask=mask, skip_reshape=True,
                                                        transformer_options=topts, **kw)
                return o.reshape(qg.shape[0], qg.shape[2], h, -1).transpose(1, 2)

            picked = "optimized_attention_override" in topts or getattr(pref, "function", None) is not None
            default = getattr(comfy_attention.optimized_attention, "__name__", "")
            if not picked and default == "attention_sage":
                return "sage", own
            # ComfyUI on its PyTorch attention: one pass on the flash kernel where PyTorch has it (attend()
            # checks), otherwise the same two passes as any other attention
            return ("flash" if not picked and default == "attention_pytorch" else "own"), own

        def through_override(self, x, rope_freqs, topts, idx):
            """H3's own forward, with this call's attention done here. -> (its output, whether the attention came)."""
            ki, ci = idx
            route, own = how(self, topts)
            n = chunks(self, topts)
            before = topts.get("optimized_attention_override")
            if before is not None:
                sparse, under = _under_sparse(before)
                if sparse:
                    before = under
            s_len, dtype, device = x.shape[0], x.dtype, x.device
            shape = (1, self.heads, s_len, self.head_dim)
            came = []

            def override(func, q, k, v, heads, mask=None, **kw):
                if (came or mask is not None or not kw.get("skip_reshape") or kw.get("skip_output_reshape")
                        or not all(torch.is_tensor(t) and tuple(t.shape) == shape for t in (q, k, v))):
                    # not the call this was set up for: the attention it would have had
                    if before is not None:
                        return before(func, q, k, v, heads, mask=mask, **kw)
                    pf = getattr(getattr(self, "comfy_attention", None), "function", None)
                    return (pf or func)(q, k, v, heads, mask=mask, **kw)
                came.append(True)
                out = torch.empty((s_len, self.heads * self.head_dim), dtype=dtype, device=device)
                attend(self, q, k, v, ki, ci, blk, route, own, n, out)
                return out.unsqueeze(0)

            y = prev(x, rope_freqs=rope_freqs, transformer_options={**topts, "optimized_attention_override": override})
            return y, bool(came)

        def with_copy(self, x, rope_freqs, topts, idx):
            """This engine's copy of H3's attention forward, with the balanced attention in it."""
            if isinstance(x, list):
                x = x.pop()                                          # Kijai's low VRAM block hands h over in a list
            ki, ci = idx
            s_len = x.shape[0]
            device, dtype = x.device, x.dtype
            q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
            del x
            v = v.view(s_len, self.heads, self.head_dim)
            if rope_freqs is not None:
                q = q.view(1, s_len, self.heads, self.head_dim)
                k = k.view(1, s_len, self.heads, self.head_dim)
                qw = comfy.model_management.cast_to(self.q_norm.weight, device=device)
                kw = comfy.model_management.cast_to(self.k_norm.weight, device=device)
                rot = rope_freqs.shape[-3] * 2
                if comfy.model_management.in_training:
                    q, k = comfy.quant_ops.ck.rms_rope_split_half(
                        q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                else:
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                q = q[0]
                k = k[0]
            else:
                q = self.q_norm(q.view(s_len, self.heads, self.head_dim))
                k = self.k_norm(k.view(s_len, self.heads, self.head_dim))
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            route, own = how(self, topts)
            out = torch.empty((s_len, self.heads * self.head_dim), dtype=dtype, device=device)
            attend(self, q, k, v, ki, ci, blk, route, own, chunks(self, topts), out)
            del q, k, v
            return self.out_proj(out)

        def forward(self, x, rope_freqs=None, transformer_options=None):
            if transformer_options is None:
                transformer_options = {}
            topts = transformer_options if isinstance(transformer_options, dict) else {}
            state = topts.get(patch_key)
            if not state or not state.get("on", True) or state.get("key") is None:
                return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
            xt = x[0] if isinstance(x, list) else x
            idx = indices(topts, xt.shape[0], xt.device)
            if idx is None:
                return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
            if path == "override" and not isinstance(x, list) and not stats.get("missed"):
                y, came = through_override(self, x, rope_freqs, topts, idx)
                if came:
                    return y
                stats["missed"] = True
                if not copy_ok:
                    logging.warning("[%s] H3's attention on block %s didn't come through ComfyUI's attention "
                                    "override (another node may have replaced it), and this pack's copy of H3's "
                                    "attention doesn't fit this ComfyUI: the balance is off until ComfyUI restarts",
                                    who, blk)
                    return y
                logging.warning("[%s] H3's attention on block %s didn't come through ComfyUI's attention override "
                                "(another node may have replaced it): using this pack's copy of H3's attention "
                                "forward instead", who, blk)
                del y
            if not copy_ok:
                return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
            return with_copy(self, x, rope_freqs, topts, idx)
        return forward

    plan, others, skipped = [], set(), []
    can_override = None
    for i in chosen:
        if i >= len(h3_blocks):
            continue
        attn = h3_blocks[i].attn
        key_name = f"diffusion_model.blocks.{i}.attn.forward"
        prev = m.object_patches.get(key_name)
        stock = prev is None
        copy_ok = _copy_fits(attn)
        if stock:
            if can_override is None:
                can_override = _override_reaches(attn)
            path = "override" if can_override and _override_fits(attn) else ("copy" if copy_ok else None)
            prev = types.MethodType(type(attn).forward, attn)
        else:
            path = "copy" if copy_ok else None
        if path is None:
            skipped.append(i)
            continue
        if not stock:
            others.add(getattr(getattr(prev, "__func__", prev), "__name__", "patch"))
        plan.append((key_name, attn, prev, i, stock, path, copy_ok))
    if skipped:
        why = ("ComfyUI's attention doesn't take an attention override here, and this pack's copy of H3's "
               "attention forward doesn't fit this ComfyUI (update the pack)")
        if not plan:
            logging.warning(f"[{who}] {why}, so the balance isn't added")
            return None
        logging.warning(f"[{who}] blocks {_ranges(skipped)} left without the balance: {why}")

    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, patch_key, wrapper)
    for key_name, attn, prev, i, stock, path, copy_ok in plan:
        m.add_object_patch(key_name, types.MethodType(make_forward(prev, i, stock, path, copy_ok), attn))
    if others:
        logging.info(f"[{who}] sits on top of the attention patch already on those blocks ({', '.join(sorted(others))}); "
              f"it takes over only where the balance applies")
    return m

"""Stub of comfy.ldm.modules.attention.optimized_attention: PyTorch SDPA with ComfyUI's calling convention.

Named attention_pytorch like ComfyUI's PyTorch attention, so the keystone attention nodes pick the same routes they
pick on a stock install. Honours transformer_options["optimized_attention_override"] like upstream's wrap_attn.
"""
import torch.nn.functional as F


def _raw(t):
    return getattr(t, "tensor", t)       # upstream's AttentionTensorContainer keeps the tensor in .tensor


def attention_pytorch(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False,
                      **kwargs):
    q, k, v = _raw(q), _raw(k), _raw(v)
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = (t.view(b, -1, heads, dim_head).transpose(1, 2) for t in (q, k, v))
    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
    if skip_output_reshape:
        return out
    return out.transpose(1, 2).reshape(b, -1, heads * dim_head)


def optimized_attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False,
                        **kwargs):
    kwargs.pop("preferred_attention", None)
    topts = kwargs.get("transformer_options") or {}
    override = topts.get("optimized_attention_override")
    if override is not None:
        return override(attention_pytorch, q, k, v, heads, mask=mask, attn_precision=attn_precision,
                        skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    return attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                             skip_output_reshape=skip_output_reshape, **kwargs)


optimized_attention.__name__ = "attention_pytorch"

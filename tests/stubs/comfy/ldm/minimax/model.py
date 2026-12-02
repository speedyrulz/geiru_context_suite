"""Stub of the MiniMax H3 attention block and packed layout, mirroring upstream's forward (no rope: no comfy_kitchen)."""
from torch import nn

from comfy.ldm.modules.attention import optimized_attention


class ComfyAttention:
    def __init__(self):
        self.function = None


class AttentionTensorContainer:
    def __init__(self, tensor):
        self.tensor = tensor


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps=1e-6, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = nn.Linear(inner, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        if rope_freqs is not None:
            raise NotImplementedError("the stub has no rope; the rope path is tested against real ComfyUI")
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        q = self.q_norm(q.view(s, self.heads, self.head_dim))
        k = self.k_norm(k.view(s, self.heads, self.head_dim))
        q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        out = optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=None,
                                  skip_reshape=True, transformer_options=transformer_options)
        return self.out_proj(out.squeeze(0))


class PackedLayout:
    """Only the parts the pack reads: seq_len and segments [(start, end, kind)]. Upstream order without keyframes or
    references: text, then the target audio (2 rows per step), then the target video (2x2 patches), always last.
    H3 pads the latent to the patch size before building the layout, so latent_h / latent_w are even here."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        n_video = latent_t * (latent_h // 2) * (latent_w // 2)
        self.segments = []
        row = 0
        for kind, n in (("text", text_len), ("audio", audio_t * 2), ("video", n_video)):
            if n or kind != "audio":
                self.segments.append((row, row + n, kind))
                row += n
        self.seq_len = row

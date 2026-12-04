"""Geiru Keystone Attention.

Every token's attention is one pie that adds up to 100%: prompt, reference pictures, audio, the new frames,
the carried context (held frames from the last clip) and the keystone (clip 1's clean frame, grafted by
Geiru Keystone). This node leaves every slice exactly the size H3 would make it, except one: the slice
shared by the keystone and the carried context. Inside that slice only, `balance` moves attention from the
carried context to the keystone (balance > 1) or back (balance < 1). Prompt, references, audio and the new
frames keep exactly what they would normally get.

How it works (per attention call, per token, per head, exact):
- One normal attention pass, with two extra value channels that read out the keystone's share (pK) and the
  context's share (pC) of each token's attention.
- Two small passes over only the keystone keys and only the context keys give what each part contributes.
- Inside the shared slice S = pK + pC, the keystone gets S * b*pK / (b*pK + pC) instead of pK; the context
  gets the rest of S. The output is corrected by that shift. Everything outside S is untouched.

Needs Geiru Keystone in front (its av_latent goes into `latent`). Follows Geiru Context's
degradation_protection switch: off = pass through, like Keystone / Late Lock / Context Noise.
"""

import logging

from .geiru_balanced_attention import (BLOCK_MODES, KEY, LIGHTING_BLOCKS, TAKE_FROM, WHO, _ranges,
                                       add_keystone_attention, parse_blocks)


class GeiruKeystoneAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The model, after your other model patches (right before the guider)."}),
            "latent": ("LATENT", {"tooltip": "Geiru Keystone's av_latent output. Tells this node which latents are "
                                             "the keystone (and capstone) and whether degradation protection is on. "
                                             "Only read: the latent still goes from Keystone to the sampler as before."}),
            "balance": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100000.0, "step": 0.01, "round": 0.01,
                "tooltip": "A weight on the keystone. 20 = each keystone token counts 20 times as much as it "
                           "normally would when attention is shared out. 1 = off.\n"
                           "context slice: shares out only between the keystone and the carried frames, so 20 ends up as "
                           "about 4x the keystone's normal attention (tops out around 6x).\n"
                           "whole pie: shares out with everything, so 20 ends up as about 8x (no limit).\n"
                           "Measured on the lighting blocks; varies by scene. The console shows the exact amount for "
                           "your shot when sampling starts."}),
            "block_mode": (BLOCK_MODES, {"default": "lighting blocks",
                "tooltip": "lighting blocks = the 13 blocks found to carry brightness (31-33, 36-44, 47). "
                           "custom blocks = type your own below."}),
            "blocks": ("STRING", {"default": LIGHTING_BLOCKS, "multiline": False,
                "tooltip": "Which transformer blocks (0-49) to apply it in, for custom blocks. Ranges and single "
                           "numbers, commas between: 31-33, 36-44, 47  or  31,32,33. Spaces don't matter."}),
            "head_chunks": ("INT", {"default": 0, "min": 0, "max": 64,
                "tooltip": "How many pieces this node's attention is done in. More pieces = less memory, a little "
                           "slower. Same result either way.\n"
                           "Only applies to the blocks chosen above (the keystone attention blocks). Every other block "
                           "keeps its normal settings.\n"
                           "0 = auto: follows Kijai's Low VRAM head_chunks if it's set, otherwise 4.\n"
                           "Out of memory in this node? Raise it (try 8, then 14)."}),
            "enabled": ("BOOLEAN", {"default": True}),
            "take_from": (TAKE_FROM, {"default": "context slice",
                "tooltip": "Who gives up attention so the keystone can pull harder.\n"
                           "context slice (default, recommended): only the carried frames give it up; the prompt, "
                           "references, audio and new frames keep their exact share. Holds the keystone's look best, "
                           "at the cost of a slight sampling slowdown (about 5-10%).\n"
                           "whole pie: everything gives up a little. Close to no speed cost on any attention, but holds "
                           "the keystone's look less well."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "Geiru Context Suite"
    DESCRIPTION = ("Moves attention between the keystone and the carried context only, keeping every other part of "
                   "H3's attention exactly the same. Plug Geiru Keystone's av_latent into latent. Follows the "
                   "degradation_protection switch on Geiru Context. Works with any attention setup (plain, Kijai's low "
                   "VRAM or Sage patches): on its own blocks it does the balanced attention itself, only where the balance "
                   "applies, and leaves everything else to whatever attention is set.")

    def patch(self, model, latent, balance, block_mode, blocks, enabled, take_from="context slice", head_chunks=0,
              **_old_settings):
        # **_old_settings: start_step / end_step from older workflows are ignored
        whole = str(take_from).strip().lower().startswith("whole")
        if not enabled or abs(balance - 1.0) < 1e-6:
            return (model,)
        if isinstance(latent, dict) and latent.get("geiru_protection", True) is False:
            logging.info(f"[{WHO}] degradation protection off - passing through")
            return (model,)
        slots = sorted(set(int(s) for s in (latent.get("clown_keyframe_slots") or []))) if isinstance(latent, dict) else []
        has_back = isinstance(latent, dict) and latent.get("clown_keyframe_back") is not None
        if not slots and not has_back:
            logging.info(f"[{WHO}] no keystone on this shot (first shot, Keystone off or not in front) - passing through")
            return (model,)

        chosen = parse_blocks(LIGHTING_BLOCKS if block_mode == "lighting blocks" else blocks)
        if not chosen:
            logging.info(f"[{WHO}] no blocks given - passing through")
            return (model,)
        logging.info(f"[{WHO}] balance x{float(balance):g} on {len(chosen)} blocks ({block_mode}): {_ranges(chosen)}"
              f"{', taken from the whole pie' if whole else ''}")

        def anchors(lt):
            if lt is None:
                return []                                   # on for every model call
            out = [s for s in slots if 0 <= s < lt]         # keystone slots at the front
            if has_back:
                out.append(-1)                              # the capstone tacked onto the back
            return out

        m = add_keystone_attention(model.clone(), float(balance), chosen, anchors, whole=whole,
                                   head_chunks=int(head_chunks or 0), patch_key=KEY, who=WHO)
        if m is None:                                       # not H3, or this ComfyUI doesn't fit (it said why)
            return (model,)
        return (m,)


NODE_CLASS_MAPPINGS = {"GeiruKeystoneAttention": GeiruKeystoneAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"GeiruKeystoneAttention": "Geiru Keystone Attention"}

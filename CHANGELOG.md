# Changelog

## 1.2.1

Code clean-up with the same output: seeded renders give the same latents as 1.2.0. Saved workflows keep their settings.

### Geiru Keystone Attention and Hybrid Windows' keystone_attention
- **One engine for both.** They had two copies of the same ~600 lines, each with its own record of which attention kernels work.
- **H3's own attention forward runs as it is** on blocks no other node has patched. The balance comes in through ComfyUI's attention override, for that one call, so a change in how ComfyUI's H3 builds q, k and v carries over. Before, the pack ran its own copy of that forward.
- The copy is still used under another node's attention patch (Kijai's Sage or low VRAM patches, for example). It's also the fallback if H3's attention call doesn't reach the override, with a warning in the console.
- **Checked before sampling.** If neither way fits the installed ComfyUI, the node passes through with a message saying why, instead of failing in the sampler.

### Console
- Messages go through Python's `logging` instead of `print`, all starting with `[Geiru …]`. Most are INFO, which ComfyUI shows by default. Settings that couldn't be used as given, and parts that were skipped, are WARNINGs.
- Geiru Context and Geiru Anchoring messages now say `[Geiru Context]` and `[Geiru Anchoring]` (they said "… Experimental"). Chain's say `[Geiru Chain]`.
- Geiru Save Latent logs one line per save instead of two.

### Smaller changes
- Geiru Context and Geiru Anchoring share one hold function (they were ~80% the same). Checked against the old code over 48,004 setting combinations: the same latents, masks and messages.
- Geiru Chain uses the same "stay inside the output folder" check as Load / Save Latent and the Shot Counter. On Windows, a path that differs only in upper/lower case is no longer refused.
- Geiru Context's frame labels use 🎪, next to Anchoring's 🤡. 🎈 now only marks settings that must stay the same for a whole take (Hybrid Windows, Window Director).
- Dead code removed.

### Checked on a GPU
Seeded renders on the same RTX 5060 Ti (16 GB) and H3 Ref2VA int8 model as 1.2.0 (512x288, 8 steps, er_sde), compared with `tools/compare_latents.py`. All 14 latents were bit-identical to 1.2.0's:
- ComfyUI on PyTorch attention:
  - A 3-shot chain through Context, Context Noise, Keystone, Late Lock and Keystone Attention (PyTorch's flash kernel).
  - Keystone Attention taking from the whole pie.
  - The same shot under two stand-in attention patches: one that goes through ComfyUI's attention, like Kijai's low VRAM patch (the copy, flash kernel), and one that doesn't (the copy, PyTorch's memory-efficient kernel).
  - Hybrid Windows with `keystone_attention` on.
- ComfyUI on split attention, and on Sage attention: a 2-shot chain and the whole pie.
- Model Sparse Attention, with every block but Keystone Attention's in `dense_blocks`. Model Sparse Attention on all blocks gives a different render each time, even with the same version and seed, so it can't be compared bit for bit. Two 1.2.0 renders differed as much as 1.2.0 and 1.2.1 did.

Not checked on a GPU:
- Sage with the log-sum-exp. The test machine's SageAttention (1.0.6, the newest on PyPI) can't return it, so both versions used the same fallback.
- MAINodes' H3 Streamed Blocks and Kijai's patches. They weren't installed.

## 1.2.0

Faster and lighter on disk, with the same output: seeded renders give the same latents as 1.1.25, bit for bit (checked on a GPU, see below). Saved workflows keep their settings.

### Geiru Hybrid Windows
- **Crash protection writes about 16x less.** After every window it saved the whole video's progress again. Now each window saves only the latents it made, plus a small manifest. A 2-minute 720p run with 16 windows wrote 9.4 GB and spent 9.1 s saving; now 0.6 GB and 0.4 s. A crashed run picks up exactly where it was.
- Progress saved by 1.1.x can't be picked up. It is removed, with a message in the console.

### Geiru Window Director
- **Each window file is read once per take**, not again on every press. A 16-window take with `keep_late_steps` on read 13.4 GB from disk over its presses; now it reads nothing back while ComfyUI stays up. After a restart, Rewind to window 16 reads 0.5 GB instead of 1.6 GB.
- With `keep_late_steps`, a window's later steps go in their own file (`window_NNN_late.pt`), read only by Blend all and Replace.
- A window's preview isn't stored when it's the same as its pinned latents (the usual case).
- Takes saved by 1.1.x still load.

### Geiru Keystone, Late Lock, Context Noise
- **Keystone keeps the source clip** until its file changes, instead of loading the whole clip again for every shot. A re-rolled source clip is loaded again.
- **One restore step after sampling** instead of one per node. Context Noise, Keystone and Late Lock each added their own, so the finished latent was unpacked, copied and packed two or three times.
- Context Noise finds the held latents with one GPU sync instead of one per latent.

### New defaults
- **Geiru Anchoring:** `drop_last` 0 / `drop_first` 17, the mirror of Context's `drop_last` 17, as in the bundled Context + Anchoring workflows. The README now recommends `tail_frames` 39 (the same as Context Trim's `overlap_frames`): with 56 against Trim's 39, every join showed 17 frames twice.

### Checked on a GPU
Seeded renders on an RTX 5060 Ti (16 GB) with the H3 Ref2VA int8 model (512x288, 8 steps, er_sde), compared with `tools/compare_latents.py`. All 20 latents were bit-identical to 1.1.25's:
- Hybrid Windows: 294 frames in 3 windows, with keystone swap and the back capstone.
- The same run with ComfyUI killed after window 1 and started again. It picked up at window 2 and gave the same latents as the run that wasn't stopped.
- Window Director: 14 presses on one take. These were Run, Approve, Blend all, Blend all from a later step (`keep_late_steps`), Replace, Rewind with a new seed, and a Re-roll after the blend.
- A 3-shot chain through Context, Context Noise, Keystone, Late Lock and Keystone Attention. Shot 3 used the kept source clip.

## 1.1.25

Bug fixes. Saved workflows keep their settings: the new defaults only apply to nodes you add from now on.

### Geiru Chain
- **Works behind HTTPS reverse proxies** (nginx, RunPod, cloudflared, …). The buttons used to get "Origin does not match Host". Chain then took that to mean clip 1 wasn't saved and made it again over the saved one.
- **Errors are shown on the node** instead of being read as "not saved" or "nothing to remove". Nothing is queued when the check fails.
- **The buttons come back when ComfyUI turns a run down** (a missing input, a bad value). They used to stay dead until the page was reloaded. While a shot is running, the Chain button reads **Stop**, and Stop always frees the buttons.
- **Clear latents asks first** and shows how many files it will delete. It now deletes only the Save node's own numbered shots, so other prefixes in the same folder are left alone.
- **Only its own run counts.** Another queued workflow finishing, or a Cancel in another browser tab, no longer moves the chain on or stops it.

### Geiru Window Director
- **A cancelled Re-roll or Rewind keeps the take.** The window being replaced and the ones after it were deleted before the new one was made. A cancel or an out-of-memory error then broke the take.
- Like Chain: the buttons come back when ComfyUI turns a run down, **Direct** reads **Stop** while a window is rendering, and only its own run counts.
- **Reset** now refuses requests from other sites. It deletes a folder, and ComfyUI's own check only covers a server on a loopback address.

### Geiru Context Trim
- **`last_shot` 0 (the new default) means "not known"**, for a chain that runs until Stop. Every clip's end is cut, so joins no longer repeat 17 frames after clip 10.
- Only the last shot itself keeps its end. A shot past `last_shot` is cut, with a warning.
- New outputs **`tail_images` / `tail_audio`**: the cut end of the clip, to add after the final clip once the chain stops. They go after the old outputs, so existing links are unchanged.

### New defaults
- **Geiru Context:** `drop_last` 17 / `drop_first` 0, the recommended setup that the README, Context Trim and every bundled workflow use.
- **Geiru Shot Counter:** `follow motion context` (follows the Save Latent, like Chain), with prefix `h3_context/clip`. `increment after accept` is still there for saved workflows; it only works with the separate Geiru Prophecy Sampler.

### Smaller fixes
- **Hybrid Windows crash protection** no longer resumes a crashed run after you change the input latent (say a different held clip), its noise mask, the keystone image or keystone attention's settings. With crash protection off, a leftover progress file is removed.
- **Shot Counter** can't read folders outside ComfyUI's output folder (`../output_x/...`).
- **Keystone Attention** no longer keeps its state in a shared default between calls.
- Clearer console messages: Context and Anchoring say whether the overlap was shortened to fit a short clip or to a block boundary. Context Noise says when the noise mask doesn't match the latent (a wiring problem) instead of "first shot?".

### Packaging
- Removed an unused 23 MB demo video and its thumbnail from the package.

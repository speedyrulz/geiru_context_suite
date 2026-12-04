# Changelog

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

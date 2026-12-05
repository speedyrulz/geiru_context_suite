# Geiru Context Suite: audit and update plan

**Audited:** v1.1.24 (`d7e55cf`): all 11 Python modules (~4.9k lines), the 8 web extensions (~1.4k lines), `pyproject.toml`, the registry workflow and the example workflows.
**Checked against:** ComfyUI master `82994d9` (2026-12-02), for every ComfyUI API the pack uses.

How each finding was checked:
- **Reproduced**: the code was run (with ComfyUI stubbed) and the failure was seen.
- **Traced**: the code path was followed by hand, including the upstream ComfyUI source.
- **Needs GPU**: an inference from reading the code; only a real render can confirm it.

This container has no GPU and no PyTorch, so nothing here has been run end to end. Phase 0 sets up the tests and tooling needed to check each later change.

---

## At a glance

| ID | Severity | What | Where |
|---|---|---|---|
| B1 | High | Chain buttons get a 403 behind any HTTPS reverse proxy, so Chain re-renders and **overwrites clip 1** and Clear latents fails silently | `clown_chain.py:106-131`, `web/clown_chain.js:104-132` |
| B2 | High | Chain buttons stay locked after ComfyUI rejects a prompt; only a page reload frees them | `web/clown_chain.js:249-255, 332-344` |
| B3 | High | A cancelled or failed Re-roll/Rewind in Window Director **deletes saved windows** and leaves the take broken | `window_director.py:558-560` |
| B4 | Medium | Clear latents has no confirmation and deletes every numbered file in the folder, whatever its prefix | `web/clown_chain.js:367-382`, `clown_chain.py:64-85` |
| B5 | Medium | Shot Counter's default mode ("increment after accept") does nothing without the removed Prophecy node | `nodes.py:598-606` |
| B6 | Medium | Geiru Context's default drops are the reverse of the README and of all 12 bundled workflows | `nodes.py:268-273` |
| B7 | Medium | Context Trim's `last_shot = 10` default repeats 17 frames at every join after clip 10 | `geiru_context_trim.py:55-57, 79` |
| B8 | Low | Shot Counter's folder check can be escaped (`../output_secret/...`) | `nodes.py:611-634, 662-669` |
| B9 | Low | `POST /geiru_window_director/reset` (rmtree) has no same-origin check | `window_director.py:665-675` |
| B10 | Low | A mutable default `transformer_options={}` is written to in the keystone attention wrappers | `keystone_attention.py:409,432`, `hybrid_keystone_attention.py:332,357` |
| B11 | Low | Hybrid crash protection can resume a stale run after the input latent or attention settings change | `clown_hybrid_windows.py:119-127, 158-165` |
| B12 | Low | Chain and Director react to *any* prompt finishing, not only their own | `web/clown_chain.js:287-289`, `web/window_director.js:289-292` |
| B13 | Trivial | Misleading console messages | `nodes.py:337-339, 491-493`, `clown_context_noise.py:38-39, 101-102` |
| P1 | High | Crash protection writes ~0.6 GB per window (~9 GB per 16-window 2-min run) | `clown_hybrid_windows.py:717-726` |
| P2 | Medium | Window Director re-reads every earlier window file on every press (O(n²)), with duplicated data | `window_director.py:235-258, 322-350, 434-445` |
| P3 | Low/Med | Keystone loads the whole source clip from disk on every shot to use 1-2 latents | `clown_keyframe.py:128-142, 223-224` |
| P4 | Low | Restore wrappers stack up (2-3 output clones per run) | `clown_keyframe.py:113-120` |
| P5 | Low | Load Latent clones freshly loaded tensors (2x peak RAM) | `geiru_latent_io.py:256-257` |
| P6 | Low | Held-latent scans do one GPU sync per latent | `clown_context_noise.py:41` |
| P7 | Investigate | Cropped window passes allocate full-length tensors per model call / per step | `clown_hybrid_windows.py:243-252, 642-648` |
| R1-R8 | - | Two copies of the attention engine, an H3 attention forward rewritten by hand, other duplication, no tests/CI | see §3 |
| K1-K4 | - | 23 MB of unused media shipped, pyproject gaps, fork/publish notes | see §4 |
| F1-F8 | - | New features, ranked | see §5 |

---

## 1. Bugs

### B1 (High): Chain buttons fail behind HTTPS reverse proxies, and Chain overwrites clip 1
`_host_parts` (`clown_chain.py:106-112`) assumes port **80** when the `Host` header has no port. `_origin_parts` assumes **443** for an `https://` Origin. Behind any proxy that forwards `Host` without a port (nginx `proxy_set_header Host $host`, RunPod, cloudflared…), every `POST /clown_chain/*` gets **403 "Origin does not match Host"**.

The JS treats any non-OK reply as "clip 1 not saved" (`web/clown_chain.js:111`). So pressing **Chain** at Load 0 / Save 1 renders clip 1 again and **overwrites the existing clip 1**. **Clear latents** shows "No numbered chain slots to remove" and deletes nothing.

- **Fix:** compare the way ComfyUI's own middleware does (`server.py:225-228`): if either side has no explicit port, compare hostnames only. In the JS, show HTTP errors instead of mapping them to "doesn't exist", and never queue clip 1 again when the check *failed*. It should only do that when the server *answered* "doesn't exist".
- **Checked:** Reproduced. `_reject_csrf(Host="comfy.example.com", Origin="https://comfy.example.com")` returns `(403, 'Origin does not match Host.')`.

### B2 (High): Chain buttons stay locked after a rejected prompt
`queueOnce` sets `awaiting = true` and then calls `app.queuePrompt`. When ComfyUI rejects the prompt at validation (a missing input or a bad value), no `execution_*` websocket event ever arrives. `awaiting` never clears, and every button handler returns early on `awaiting`. The node stays dead until the page is reloaded.
- **Fix:** Window Director already handles this (`web/window_director.js:227-261`): it checks `queuePrompt`'s return value, then polls `/queue` after 1.5 s. Move that into a small shared helper, use it in both nodes, and add a "Stop" that always frees the buttons.
- **Checked:** Traced.

### B3 (High): Window Director loses windows on a cancelled Re-roll/Rewind
`_drop_from(folder, target)` (`window_director.py:558`) deletes the target window and every later one **before** rendering. If the render is interrupted (Cancel, out of memory, a crash), `run.json` still says `pending = target`. The next Approve or Re-roll then fails in `load_upto` with *"window N is missing … Rewind to window N"*. Cancelling a re-roll destroys the window you were trying to improve. Cancelling a rewind drops the later windows and breaks the take.
- **Fix:** render first (`render()` already swaps the target's file in atomically with `os.replace`). Only then call `_drop_from(folder, target + 1)` and write the metadata.
- **Checked:** Traced. `meta` is only written after `render()` returns (`:561-562`).

### B4 (Medium): Clear latents is one click and too broad
There is no confirmation. `_CHAIN_SLOT_FILE` matches any `*_00001.safetensors`, `*_00001_.safetensors` or `*_clip001.safetensors` in the folder, so other prefixes saved in the same folder are deleted too.
- **Fix:** add a `confirm()` that shows the count. Send the Save node's filename prefix from the JS and delete only that prefix. Optionally move files to a `.trash/` subfolder instead of deleting them.
- **Checked:** Traced.

### B5 (Medium): Shot Counter's default mode does nothing
The default `shot_counter` is "increment after accept", which only worked with the Prophecy Sampler (now in a separate experimental repo). In this pack it behaves like "fixed". The default `latent_prefix` is still `h3_prophecy_test/clip`.
- **Fix:** make "follow motion context" the default (every bundled chain workflow uses it) and use `h3_context/clip` (Save Latent's default) as the prefix. Keep the old option so saved workflows still load, relabelled "(needs Geiru Prophecy)". Remove the Prophecy-only JS (`counterFor`, `stopChains`).
- **Checked:** Traced (`web/clown_shot_counter.js:123-129` only handles increment/decrement).

### B6 (Medium): Geiru Context defaults are the reverse of the recommended setup
The node's defaults are `drop_last 0 / drop_first 17`. The README recommends `drop_last 17`, and its "Joining" section assumes it (new frames 0-21 are copies). All 12 bundled workflows use `39 / 17 / 0`.
- **Fix:** swap the defaults. Saved workflows keep their values, because `widgets_values` are stored by position.
- **Checked:** Traced (workflow values pulled from all `example_workflows/**.json`).

### B7 (Medium): Context Trim repeats frames on chains longer than `last_shot`
`last_shot` defaults to 10, and `shot >= last_shot` counts as "last". Clip 10 and **every clip after it** keep their 17-frame tail, so each of those joins repeats 17 frames and their sound. Chain with `segments = 0` runs until Stop, so the last shot usually isn't known in advance.
- **Fix:** `last_shot = 0` means "not known: always cut the tail". Add `tail_images` / `tail_audio` outputs (the cut frames) so the final clip's ending can be added once the chain stops (see F5). Warn when `shot > last_shot`.
- **Checked:** Traced.

### B8 (Low): Shot Counter's folder check can be escaped
`_saved_shot` / `_auto_mode_only` use `abspath` plus `startswith(out_dir)` with no separator, so `../output_secret/x/clip` passes. It can be reached through `GET /clown/saved_shot` and reveals the highest clip number in sibling folders.
- **Fix:** use Load Latent's `_under_root` (realpath plus a separator check) in every place (see R4).
- **Checked:** Reproduced. `_saved_shot('../output_secret/x/clip')` returned `7`, and `_under_root` rejects the same path.

### B9 (Low): Window Director reset has no same-origin check
`POST /geiru_window_director/reset` calls `rmtree`. ComfyUI's middleware only blocks cross-origin requests when `Host` is a loopback address, so a ComfyUI on a LAN address relies on this route alone.
- **Fix:** wrap it in the (fixed, B1) same-origin decorator used by Chain.
- **Checked:** Traced.

### B10 (Low): A mutable default argument is written to
Both keystone attention `wrapper`s are declared with `transformer_options={}` and write `transformer_options[KEY] = state`. If one is ever called without the argument, state leaks between calls through the shared default.
- **Fix:** default to `None` and create the dict inside the function.
- **Checked:** Traced.

### B11 (Low): Crash protection can resume a run it shouldn't
`_run_id` includes the seed, prompts, shapes, sigmas, windows and some settings. It does **not** include the input latent or noise mask (for example a different held clip from Geiru Context), `detail_latent`, or the keystone attention settings. Change any of these after a crash and the next Run silently resumes the old windows. If `crash_protection` is then switched off, the stale file is never removed.
- **Fix:** add a cheap strided fingerprint (like `_cond_sig`) of `latent_image`, `denoise_mask` and `detail_latent`, plus `ka_settings`, to the run id. Delete a stale progress file when protection is off.
- **Checked:** Traced.

### B12 (Low): Completion listeners aren't tied to their own prompt
`execution_success / error / interrupted` are handled for any prompt. If another tab or a queued workflow finishes first, Chain advances and Director frees its buttons early.
- **Fix:** record the prompt id for the run each node queued (the first `execution_start` after queueing, or the queue response where the frontend exposes it) and ignore events for other prompts. Confirm the frontend API on the target ComfyUI_frontend version (1.60.x on master) first.
- **Checked:** Traced.

### B13 (Trivial): Misleading console messages
- Context/Anchoring print "doesn't start on a block boundary" when the overlap was only shortened to fit a short clip.
- Context Noise prints "nothing held (first shot?)" when the actual cause is a noise mask of the wrong shape, which hides a wiring problem.
- **Fix:** give each case its own message.

---

## 2. Performance

H3 video latents have 24 channels, /16 spatial and /4 temporal compression, and are float32 inside the sampler (`latent_formats.py:623-626`, `samplers.py:1255-1256`). A 2-minute 720p render is about 850 latents, or **~290 MB per full-length copy**.

### P1 (High impact on long Hybrid Windows runs): crash protection rewrites everything after every window
`checkpoint()` saves the full-length `st` and `pins` after **each** window: ~0.6 GB written per window, ~9 GB per 16-window 2-minute run, growing with length.
- **Fix:** write per-window deltas (only the latents that window made, like Window Director's window files) plus a small manifest. On resume, replay the deltas. That is about 37 MB per window (~16x less disk traffic) for the same result. Old single-file progress is simply treated as a different run.
- **Measure:** bytes written per run and the time spent in `checkpoint()`, before and after.

### P2 (Medium): Window Director's disk reads grow quadratically
Each press calls `load_upto(t)`, which re-reads windows 1…t-1 from disk. Each file holds three copies (`st`, `pins`, `preview`) and, with `keep_late_steps`, every late step (only Blend all uses those). At 720p with 16 windows that is about 6.6 GB read over a take.
- **Fix (a):** store late steps in `window_NNN_late.pt`, loaded only by Blend all. Keep reading `late` from old files.
- **Fix (b):** don't store `preview` when `torch.equal(preview, pins)` and read it back as `pins`. This holds for a window's new latents in the usual paths (`finished_handoff` on: both are `fin`; off: both are `x0`). Old files still load.
- **Fix (c), optional:** keep the current take's window tensors in RAM between presses, keyed by file mtime, so each file is read once (about 0.6 GB per take).
- **Measure:** time from button press to the first sampler step, at 8 and 16 windows.

### P3 (Low/Medium): Keystone re-loads the whole source clip every shot
With `latent_folder` set, `_load_source` loads the full clip (video and audio) for every shot, to slice out latent 0 and the capstone.
- **Fix:** cache those two slices keyed by `(path, mtime)`. Re-rolling the source clip changes the mtime and refreshes the cache.

### P4 (Low): Restore wrappers stack up
Context Noise, Keystone and Late Lock each **append** another `OUTER_SAMPLE` wrapper under the same key (`patcher_extension.add_wrapper_with_key` appends: `patcher_extension.py:68-73`). The output is then cloned, unpacked and packed 2-3 times.
- **Fix:** call `remove_wrappers_with_key(OUTER_SAMPLE, "clown_keystone_restore")` (`model_patcher.py:1374`) and add one wrapper with the merged originals.

### P5 (Low): Load Latent double-allocates
`data.pop("video").contiguous().clone()` copies tensors that `safetensors.load_file` has just allocated. Drop the `.clone()`.
- **Not done (1.2.0):** wrong premise. safetensors 0.8's `load_file` maps the file, so its tensors are the file's memory and the clone is the only real copy. It lets a re-roll replace the clip file (Windows can't replace a mapped file) and keeps a later write to the file from changing a loaded latent. A test now fails if the clone is dropped.

### P6 (Low): One GPU sync per latent when finding held frames
`[t for t in range(T) if float(vm[:, :, t:t+1].max()) < 0.5]` performs one GPU-to-CPU sync per latent. Replace it with a single `vm.amax(dim=(0, 1, 3, 4)) < 0.5`.

### P7 (Investigate before changing): full-length allocations in cropped window passes
- Every model call in a cropped window pass widens the window into a zero-filled full-length latent (`clown_hybrid_windows.py:243-252`).
- For SDE/ancestral samplers, full-length noise is drawn every step to stay bit-exact (`:642-648`).

Both cost a few hundred MB of GPU memory traffic per call on long videos. The model call probably dominates, so **measure first**. If it matters, slice the conds and payload per window instead of widening.
- **Measured (1.2.0), left as is.** On an RTX 5060 Ti (16 GB), the same code at 2-minute 720p (850 latents, a 295 MB full-length latent, a 37-latent window) takes 2.3 ms to widen and 0.1 ms to cut back per model call. The full-length noise takes 0.8 ms per step. The widen needs 0.6 GB of extra GPU memory for a moment. In a real render at 512x288 (87 latents) the widen and cut back took 0.8 ms on average (2.2 ms at most) of a 2.9 s cropped call, and the model call grows much faster with resolution than the widen does. Slicing conds per window would save milliseconds, so it isn't worth the risk.

---

## 3. Robustness and code health

- **R1: two copies of the balanced-attention engine.** `keystone_attention.py` and `hybrid_keystone_attention.py` share about 600 lines. Each has its own `_WORKS` fallback table, so a fix in one is easily missed in the other. Merge them into one `geiru_balanced_attention.py` exposing `add_keystone_attention(m, balance, blocks, anchors_fn, whole, head_chunks, key, who)`. The Keystone Attention node then passes an `anchors_fn` built from the latent's keystone slots.
  - **Done (1.2.1)** as planned. The key parameter is `patch_key` (the wrapper already uses a local `key`).
- **R2: a hand-copied H3 attention forward.** Both copies re-implement H3's `Attention.forward` (qkv split, fused RMSNorm+RoPE via `comfy.quant_ops.ck`, head layout). Upstream has already changed that forward: it now passes q/k/v as single-owner `AttentionTensorContainer`s so backends can free them early (`ldm/minimax/model.py:203-207`). Raw tensors still work today (`attention.py:244-248`), but the next upstream change could break this or crash mid-sampling.
  - **Fix:** where a block's attention goes through ComfyUI's attention (the stock forward, Kijai's low VRAM forward), install an `optimized_attention_override` that acts only when `transformer_options["block_index"]` (set at `model.py:659`) is a chosen block and the keystone state is on. Keep the forward patch only for forwards that bypass ComfyUI's attention (Kijai's Sage patch).
  - Add an import-time capability check that turns the node into a pass-through with a clear message instead of failing inside the sampler.
  - **Done (1.2.1).** Two changes to this plan, and how the fallback works:
    - The override is set per call, by a thin forward on each chosen block that runs H3's own forward with the override added to that call's `transformer_options`. A model-wide override keyed on `block_index` would have to sit under or over Model Sparse Attention's, which it re-installs every step, and under any override another node set.
    - Kijai's low VRAM forward keeps the copy, like his Sage patch. Its calling convention (a one-item list, its own head chunks) can't be checked from this repo, and changing it wasn't needed for R2.
    - If H3's attention call doesn't reach the override (another node replaced H3's attention), the call is redone with the copy and a warning is logged once. The capability check runs when the node patches the model: it probes the override with a tiny call and checks the parts the copy uses. A block where neither fits is left without the balance; if none fits, the node passes through with a message.
- **R3: Context and Anchoring share ~80% of their `_anchor` body** (`nodes.py:312-404` and `466-560`). Factor out one `_hold(latent, src, window, side)` helper.
  - **Done (1.2.1):** `_hold(who, latent, source, window, ..., at_end)`. Checked against the old code over 48,004 setting combinations: the same latents, masks and console lines.
- **R4: four separate "stay inside the output folder" checks** (`nodes.py:611-634` ×2, `clown_chain.py:27-34`, `geiru_latent_io.py:50-59`). Keep the correct one (`_under_root`) and use it everywhere.
  - **Done (1.2.1).** The Shot Counter already used `_under_root` (B9, 1.1.25); Clown Chain's two checks now do too.
- **R5: Hybrid Windows relies on private context-window internals:** `_build_window_state`, `_apply_freenoise`, `_get_latent_shapes`, the `evaluate_context_windows` signature, `_denoise_mask_values` and `_window_payload`. All are present on master as of 2026-12-02. Guard them with a CI compatibility job (Phase 0).
- **R6: dead or stale code.**
  - Empty section banners: `nodes.py:226-229, 563-576`.
  - Unused JS from Prophecy: `counterFor`, `stopChains`.
  - The `_frames_before` alias and the unused `F_all` argument of `_drop_fl`.
  - `CATEGORY = "Clown Context Suite"` in `clown_chain.py` (overridden in `__init__.py`).
  - The 🎈 icon means "Geiru Context setting" on Context but "fixed for the whole take" on Hybrid Windows and Director. Pick one meaning.
  - **Done (1.2.1).** 🎈 keeps "same for the whole take" (the README documents it); Context's frame labels use 🎪. `counterFor` and `stopChains` had already gone with B5. Chain sets its own category and menu name.
- **R7: logging is mixed** (62 `print` calls, 47 `logging` calls). Move to `logging` with one `[Geiru …]` prefix format so users can filter it.
  - **Done (1.2.1):** 60 `print` calls moved (42 INFO, 18 WARNING). A test fails on a log line without the prefix, and on a `print` left in the pack.
- **R8: no tests and no CI** apart from the registry publish.

## 4. Packaging and repo

- **K1:** `media/geiru_hybrid_windows_2min_16win.mp4` (23 MB) and its `.jpg` aren't referenced anywhere (the README uses a GitHub-hosted video link), yet they ship in every install. Remove them from HEAD, or exclude them from the registry package.
- **K2:** `pyproject.toml` needs `requires-python`, `[tool.comfy] Icon`, and `includes`/excludes for the registry zip. The README should state the minimum ComfyUI version (one with H3 context windows, PR #17425).
- **K3:** this repo is a fork of `roycho87/geiru_context_suite`. `publish_action.yml` only runs for `roycho87`, so the fork can never publish by accident, which is correct. Decide whether this work goes upstream as PRs, which affects version bumps.
- **K4:** add `.venv/`, `*.tmp`, `.pytest_cache/` and `.ruff_cache/` to `.gitignore`.

---

## 5. New features (ranked by value for effort)

| ID | Feature | Why | Size |
|---|---|---|---|
| F1 | **Window Director: Branch take.** Copy the current run to a new `run_name` (a button and a route). | The only way to try an alternative from window N today is Rewind, which drops every later window. | S |
| F2 | **Window Director: re-roll history.** Keep the last N versions of each window (`window_007.v2.pt` …), preview them on hover, and Restore one. | A re-roll currently overwrites a good window for good. | M |
| F3 | **Window Director: "Blend when done"** option for Direct. | A fully unattended take. | S |
| F4 | **Window Director: take manager.** List runs with size on disk and last change, and delete old takes. | Window files are 50-100+ MB each, more with `keep_late_steps`. | S-M |
| F5 | **Context Trim for chains of unknown length:** `last_shot = 0` and `tail_images`/`tail_audio` outputs (with B7). | Clean joins without knowing the chain length in advance. | S |
| F6 | **Hybrid Windows progress:** per-window time and an ETA in the console, plus the current window and step on the Director strip. | 1-2 minute renders take hours. | S |
| F7 | **Setting checks when queued:** warn on a clip length that isn't a multiple of 3 (README: held audio drifts otherwise), Context and Trim overlap/drop that don't match, and Hybrid lengths that aren't 17n+5. | These mistakes are only visible after the render. | S |
| F8 | **Geiru Join Clips:** one node that walks a chain folder, trims each clip with the Context Trim math, and appends straight to a video file (decoding latents clip by clip, or joining saved videos). | Replaces the 303-node `sane_clown_combiner` workflow without holding every frame in RAM. | L |

---

## 6. Phased plan

Each phase ends with a version bump and README/CHANGELOG notes. Each item is its own commit, so it can be reviewed or reverted on its own.

### Phase 0: Safety net (do first)
1. Add `tests/` with pytest and CPU PyTorch. Use thin stubs for `comfy.*` in the pure-logic tests, and a pinned ComfyUI checkout for integration tests.
2. Unit tests:
   - frame/latent math: `_frames_of`, `_latents_in`, `_aligned_overlap`, `_drop_fl`.
   - Context/Anchoring on synthetic 24-channel AV latents: held latents, masks, audio windows, feather.
   - Keystone slots and back latent, and Late Lock's mask function.
   - Context Noise ramp, `_fade_weight` and `_noise_ramp`.
   - Trim video and audio lengths.
   - Save/Load round trip and path guards.
   - `parse_blocks`/`_ranges`.
   - CSRF guard cases (B1 regression).
3. **Balanced-attention math test:** compare `finish()`'s output on tiny q/k/v against a brute-force softmax with the keystone weights scaled, for both "context slice" and "whole pie". Run it on CPU using the fallback path or an explicit `logsumexp`.
4. Add `.github/workflows/ci.yml`:
   - `ruff` (pyflakes rules to start).
   - `pytest`.
   - a compatibility job that imports the pack in ComfyUI (pinned commit and master) and checks the private APIs listed in R5.
5. Add `tools/compare_latents.py`: load two Geiru Save Latent files and report whether they are equal and their max absolute difference. Use it for GPU A/B checks of every change in Phases 2-3 that should leave output unchanged.

### Phase 1: Bug fixes → 1.1.25
Order: **B3, B1, B2, B4**, then B7, B5, B6, B8, B9, B10, B11, B12, B13.
- **Check:** unit tests for B1, B6, B7, B8 and B11; a manual UI pass for B2, B3, B4 and B12 (cancel mid-re-roll, reject a prompt, proxy over HTTPS).
- **Status:** done in 1.1.25 (see `CHANGELOG.md`), with K1. Unit tests cover every fix; JS tests (`tests/js`) cover the Chain and Window Director buttons against a fake frontend. A UI pass in the real ComfyUI_frontend 1.60.3 (ComfyUI on the CPU, headless Chromium) covered B1 and B9 over HTTP, B2 (a fully rejected prompt), B4 (confirm, No, Yes) and a 2-clip chain with real prompt ids. B3 (needs a model to render) and a live B12 (needs a long run) are covered by `run_directed` and JS tests only.
- **Found on the way, settled in 1.2.0:** Geiru Anchoring's defaults (`tail_frames` 39, `drop_last` 17 / `drop_first` 0) differed from its README advice (`tail_frames` 56, `drop_first` 17). The four bundled Anchoring workflows all use 39 and pair Context and Anchoring as mirror images (Context 39/17/0 with Anchoring 39/0/17, or the old Context 39/0/17 with Anchoring 39/17/0). The defaults are now 39 / `drop_last` 0 / `drop_first` 17, the mirror of the B6 Context default; the README's 56 would show 17 frames twice at each join with Context Trim's 39/17. (Correction to B6: two of those workflows use Context 39/0/17, not 39/17/0.)

### Phase 2: Performance → 1.2.0
Order: P1, P2 (a, b, then c), P3, P4, P5, P6, then measure P7.
- **Check:** before/after numbers (bytes written, time per press), plus `compare_latents.py` showing identical output on a GPU (seeded runs of the bundled Hybrid and Director workflows).
- **Status:** done in 1.2.0 (see `CHANGELOG.md`): P1, P2 (a, b, c), P3, P4 and P6. P5 was dropped (its premise was wrong) and P7 was measured and left as is (both noted above). Fake-sampler benchmarks at 2-minute 720p:
  - P1: crash protection over 16 windows wrote 9.41 GB in 9.1 s; it now writes 0.60 GB in 0.4 s.
  - P2: a 16-window take with `keep_late_steps` read 13.35 GB back over its presses; it now reads nothing. After a restart, Rewind to window 16 reads 0.54 GB instead of 1.63 GB.

  GPU A/B on an RTX 5060 Ti (16 GB) with the H3 Ref2VA int8 model, 512x288, 8 steps, er_sde, without the bundled workflows' LoRAs, comparing 1.1.25 with 1.2.0:
  - The 1.1.25 render was first repeated in a second ComfyUI process and came out bit-identical, so any difference would point at the change.
  - All 20 latents were bit-identical: Hybrid Windows (3 windows, keystone swap, back capstone), a run killed (SIGKILL) after window 1 and picked up after a restart, 14 Window Director presses (including Blend all from a later step, Replace and a Rewind with a new seed), and a 3-shot Context / Context Noise / Keystone / Late Lock / Keystone Attention chain.
  - The Director take's window files shrank from 29.7 MB to 10.0 MB, with late steps in their own 14.8 MB of files.

### Phase 3: Refactors that keep the output identical → 1.2.x
Order: R1, then R2 as a separate step, then R3, R4, R6, R7.
- **Check:** identical output on a GPU for Keystone Attention with each route (Sage, PyTorch flash/efficient, "own", MAINodes Streamed Blocks, Model Sparse Attention), and for Hybrid Windows with `keystone_attention` on.
- **Status:** done in 1.2.1 (see `CHANGELOG.md`): R1, R2, R3, R4, R6 and R7. R5 and R8 were done in Phase 0.

  GPU A/B on the same RTX 5060 Ti and settings as Phase 2, comparing 1.2.0 with 1.2.1. All 14 latents were bit-identical. By route:

  | Route | How it was run | Latents |
  |---|---|---|
  | PyTorch flash, one pass | `--use-pytorch-cross-attention`: 3-shot chain | 3 |
  | Bias on the keystone (whole pie) | PyTorch, split and Sage attention | 3 |
  | The copy, flash | A stand-in patch on every block's attention, marked as going through ComfyUI's attention (like Kijai's low VRAM) | 1 |
  | The copy, PyTorch memory-efficient | A stand-in patch that doesn't go through ComfyUI's attention | 1 |
  | "own" | `--use-split-cross-attention`: 2-shot chain | 2 |
  | Sage, falling back to "own" | `--use-sage-attention` with SageAttention 1.0.6: 2-shot chain | 2 |
  | Model Sparse Attention | Sparse only on Keystone Attention's blocks (all others in `dense_blocks`): the keep-dense path, with the sparse override on the hook | 1 |
  | Hybrid Windows, `keystone_attention` on | PyTorch, 3 windows | 1 |

  - **Model Sparse Attention on every block isn't deterministic.** Two renders of 1.2.0 with the same seed differed (max abs diff 1.1 to 2.4, as much as 1.2.0 vs 1.2.1), so that setup was checked with sparse attention only where Keystone Attention keeps it dense.
  - **Not covered on a GPU:**
    - Sage with the log-sum-exp. SageAttention 2 isn't on PyPI, and building it needs a CUDA toolkit the test machine didn't have. The unit tests cover this route with a stand-in `sageattn`.
    - MAINodes' H3 Streamed Blocks and Kijai's patches. Third-party packs weren't installed on the rented machine.
    - R2 changed one Streamed Blocks path: in its approximate modes, a balanced block now runs H3's own attention forward (as on stock blocks, checked above) instead of the copy. The streamed-chunk override path is unchanged.

### Phase 4: Features → 1.3.0
Small ones first (F1, F3, F5, F6, F7), then F2 and F4, then F8 if wanted.
- **Status:** F1, F2, F3, F4, F6 and F7 done in 1.3.0 (see `CHANGELOG.md`). F5 was done in 1.1.25, with B7. F8 (Geiru Join Clips) done in 1.4.0.
  - F2 keeps versions in `versions/window_NNN/vK/` (the window's files under their own names, plus `info.json`), not as `window_007.v2.pt` next to the window, so a version's later steps and previews stay together and Branch, Rewind and Reset handle them with the window. Versions are hard links, so keeping one costs nothing until the window is made again.
  - F2 keeps the windows after a restored window only when both versions hand them the same frames. Each save gets a random `handoff` id that Replace carries over (it keeps the frames handed on) and every other press renews.
  - F4 counts a file shared by several takes (Branch's hard links) once, and says what deleting a take frees.
  - Checked by unit tests (stub and real ComfyUI), JS tests against a fake frontend, and a pass in the real ComfyUI frontend 1.60.3 over takes made on disk. Not checked on a GPU.
  - F8 decodes with ComfyUI's own VAE Decode and VAE Decode Audio, one clip at a time, and writes H.264 + AAC with PyAV (a ComfyUI requirement) straight to the file. The sound of each clip is cut by the whole video's timeline (`round(frame × sample rate / fps)`), so rounding never adds up along a chain. Its cross-fade uses the sound the cut removes, so the length stays exact. Chains with Geiru Anchoring or odd/even shots are left to `sane_clown_combiner`, since they're cut differently.
  - F8 was checked by unit tests (fake VAEs, real H.264 files read back), and on the CPU with the real H3 VAEs. A 90-frame marked video with a sound sweep was cut into three clips (overlap 39), each encoded and saved as a chain, then joined. The result was every source frame, in order, with 120000 samples of sound. Every clip's sound sat at the same 4 ms the audio VAE alone gives (the join adds no offset), with no step at the joins, and memory was flat from clip to clip. It also ran from ComfyUI's Run in the real frontend, with the video preview on the node. Not checked on a GPU.

---

## 7. Decisions needed from you

1. **Upstream or fork?** Should these changes go to `roycho87/geiru_context_suite` as PRs, or stay in this fork? This decides who bumps versions and publishes.
2. **Default changes (B5, B6, B7):** these only affect newly placed nodes. Saved workflows keep their values. OK to change?
3. **Media:** OK to remove the unused 23 MB `media/*.mp4` and `.jpg` from the tree?
4. **GPU runs:** Phases 2-3 need seeded A/B renders on a GPU, which this cloud container doesn't have. They can run on your machine, or on a GPU runner if you have one.

---

## Appendix: upstream references (ComfyUI `82994d9`, 2026-12-02)
- `comfy/patcher_extension.py:68-73`: `add_wrapper_with_key` appends (P4).
- `comfy/model_patcher.py:1374`: `remove_wrappers_with_key` (P4 fix).
- `server.py:204-242`: the origin middleware tolerates a missing port and only checks loopback hosts (B1, B9).
- `comfy/ldm/minimax/model.py:181-208`: H3 `Attention.forward` now uses `AttentionTensorContainer`. `:659` sets `transformer_options["block_index"]` (R2).
- `comfy/ldm/modules/attention.py:196-253`: `wrap_attn` still accepts raw tensors (R2).
- `comfy/model_base.py:2391-2400`: `_denoise_mask_values` gives the video-only mask that the tack-on wrappers extend.
- `comfy/samplers.py:1221, 1229`: `latent_shapes` and `sample_sigmas` are set per run, which Director's preview trimming and the capstone step logic rely on.
- `comfy/context_windows.py`: every hook Hybrid Windows uses is still present (`WindowingState`, `create_windows_static_standard`, `_build_window_state`, `_apply_freenoise`, `evaluate_context_windows`, `get_context_windows`, `set_step`, `_get_latent_shapes`).

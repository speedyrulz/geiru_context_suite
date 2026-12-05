# Geiru Context Suite

ComfyUI nodes for long MiniMax H3 videos without the quality slowly falling apart: chains of clips, or one long render in overlapping windows.

> Formerly the **Clown Context Suite** (renamed to avoid mix-ups with ClownsharkBatwing's [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) nodes). Old workflows still load.

What changed in each version: [CHANGELOG.md](CHANGELOG.md).

## Credits

This suite builds on other people's work. All credit to them:

- **seitanism**: [ComfyUI-H3-Motion-Context-MultiRef](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef). Holding the previous shot's real latents, masked, at the start of the next one is his method; Geiru Context is built on it.
- **NikoDemon80**: [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context), the Chain node (copied in as [Geiru Chain](#geiru-chain)), the Save Latent and Load Latent nodes (copied in as [Geiru Save Latent and Geiru Load Latent](#geiru-save-latent-and-geiru-load-latent)), the sound trimming in [Geiru Context Trim](#geiru-context-trim) (all GPL-3.0), months of drift measurements, and the idea behind Window Director.
- **ethanfel (Lumifel)**: the context noise idea behind Geiru Context Noise ([ComfyUI-MiniMaxH3-Context-Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop)), and [ComfyUI-H3-Prompt-IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE).
- **drozbay**: native H3 latent-mask support and the masked-extension method everything here relies on ([MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments)).
- **kijai**: ComfyUI's MiniMax H3 support and the H3 context windows ([PR #17425](https://github.com/Comfy-Org/ComfyUI/pull/17425)) that Hybrid Windows is built on, and the memory fix idea from [PR #17993](https://github.com/Comfy-Org/ComfyUI/pull/17993).
- **JalenBrunson**: [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows), which Geiru Hybrid Windows works like.
- **ckinpdx**: Carry Attention in [ComfyUI-MMH3Tools](https://github.com/ckinpdx/ComfyUI-MMH3Tools), which led to Geiru Keystone Attention.
- **TrentHunter82**: [TrentNodes](https://github.com/TrentHunter82/TrentNodes). Its degrade node showed how much a clean frame 0 matters (the idea behind Keystone).
- **justinthevoid**: Window Director's **Replace selected** ([PR #6](https://github.com/roycho87/geiru_context_suite/pull/6)).
- Everyone on the Banodoco Discord and r/StableDiffusion who tested, argued and shared results.

## The problem, and the fix

Each chained H3 clip starts from the tail of the last one, so a little detail and colour is lost every clip and the loss stacks up.

Clip 1's first frame is the only frame from before any drift. **Geiru Keystone** pulls every shot back toward it, so the loss can't stack up. Start with the [Geiru Toneido Default](#example-workflows) workflow.

## Nodes

Most important first. Everything is under the **Geiru Context Suite** category.

| Node | What it does |
|---|---|
| **Geiru Context** | Holds the previous shot's last frames (and audio) at the start of this shot. Has the `degradation_protection` switch. |
| **Geiru Keystone** | Puts clip 1's first frame (the keystone) into every shot. |
| **Geiru Keystone Attention** | Makes the keystone pull harder than the carried frames on the lighting blocks, holding clip 1's brightness. |
| **Geiru Context Noise** | ethanfel's context noise on the held frames, so H3 doesn't copy them too exactly. |
| **Geiru Hybrid Windows** | One long render (a minute or more) in overlapping windows, with the keystone in every window. |
| **Geiru Window Director** | Optional, after Hybrid Windows: build the render one window at a time. |
| **Geiru Late Lock** | Picks the step Keystone's latents come in, so the shot picks its own pose first. |
| **Geiru Anchoring** | Holds a source's frames (and audio) at the end of this shot. |
| **Geiru Shot Counter** | The shot number. Can follow the Motion Context Chain node's count. |
| **Geiru Chain** | nikodemon's Motion Context Chain node, renamed. |
| **Geiru Save Latent** | Saves a clip's latent (video + audio) so the next clip can continue from it. A copy of nikodemon's Motion Context Save Latent. |
| **Geiru Load Latent** | Loads the previous clip's latent. A copy of nikodemon's Motion Context Load Latent. |
| **Geiru Context Trim** | Cuts the overlap off each decoded clip (picture and sound) so the clips join back to back. |
| **Geiru Join Clips** | Joins a whole chain into one video file, cut like Context Trim, one clip at a time. |

## Degradation protection (one switch)

Keystone, Late Lock, Keystone Attention and Context Noise keep their own settings. **Geiru Context**'s `degradation_protection` switch turns them all on (default) or off together. Use it on for long stretches of one scene, off around cuts. When the scene changes, point Keystone's `source_clip` at the first clip that fully shows the new scene.

**Wiring:** Geiru Context → Geiru Context Noise → (Geiru Anchoring) → Geiru Keystone → (Geiru Late Lock) → sampler, with the model through each of them, then through Geiru Keystone Attention to the guider.

**Turbo LoRA:** all testing used `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_64_bf16`. Other turbos can handle the held frames differently; if you see degradation, try that one.

### Results

50-clip chain (about 5 min 20 s, four scenes, same seed): by clip 20 the plain chain had fallen apart; with protection it stayed clean.

![50-clip test, end of each section (protection on, top; plain chain, bottom)](https://raw.githubusercontent.com/roycho87/NerdNotes/main/20261101/media/beach_compare.png)

Brightness lost by clip 10 of a beach chain: 28% with no protection, 22% with keystone only, 8% with keystone + Keystone Attention. Over 30 clips it held about −9%, against −17% for keystone + capstone ([NerdNotes, tests 19 and 20](https://github.com/roycho87/NerdNotes)).

## Geiru Context

Copies the previous shot's real latents into the start of this shot and masks them so the sampler keeps them. Frame counts go 5, 22, 39, 56… (17n + 5); drop settings go in steps of 17.

- `head_frames`: the overlap with the previous shot.
- `drop_last`: frees the last held frames so the model remakes them.
- `hold_audio`: holds the previous shot's audio for the overlap. `audio_drop_last` trims it, `audio_feather_ticks` fades it at the join.
- `shot_number` (optional, from the Shot Counter): the first shot passes through.

**Recommended:** `head_frames` 39, `drop_last` 17.

**Clip length:** use multiples of 3: **141**, **192**, **243**, **294** or **345** frames. Other lengths put the held audio off H3's audio grid and the sound builds up down the chain.

**Checked before the render:** Context and Anchoring warn (in the console and as a pop-up) when the held audio would start off the grid, and when a Geiru Context Trim in the same workflow has an `overlap_frames` or `drop_last` that won't join the clips cleanly.

**Joining:** with 39 / `drop_last` 17, the new shot's frames 0-21 are exact copies of the previous shot's 153-174. Either cut the last 39 frames off every clip except the last, or cut the last 17 off each clip and the first 22 off the next. [Geiru Join Clips](#geiru-join-clips) does it for you once the chain is done, sound included, and so does [Seamless Video Combiner](https://github.com/roycho87/workflows/blob/main/workflows/seamless_video_combiner/clussy_origin_story.json).

## Geiru Keystone

- **keystone** = clip 1's first frame, locked into each shot's latent 0. With Geiru Context in front, the real frame is put back after sampling.
- **capstone** = a frame from the end of clip 1, tacked onto the back of the shot for each model call and cut off again.

| Setting | Meaning |
|---|---|
| `placement` | `keystone front` (default, recommended), `keystone front + back`, `capstone front + back`, `keystone front + capstone back`. |
| `source_clip` | The clip they come from (1 by default). Change it when the scene changes. |
| `latent_folder` | Your chain's Save Latent folder (e.g. `h3_ref2va`). Empty = use the source clip input. |

## Geiru Keystone Attention

Every frame's attention is shared between the prompt, references, sound, new frames, carried frames and keystone. Keystone Attention only re-splits the share between the **keystone** and the **carried frames**, on the 13 lighting blocks (31-33, 36-44, 47) that carry brightness. Works with any attention (Sage, PyTorch, Comfy Kitchen, ...).

Put it on the model line right before the guider and plug Keystone's `av_latent` into `latent`. It follows `degradation_protection`.

| Setting | Meaning |
|---|---|
| `balance` | How much harder the keystone pulls. 20 (default); 1 = off. |
| `take_from` | **context slice** (default, recommended): only the carried frames give up attention, about 5-10% slower. **whole pie**: everything gives up a little, near-free, holds less well. |
| `block_mode` / `blocks` | `lighting blocks`, or `custom blocks` with your own list. |

**With H3 Streamed Blocks (MAINodes):** set `kv_store` to **bf16 (exact)** and `kv_block` to **0** (the defaults). Same for Hybrid Windows' keystone attention.

## Geiru Context Noise

ethanfel's context noise on Geiru Context's held frames: most noise at the start of the held context, none at the join, so H3 reads the context instead of copying it. Strength 1, fade linear.

## Geiru Hybrid Windows

Built on **kijai**'s H3 context windows and works like **JalenBrunson**'s [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows) (after the [Rolling Diffusion](https://arxiv.org/abs/2402.09470) paper). I added the keystone, capstone and keystone attention.

1. Window 1 renders the first `switch_step` steps, then carries on to the end once to get its finished first frame (keystone) and last latent (capstone), and goes back.
2. Each later window renders its first `switch_step` steps in order, locked to the window before at the overlap, with the keystone.
3. The last steps run blended over the whole video, smoothing the joins.

GPU memory stays about the size of one window however long the video is: the full-length copies wait in system RAM, each window's own steps run on just that window, and they're freed before the blended steps.

The console says how long each window took and about how long the rest will take, the blend included.

Meant for fast-motion scenes that need to be seamless. Use at least two blend steps with `finished_handoff` on (e.g. `switch_step` 6 of 8). For one prompt per window, join one prompt node per window with **Conditioning Combine** into the guider and turn on `split_conds_to_windows`.

| Setting | Meaning |
|---|---|
| `context_length` / `context_overlap` | Window size and overlap in frames (17n + 5). Other values are rounded down, with a warning before the render. |
| `switch_step` | Steps each window renders on its own before the blended finish. |
| `fuse_method` | How the blended steps average the windows (pyramid). |
| `freenoise` | Reuses window 1's noise for every window: more consistent, motion can repeat. |
| `split_conds_to_windows` | One prompt per window. |
| `crash_protection` | Saves after every window; press Run again after a crash to pick up there. |
| `detail_latent` | Optional input: use this latent's first frame as the keystone. |
| **Advanced** | |
| `keystone_swap` / `keystone_step` | The keystone locked into every later window, from `keystone_step`. |
| `keystone_attention` | Keystone Attention during each window's own steps, with the node's settings. |
| `back_capstone` / `capstone_step` | The capstone on the back of every later window, from `capstone_step`. |
| `context_noise` / `_strength` / `_fade` | Context noise on each window's locked overlap. |
| `sound_first` | Renders the sound first, then locks it in and renders the picture. |
| `finished_handoff` | Each window renders to the last step, and the next window locks to those finished frames. |

🎈 marks settings that must stay the same for a whole Window Director take.

**Top:** normal hybrid windows. **Bottom:** Geiru Hybrid Windows. Same seed and prompts.

https://github.com/user-attachments/assets/840d5913-4df5-488a-ae09-3f3056f7e9b7

## Geiru Window Director

Optional, after Hybrid Windows: build the render one window at a time instead of redoing the whole video when one window comes out wrong.

```
model → Geiru Hybrid Windows → Geiru Window Director → guider / sampler → VAE decode → video
```

| Button | What it does |
|---|---|
| **Approve** | Keeps this window and makes the next one. |
| **Run/Re-roll** | Makes the current window again. |
| **Rewind to selected** | Goes back to the window you clicked and makes it again. Later windows are dropped. |
| **Replace selected** | Once every window is made: makes only the window you clicked again, between its neighbours. Its start and the frames it hands to the next window are kept, so write the new middle to arrive there. Not window 1. |
| **Direct** | Approves on a loop until every window is made, then presses Blend all if `blend_when_done` is on. |
| **Blend all** | Runs the blended last steps over the whole video (**Join all** with `bypass_blend` on). |
| **Branch** | Copies this take to a new run name and carries on in the copy. Rewind or Replace there to try another way; the original take stays as it is. The copy shares the window files on disk until a window is made again. |
| **Takes** | Lists every saved take with how far it got, its size on disk and its last change. Click one to switch this node to it; **Delete** removes an old one (it asks first, and says how much it frees: a branch shares files with the take it came from until a window is made again). |
| **Reset** | Clears this run's saved windows. |

The strip shows one square per window (green = approved, yellow = ready, blue = rendering). Hover over a square to play a rough preview of that window. The line above it shows the step being rendered and, once a window is made, about how long the others will take.

![Window Director's strip: window 2 playing on hover](media/window_director_previews.png)

**Earlier versions.** When a window is made again (Re-roll, Rewind, Replace), the one it replaces is kept as an earlier version, up to `versions_kept` of them per window. Click a window in the strip to see its earlier versions under the strip; hover over one to play it, click it to put it back. The window there now becomes an earlier version in turn, so this can be undone, and nothing is rendered. A version set aside by Replace hands the next window the same frames, so the windows after it are kept; any other was followed by windows made on something else, so they're dropped, as after a Rewind. Branch takes the earlier versions along.

| Setting | Meaning |
|---|---|
| `run_name` | Each name keeps its own windows in `output/geiru_window_director/<run_name>/`. |
| `new_seed_on_reroll` | Off: same noise, so a window only changes if its prompt or the seed changes. On: fresh noise. |
| 🎈 `keep_late_steps` | Saves each window's later steps, so you can raise `switch_step` and Blend all from there without remaking windows. |
| `bypass_blend` | Join the windows as approved, no blend. Use with `finished_handoff` on. |
| `preview` | **this window** or **all windows so far**, for the live preview. |
| `blend_when_done` | On: Direct also presses Blend all (or Join all) once every window is made, for a take that runs to the end on its own. |
| `versions_kept` | How many earlier versions of each window to keep (default 3, 0 = none). Each one is a window's worth of disk. |

You can change a window's prompt and the protection settings between windows. Changing a 🎈 setting stops the run: set it back or press Reset.

## Geiru Late Lock

Goes between Keystone and the sampler. For the first `swap_step` steps the slot is empty so the shot picks its own pose, then Keystone's latent comes in. `slots`: capstone (default), keystone, or both. Default `swap_step` 4.

## Geiru Anchoring

Like Geiru Context, but holds a source's frames at the end of the shot. **Recommended** (the defaults): `tail_frames` 39, `drop_first` 17, the mirror of Context's `drop_last` 17. The shot's last 22 frames hold the source's frames 17-38, and the 17 frames before them are made fresh to lead into them. Keep `tail_frames` the same as Context Trim's `overlap_frames`: with 56 against Trim's 39, the join shows 17 frames twice. Keystone and Late Lock skip the capstone when Anchoring is used.

## Geiru Shot Counter

| Setting | Meaning |
|---|---|
| `use_classic_counter` on | The `shot_number` box is the shot. `follow motion context` (the default) copies the Save Latent's `clip_index` each run, so it follows Geiru Chain. The others are `fixed`, `increment` and `decrement`. `increment after accept` only works with the separate Geiru Prophecy Sampler; without it, it's the same as `fixed`. |
| `use_classic_counter` off | The shot is the highest saved latent in `latent_prefix` + 1. |

## Geiru Chain

A renamed copy of nikodemon's Chain node. It steps Geiru Load Latent and Geiru Save Latent, and also works with the Load / Save Latent nodes from Motion Context or seitanism's MultiRef. Keep Load Latent, Save Latent and Geiru Chain in the same group.

| Button | What it does |
|---|---|
| **Approve** | Moves Load and Save up one and runs the next shot. |
| **Run/Re-roll** | Runs the current shot again. |
| **Chain** | Approve on a loop (`segments` 0 = until Stop). While a shot is running this button reads **Stop**, which always frees the buttons. |
| **Reset** | Sets Load 0 / Save 1. |
| **Clear latents** | Asks first, then deletes the Save node's numbered shots (`clip_00001.safetensors` and so on). Other prefixes in the same folder are left alone. |

## Geiru Save Latent and Geiru Load Latent

Copies of the Save Latent and Load Latent nodes from **NikoDemon80**'s [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (GPL-3.0), renamed, so the workflows here need no other chain pack. All credit to him. The file format is the same, so files saved by either pack load in the other.

| Node | Setting | Meaning |
|---|---|---|
| Save | `filename_prefix` | Folder and name under ComfyUI's output folder, e.g. `h3_ref2va/clip`. |
| Save | `clip_index` | Which clip this is. Clip 2 is saved as `clip_00002.safetensors`; a re-roll overwrites it. 0 saves a new file every run. |
| Load | `latent_path` | The chain folder (the same folder Save uses). |
| Load | `clip_index` | The clip to continue from. 0 on the first clip, which loads nothing. |
| Load | `stock_format` | On = a standard H3 latent that stock nodes accept. |

## Geiru Context Trim

Goes between the decode and the video save. With `overlap_frames` 39 and `drop_last` 17 (the same as Geiru Context), it cuts the held 22 frames off the front of every clip but the first, and 17 off the end of every clip but the last, so the saved clips join back to back. Sound is cut to match. Connect the Shot Counter's `shot_number` and set `first_shot` / `last_shot` so the first and last clips keep their ends. When the chain runs until Stop, leave `last_shot` at 0 (the default): every clip's end is cut, and `tail_images` / `tail_audio` hold the cut 17 frames. Save the latest one and add it after the final clip once the chain stops. The sound trimming follows the Trim node in nikodemon's Motion Context.

## Geiru Join Clips

Joins a finished chain into one video file. It reads the clips one at a time, cuts each like Context Trim (the first keeps its front, the last its end) and writes it straight into the file, so a long chain doesn't need the RAM for every frame. Replaces the `sane_clown_combiner` workflow.

```
VAE Loader (H3 video VAE) ─ vae ──────┐
VAE Loader (H3 audio VAE) ─ audio_vae ┴─ Geiru Join Clips → output/geiru_joined/joined_00001_.mp4
```

| Setting | Meaning |
|---|---|
| `clips` | The chain under ComfyUI's output folder: Geiru Save Latent's `filename_prefix` (e.g. `h3_ref2va/clip`), or the video save node's. Only the folder is enough when its clips all have one name. |
| `source` | **latents** (default, best): the Save Latent files, decoded here with the chain's VAEs. Every clip is whole, the final clip's end too, and the video is compressed only once. **videos**: saved clip videos not cut yet, cut here. **trimmed videos**: saved clip videos already cut by Context Trim, joined as they are. |
| `overlap_frames` / `drop_last` | The same as Geiru Context and Context Trim (39 / 17). |
| `fps` | The chain's frame rate (latents). Videos use their own. |
| `first_clip` / `last_clip` | Join only part of the chain: the numbers in the file names. 0 = from the first / to the last there. |
| `audio_blend_ms` | Cross-fades the sound over this long at each join so it doesn't click (default 40). The fade is made from the sound the cut takes away, so the length and sync don't change. |
| `filename_prefix`, `crf` | Where the video goes, and its H.264 quality (19; lower is better and bigger). |

The sound is cut on the whole video's timeline, so it stays in sync however long the chain. Every clip must be the same size. ComfyUI's Cancel stops the join and removes the unfinished file.

**Saved videos** are numbered by run, not by clip: a re-roll adds a file. Delete the re-rolls you didn't keep before joining, or join the latents, which are numbered by clip. A VHS folder has `clip_00001.mp4` and `clip_00001-audio.mp4` for each clip; the one with sound is used.

**Not covered:** chains with Geiru Anchoring, or odd/even shots, cut differently. Use the `sane_clown_combiner` workflow for those.

## Example workflows

Copies with plain names are in [Workflows with Boring Names](example_workflows/workflows_with_boring_names).

| Workflow | Boring name | What it is |
|---|---|---|
| **Geiru Toneido Default** | `default_geiru_context_degradation_protection_workflow` | **Current default for continuations.** Context Noise + Keystone + Keystone Attention, with Geiru Save / Load Latent and Context Trim. |
| Easily Distracted Clown | `long_chain_keystone_attention_and_context_noise` | Context Noise + Keystone + Keystone Attention. |
| **Clown Biker Babe** | `hybrid_windows_window_director_8_windows` | **Current default for Hybrid Windows.** Window Director, 60 s in 8 windows. |
| Mad Clown Inventor | `long_chain_keystone_and_late_lock` | Keystone + capstone + Late Lock. |
| Noisy Clown | `long_chain_plus_context_noise` | Mad Clown Inventor + Context Noise. |
| Clown Coaster | `hybrid_windows_60_second_simple` | 60 s Hybrid Windows, 8 windows. |
| Clowns for Picard | `hybrid_windows_60_second_widescreen` | Clown Coaster in widescreen with `sound_first`. |
| Clown Control Freak | `hybrid_windows_window_director_3_windows` | Window Director, 3 windows. |
| everyone_wants_a_piece_of_the_clown | `motion_context_chain_cntxt_and_anchors` | Context + Anchoring chain. |
| withers_has_big_nattys | `static_vlog_odd_even_shots_cntxt_and_anchors` | Static vlog: odd shots fresh, even shots continue. |
| sane_clown_combiner | `join_clips_into_one_video` | Joins 10 chain clips into one video. For Context chains, [Geiru Join Clips](#geiru-join-clips) does it in one node. |
| one_node_clown_combiner | `join_chain_with_geiru_join_clips` | [Geiru Join Clips](#geiru-join-clips): joins a whole Context chain from its Save Latent files, sound included. |

**Chain examples:** load your pictures, write the prompt in **H3 Prompt IDE**, and press **Chain** (or **Run/Re-roll**) on Geiru Chain, not ComfyUI's Run. **Window Director examples:** start with **Run/Re-roll**; the READ ME note walks through it.

**Other packs the examples use:** [ComfyUI-H3-Prompt-IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE), [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite), [rgthree-comfy](https://github.com/rgthree/rgthree-comfy), [ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts), [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use), [ComfyMath](https://github.com/evanspearman/ComfyMath).

## Moved to experimental repos

- **Geiru Protection LoRA**: [Geiru-Protection-LoRa-Experimental](https://github.com/roycho87/Geiru-Protection-LoRa-Experimental).
- **Geiru Prophecy** and its workflows: [Geiru-Prophecy-Experimental-](https://github.com/roycho87/Geiru-Prophecy-Experimental-).

## Install

Install **Geiru Context Suite** from ComfyUI-Manager, or:

```
cd ComfyUI/custom_nodes
git clone https://github.com/roycho87/geiru_context_suite
```

No extra Python packages needed.

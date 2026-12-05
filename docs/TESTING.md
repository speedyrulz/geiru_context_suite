# Testing

The tests are the safety net for the update plan ([UPDATE_PLAN.md](UPDATE_PLAN.md), Phase 0). They run on a CPU
with plain PyTorch, so no GPU or model download is needed.

## What is covered

| Area | File |
|---|---|
| Every module imports; the 14 nodes and the HTTP routes are registered | `tests/unit/test_import.py` |
| Frame, latent and audio-step arithmetic; masks and packing helpers | `tests/unit/test_frame_math.py` |
| Geiru Context and Geiru Anchoring: held latents, masks, audio windows, feathering, pass-through cases, the checks of the audio grid and of Context Trim's settings | `tests/unit/test_context_anchoring.py` |
| Geiru Keystone (graft, restore, tack-on), Geiru Late Lock (mask function), Geiru Context Noise (ramp) | `tests/unit/test_keystone_latelock_noise.py` |
| Balanced attention of Keystone Attention and Hybrid Windows, on every route, against a brute-force softmax | `tests/unit/test_balanced_attention.py` |
| Geiru Context Trim: frames and sound | `tests/unit/test_trim.py` |
| Geiru Join Clips: finding a chain's clips (latents, VHS and ComfyUI videos), the cut of each clip, sound on the whole video's timeline with cross-fades, joins written to H.264 and read back, refusals, Cancel (needs PyAV) | `tests/unit/test_join_clips.py` |
| Geiru Save / Load Latent: round trip, naming, metadata, path guards | `tests/unit/test_latent_io.py` |
| Clown Chain slots and same-origin guard, Geiru Shot Counter | `tests/unit/test_chain_and_counter.py` |
| Hybrid Windows helpers, crash protection, Window Director folder, previews and routes | `tests/unit/test_hybrid_and_director.py` |
| `tools/compare_latents.py` | `tests/unit/test_compare_latents.py` |
| The browser scripts: every `web/*.js` parses, the Chain and Window Director buttons work against a fake ComfyUI frontend, and setting checks show as pop-ups (needs `node`, skipped without it) | `tests/unit/test_web_js.py`, `tests/js/*.test.mjs` |
| ComfyUI internals the pack relies on, and that the test stubs still behave like upstream | `tests/compat/test_comfy_api.py` |

The balanced-attention reference takes q, k and v from the stock H3 attention block, so a change upstream in how
H3 builds them (norms, rope) also shows up as a failure. Against a real ComfyUI it covers the rope path too.

### Known bugs

A known bug that isn't fixed yet can get a test marked `xfail(strict=True)`. It shows as `xfailed` until then.
Because the marker is strict, the run fails with `XPASS` once the bug is fixed. That is the reminder to remove the
marker in the same commit as the fix. (None are open now: B1 and B8 had them until 1.1.25.)

## Two modes

- **Stub mode** (the default): `tests/stubs` stands in for the parts of ComfyUI the pack imports. This is fast and needs
  only PyTorch. Tests that need the real thing are skipped.
- **Real mode**: set `COMFYUI_PATH` to a ComfyUI checkout. The same tests then run against ComfyUI's own modules (on
  the CPU), plus the compatibility tests in `tests/compat`.

Either way, the pack is loaded as a package without running its `__init__.py`. A fake `server` module records the
routes the pack registers, so the route handlers can be called directly.

## Running the tests

Stub mode, from the repository folder:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r tests/requirements.txt
```

```bash
python -m pytest
```

Real mode, against the ComfyUI commit CI pins (see `COMFYUI_PINNED` in `.github/workflows/ci.yml`):

```bash
git clone https://github.com/comfyanonymous/ComfyUI ../ComfyUI-test
```

```bash
git -C ../ComfyUI-test checkout 82994d9cb928d3d88cbf1c0e02d87a715aca6398
```

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
grep -v -E '^[[:space:]]*(#|$)|^(torch|torchvision)([<>=!~ ].*)?$|^(comfyui-frontend-package|comfyui-workflow-templates|comfyui-embedded-docs|kornia|spandrel|PyOpenGL|comfy-angle)\b' ../ComfyUI-test/requirements.txt > /tmp/comfy-reqs.txt
```

```bash
pip install -r /tmp/comfy-reqs.txt -r tests/requirements.txt
```

```bash
COMFYUI_PATH=../ComfyUI-test python -m pytest
```

Use a separate virtual environment for this. Don't point `COMFYUI_PATH` at the ComfyUI you render with, because its
`custom_nodes` folder doesn't matter here and its Python packages may differ.

Lint:

```bash
pip install ruff==0.17.6
```

```bash
ruff check .
```

## CI

`.github/workflows/ci.yml` runs on every push and pull request, and weekly:

| Job | What | Blocking |
|---|---|---|
| `lint` | `ruff check` (pyflakes rules, `ruff.toml`) | yes |
| `tests (stubs, Python 3.11 / 3.13)` | the suite in stub mode | yes |
| `tests + compatibility (ComfyUI pinned)` | the whole suite against the pinned ComfyUI commit | yes |
| `tests + compatibility (ComfyUI master)` | the same against ComfyUI master | no (early warning) |

When master breaks, the failing test names the ComfyUI internal that moved. Fix the pack (or the stub), then bump
`COMFYUI_PINNED`, so the pinned job tests the new commit from then on.

## A/B checks on a GPU

Changes in Phases 2 and 3 must leave the output unchanged. CPU tests can't render H3, so compare real renders:

1. Render a seeded workflow before the change and save its latents (Geiru Save Latent).
2. Apply the change, restart ComfyUI and render the same workflow with the same seed into another folder.
3. Compare the two:

```bash
python tools/compare_latents.py ComfyUI/output/ab_before ComfyUI/output/ab_after
```

It compares the files with the same name in both folders (or two files). It prints whether each tensor is identical,
and the largest and mean difference. For the video it also prints the first and last latent that differ. Exit code:
0 = identical, 1 = different, 2 = could not compare. `--atol` / `--rtol` allow a tolerance, for example for a change
that is expected to reorder floating-point sums.

Tips from the 1.2.0 check (see `docs/UPDATE_PLAN.md`, Phase 2):
- Render the "before" side twice, in two ComfyUI processes, before comparing with "after". If those two differ, the
  setup isn't deterministic, and a before/after difference says nothing about the change.
- The bundled workflows use LoRAs and attention nodes from other packs. For an A/B, a prompt with only ComfyUI's own
  H3 nodes (Reference to Video, Sigma Shift, Basic Guider, Sampler Custom Advanced) and this pack's nodes is enough,
  at a small size (512x288) and with a fixed seed.
- Change one thing between the two sides: point `custom_nodes` at the old or new copy of the pack, restart ComfyUI,
  and use a separate `--output-directory` per side so crash protection and Window Director files don't mix.
- To test crash protection, kill ComfyUI (SIGKILL) once the first window file appears under
  `output/geiru_hybrid_progress/crash_protection/`, start it again and queue the same prompt. The result must match
  a run that wasn't stopped.

## Adding tests

- Import the pack's modules with `load("module_name")` from `tests/_harness.py`, not with a plain `import`.
- Use the `out_dirs` fixture for anything that reads or writes ComfyUI's output or input folder.
- Use `make_patcher()` for a model patcher: the real `ModelPatcher` in real mode, a stand-in with the same clone
  semantics otherwise.
- Mark tests that only make sense against real ComfyUI with `@pytest.mark.real_comfy`.
- If a stub needs more of ComfyUI, mirror upstream's code at the pinned commit. Add a parity check to
  `tests/compat/test_comfy_api.py` when the behaviour matters.

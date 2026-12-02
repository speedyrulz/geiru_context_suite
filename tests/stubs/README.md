# ComfyUI stubs

Minimal stand-ins for the parts of ComfyUI the pack imports, so the unit tests run on a plain CPU
PyTorch install. They are used only when `COMFYUI_PATH` is not set (see `tests/conftest.py`).

Each stub mirrors the upstream behaviour the pack relies on, as of ComfyUI commit
`82994d9cb928d3d88cbf1c0e02d87a715aca6398`. The real-ComfyUI CI job runs the same tests against
upstream, so a stub that drifts from upstream shows up as a test that passes here and fails there.

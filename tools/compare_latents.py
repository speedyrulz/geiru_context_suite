#!/usr/bin/env python
"""Compare two Geiru / Motion Context Save Latent files (or two folders of them).

Use it for A/B checks of changes that must not change the output: render the same seeded workflow before and after
the change, save the latents, then

    python tools/compare_latents.py before/clip_00001.safetensors after/clip_00001.safetensors
    python tools/compare_latents.py output/before_folder output/after_folder

For each tensor (video, audio) it prints whether the two are identical, the largest and mean absolute difference,
and for the video the first and last latent (time index) that differ. With two folders, the files with the same
name in both are compared.

Exit code: 0 = identical (or within --atol / --rtol), 1 = different, 2 = could not compare (missing file, other keys).
Needs only torch and safetensors; runs on the CPU.
"""
import argparse
import os
import sys


def _load(path):
    from safetensors import safe_open
    tensors, meta = {}, {}
    with safe_open(path, "pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def _time_span(diff):
    """[B, C, T, ...] boolean -> (first, last) time index that differs, or None."""
    if diff.ndim < 3:
        return None
    per_t = diff.flatten(0, 1).flatten(2).any(dim=-1).any(dim=0) if diff.ndim > 3 else diff.flatten(0, 1).any(0)
    idx = per_t.nonzero().flatten().tolist()
    return (idx[0], idx[-1]) if idx else None


def compare_tensors(name, a, b, atol=0.0, rtol=0.0, out=print):
    """Returns True when a and b match (exactly, or within the tolerances)."""
    import torch
    if a.shape != b.shape:
        out(f"  {name}: DIFFERENT shapes {tuple(a.shape)} vs {tuple(b.shape)}")
        return False
    if a.dtype != b.dtype:
        out(f"  {name}: note: dtypes differ ({a.dtype} vs {b.dtype}); comparing as float32")
    if torch.equal(a, b) and a.dtype == b.dtype:
        out(f"  {name}: identical {tuple(a.shape)} {a.dtype}")
        return True
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    nan_a, nan_b = torch.isnan(af), torch.isnan(bf)
    d = torch.where(nan_a & nan_b, torch.zeros_like(d), d)
    d = torch.where(nan_a ^ nan_b, torch.full_like(d, float("inf")), d)
    close = d <= (atol + rtol * bf.abs().nan_to_num(0.0))
    n_diff = int((~close).sum())
    ok = n_diff == 0
    label = "within tolerance" if ok else "DIFFERENT"
    msg = (f"  {name}: {label} {tuple(a.shape)}: max abs diff {float(d.max()):.6g}, mean {float(d.mean()):.6g}, "
           f"{n_diff} of {d.numel()} values outside atol={atol:g} rtol={rtol:g}")
    span = _time_span(~close) if not ok else None
    if span is not None:
        msg += f", time index {span[0]}..{span[1]}"
    out(msg)
    return ok


def compare_files(path_a, path_b, atol=0.0, rtol=0.0, out=print):
    """0 = same, 1 = different, 2 = could not compare."""
    try:
        ta, ma = _load(path_a)
        tb, mb = _load(path_b)
    except Exception as e:
        out(f"{path_a} vs {path_b}: could not read: {e}")
        return 2
    out(f"{path_a} vs {path_b}")
    if set(ta) != set(tb):
        out(f"  different tensors: {sorted(ta)} vs {sorted(tb)}")
        return 2
    same = True
    for k in sorted(ta):
        same &= compare_tensors(k, ta[k], tb[k], atol, rtol, out)
    for k in sorted(set(ma) | set(mb)):
        if ma.get(k) != mb.get(k):
            out(f"  note: metadata '{k}' differs: {ma.get(k)!r} vs {mb.get(k)!r}")
    return 0 if same else 1


def compare_folders(dir_a, dir_b, atol=0.0, rtol=0.0, out=print):
    names_a = {f for f in os.listdir(dir_a) if f.endswith(".safetensors")}
    names_b = {f for f in os.listdir(dir_b) if f.endswith(".safetensors")}
    common = sorted(names_a & names_b)
    for f in sorted(names_a ^ names_b):
        out(f"only in {'the first' if f in names_a else 'the second'} folder: {f}")
    if not common:
        out("no files with the same name in both folders")
        return 2
    codes = [compare_files(os.path.join(dir_a, f), os.path.join(dir_b, f), atol, rtol, out) for f in common]
    code = max(codes)
    if names_a ^ names_b:
        code = max(code, 2)
    out(f"{codes.count(0)} of {len(common)} file(s) match")
    return code


def main(argv=None, out=print):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("a", help="first .safetensors file or folder")
    p.add_argument("b", help="second .safetensors file or folder")
    p.add_argument("--atol", type=float, default=0.0, help="absolute tolerance (default 0: exact)")
    p.add_argument("--rtol", type=float, default=0.0, help="relative tolerance (default 0: exact)")
    args = p.parse_args(argv)
    if os.path.isdir(args.a) and os.path.isdir(args.b):
        return compare_folders(args.a, args.b, args.atol, args.rtol, out)
    for path in (args.a, args.b):
        if not os.path.isfile(path):
            out(f"not a file: {path}")
            return 2
    return compare_files(args.a, args.b, args.atol, args.rtol, out)


if __name__ == "__main__":
    sys.exit(main())

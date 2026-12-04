"""
Register-spill and shared-memory check for the Triton kernels, without a GPU.

Triton can compile for any NVIDIA architecture on a CPU-only machine; its bundled ptxas then reports, per kernel,
the registers used and any bytes spilled to local memory (spills turn register traffic into slow memory traffic).
This compiles the decode kernel (512- and 640-value paths) and the split-combine kernel for each target and
configuration, with the alignment hints Triton applies at run time, and fails if a checked configuration spills or
needs more shared memory than the GPU allows per block.

    python check_spills.py                     # defaults on sm_89 (RTX 4090), sm_80 (A100), sm_90 (H100)
    python check_spills.py --all-configs       # also the tuning sweep's configurations (report only)

Note: a non-zero "stack frame" without spill bytes is libdevice's sin/cos slow path keeping a small table in local
memory; the kernel range-reduces angles so that path is never taken. Only spill stores/loads are counted.
"""
import argparse
import importlib.util
import os
import re
import subprocess
import sys

os.environ.pop("TRITON_INTERPRET", None)          # must compile, not interpret

import triton                                     # noqa: E402
from triton.backends.compiler import GPUTarget    # noqa: E402
from triton.compiler import ASTSource             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SMEM_LIMIT = {80: 163 * 1024, 89: 99 * 1024, 90: 227 * 1024}      # max dynamic shared memory per block
NAMES = {80: "A100", 89: "RTX 4090", 90: "H100"}
DEFAULT = (16, 8, 3)                              # block_n, num_warps, num_stages (kv_shared_decode defaults)
SWEEP = [(bn, nw, ns) for bn in (16, 32) for nw in (4, 8) for ns in (1, 2, 3)]


def load_module():
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("kv_shared_decode", os.path.join(HERE, "kv_shared_decode.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ptxas_report(ptx, arch):
    # Triton bundles two ptxas builds; newer PTX versions (e.g. for sm_90a) need the newer one
    bin_dir = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"kv512_check_{os.getpid()}.ptx")
    target = re.search(r"^\.target (\S+)", ptx, re.M).group(1)          # e.g. sm_89 or sm_90a
    with open(path, "w") as f:
        f.write(ptx)
    errors = []
    try:
        for exe in ("ptxas", "ptxas-blackwell"):
            exe = os.path.join(bin_dir, exe)
            if not os.path.exists(exe):
                continue
            r = subprocess.run([exe, "-v", f"--gpu-name={target}", path, "-o", os.devnull],
                               capture_output=True, text=True)
            if r.returncode == 0:
                break
            errors.append(r.stderr.strip().splitlines()[0] if r.stderr.strip() else f"exit {r.returncode}")
        else:
            raise RuntimeError(f"no bundled ptxas accepted the PTX for {target}: {errors}")
    finally:
        os.remove(path)
    text = r.stderr + r.stdout
    regs = int(re.search(r"Used (\d+) registers", text).group(1))
    m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", text)
    return regs, int(m.group(1)), int(m.group(2))


def compile_kernel(fn, types, constexprs, arch, num_warps, num_stages):
    sig = {n: types.get(n, "constexpr" if n in constexprs else "i32") for n in fn.arg_names}
    # alignment hints Triton derives at run time for 16-byte-aligned pointers and strides
    aligned = [n for n in fn.arg_names if sig[n].startswith("*") or n.startswith("s_")]
    attrs = {(fn.arg_names.index(n),): [["tt.divisibility", 16]] for n in aligned}
    cst = {(fn.arg_names.index(n),): v for n, v in constexprs.items()}
    ck = triton.compile(ASTSource(fn, sig, constexprs=cst, attrs=attrs), target=GPUTarget("cuda", arch, 32),
                        options=dict(num_warps=num_warps, num_stages=num_stages))
    regs, st, ld = ptxas_report(ck.asm["ptx"], arch)
    return dict(regs=regs, spill_store=st, spill_load=ld, smem=ck.metadata.shared)


def split_kernel(mod, arch, bn, nw, ns, kr_stored, G=16, h_kv=1):
    types = dict(Q="*bf16", W="*bf16", Cache="*bf16", BlockTable="*i32", SeqLens="*i32", PosOffset="*i32",
                 InvFreq="*fp32", PartAcc="*fp32", PartM="*fp32", PartL="*fp32", qk_scale="fp32",
                 tokens_per_split="i32")
    const = dict(H_KV=h_kv, G=G, G_PAD=max(16, G), D=512, N_PAIRS=64, ROT_B=256, PAGE=64, BLOCK_N=bn,
                 KR_STORED=kr_stored)
    return compile_kernel(mod._kv_shared_decode_split_kernel, types, const, arch, nw, ns)


def combine_kernel(mod, arch):
    types = dict(PartAcc="*fp32", PartM="*fp32", PartL="*fp32", Out="*bf16", nsplit="i32")
    return compile_kernel(mod._combine_splits_kernel, types, dict(H_Q=16, D=512, SPLIT_BLOCK=16), arch, 4, 2)


def run(archs=(89, 80, 90), all_configs=False, verbose=True):
    mod = load_module()
    failures, rows = [], []
    for arch in archs:
        configs = SWEEP if all_configs else [DEFAULT]
        for kr in (False, True):
            for bn, nw, ns in configs:
                checked = (bn, nw, ns) == DEFAULT
                name = f"sm_{arch} ({NAMES[arch]})  {'640' if kr else '512'}  block_n={bn} warps={nw} stages={ns}"
                try:
                    r = split_kernel(mod, arch, bn, nw, ns, kr)
                except Exception as e:                       # e.g. out of shared memory at compile time
                    rows.append(f"{name}: does not compile ({type(e).__name__})")
                    if checked:
                        failures.append(f"{name}: does not compile: {e}")
                    continue
                spills = r["spill_store"] + r["spill_load"]
                too_big = r["smem"] > SMEM_LIMIT[arch]
                rows.append(f"{name}: {r['regs']:3d} regs, spills {r['spill_store']}/{r['spill_load']} B, "
                            f"smem {r['smem'] // 1024} KiB{' (exceeds limit)' if too_big else ''}"
                            f"{'' if checked else '   [report only]'}")
                if checked and (spills or too_big):
                    failures.append(f"{name}: {spills} B spilled, {r['smem']} B shared memory")
        r = combine_kernel(mod, arch)
        rows.append(f"sm_{arch} ({NAMES[arch]})  combine kernel: {r['regs']} regs, spills "
                    f"{r['spill_store']}/{r['spill_load']} B")
        if r["spill_store"] + r["spill_load"]:
            failures.append(f"sm_{arch} combine kernel spills")
    if verbose:
        print(f"triton {triton.__version__}")
        print("\n".join(rows))
        print("\nOK: no spills in the checked configurations" if not failures else "\nFAIL:\n  " + "\n  ".join(failures))
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, action="append", help="e.g. --arch 89 (default: 89, 80, 90)")
    ap.add_argument("--all-configs", action="store_true")
    a = ap.parse_args()
    sys.exit(1 if run(tuple(a.arch or (89, 80, 90)), a.all_configs) else 0)

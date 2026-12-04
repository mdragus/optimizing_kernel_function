"""
Does the 512-value path work, and is it as fast as expected, on this GPU (written for an RTX 4090)?

Part 1  kernel (this process)
  - registers / spills of the kernels Triton actually compiled on this machine (CompiledKernel.n_regs / n_spills)
  - bandwidth of the fused kernel at Gemma 4 12B global-layer shapes (16 query heads, 1 KV head, head_dim 512)
  - 512- vs 640-value layout at identical settings
Part 2  vLLM (two fresh processes via vllm_compare.py: stock, then GEMMA4_KV512=1)
  - all global layers verified by the load-time checks, none disabled
  - KV capacity in the same fixed pool
  - greedy answers identical, or diverging only at near-ties
  - decode speed vs stock (eager mode in both)

Each check prints PASS / FAIL against a stated expectation; exit code 1 if any check fails.

    pip install -e .                            # in the vLLM environment
    python check_4090.py                        # kernel + vLLM
    python check_4090.py --skip-vllm            # kernel only (no vLLM needed)
"""
import argparse
import sys

import torch
import triton

import vllm_compare
from kv_shared_decode import _combine_splits_kernel, _kv_shared_decode_split_kernel, kv_kr640_decode, kv_shared_decode

PEAK_GBPS = {"RTX 4090": 1008, "RTX A6000": 768, "L40S": 864, "A100": 2039, "H100": 3350}
results = []


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def gpu_peak():
    name = torch.cuda.get_device_name()
    for key, gbps in PEAK_GBPS.items():
        if key.lower() in name.lower():
            return name, gbps
    return name, None


def compiled_kernels(fn):
    """CompiledKernel objects Triton built for `fn` in this process (cache layout differs across versions)."""
    caches = getattr(fn, "device_caches", None) or getattr(fn, "cache", {})
    out = []
    for dev_cache in caches.values():
        entries = dev_cache[0] if isinstance(dev_cache, tuple) else dev_cache
        out += list(entries.values())
    return out


def bench(fn, cache, bt, lens, q, w, inv, L):
    return triton.testing.do_bench(lambda: fn(q, w, cache, bt, lens, inv, sm_scale=1.0, max_seq_len=L))


def kernel_part(args):
    name, peak = gpu_peak()
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {name} ({props.total_memory / 2**30:.0f} GiB, sm_{props.major}{props.minor}), torch "
          f"{torch.__version__}, triton {triton.__version__}\n")
    if "4090" not in name:
        print(f"note: expectations below were calibrated on an RTX 4090; this is a {name}\n")
    dev, dt, D, PAGE = "cuda", torch.bfloat16, 512, 64
    inv = (1.0 / 1e6 ** (torch.arange(64).float() * 2 / D)).to(dev)
    w = torch.ones(D, device=dev, dtype=dt)

    rows = []
    shapes = [(1, 16, 1, 32768), (8, 16, 1, 32768), (4, 16, 1, 131072), (4, 32, 4, 32768)]
    for B, Hq, Hkv, L in shapes:
        pages = B * L // PAGE
        bt = torch.arange(pages, device=dev, dtype=torch.int32).view(B, L // PAGE)
        lens = torch.full((B,), L, device=dev, dtype=torch.int32)
        q = torch.randn(B, Hq, D, device=dev, dtype=dt)
        v = torch.randn(pages, PAGE, Hkv, D, device=dev, dtype=dt)
        ms512 = bench(kv_shared_decode, v, bt, lens, q, w, inv, L)
        gb512 = v.numel() * 2 / ms512 / 1e6
        del v
        kv = torch.randn(pages, PAGE, Hkv, D + 128, device=dev, dtype=dt)
        ms640 = bench(kv_kr640_decode, kv, bt, lens, q, w, inv, L)
        del kv
        torch.cuda.empty_cache()
        rows.append((B, Hq, Hkv, L, ms512, gb512, ms640))
        print(f"  B={B} Hq={Hq} Hkv={Hkv} L={L:6d}: 512 {ms512:.3f} ms ({gb512:.0f} GB/s"
              + (f", {100 * gb512 / peak:.0f}% of peak" if peak else "") + f")  |  640 {ms640:.3f} ms  "
              f"->  640/512 = {ms640 / ms512:.2f}x")
    print()

    # registers / spills of what was actually compiled here (only meaningful after the launches above)
    for fn, label in ((_kv_shared_decode_split_kernel, "decode kernel"), (_combine_splits_kernel, "combine kernel")):
        ks = compiled_kernels(fn)
        regs = [getattr(k, "n_regs", None) for k in ks]
        spills = [getattr(k, "n_spills", None) for k in ks]
        if not ks or None in spills:
            check(f"{label}: no register spills", False, "could not read n_spills from Triton's cache "
                  "(run check_spills.py for the offline report)")
        else:
            check(f"{label}: no register spills", max(spills) == 0,
                  f"{len(ks)} compiled variant(s), registers {sorted(set(regs))}, spills {sorted(set(spills))}")

    big = [r for r in rows if r[0] * r[3] >= 131072]                   # >= 128K cached tokens: bandwidth-bound
    best = max(r[5] for r in big)
    if peak:
        check("kernel reaches >= 60% of peak bandwidth at >= 128K cached tokens", best >= 0.6 * peak,
              f"best {best:.0f} GB/s = {100 * best / peak:.0f}% of {peak} GB/s (measured before: ~78-85% on a 4090)")
    ratios = [r[6] / r[4] for r in big]
    check("512-value layout is faster than the 640-value layout at >= 128K cached tokens", min(ratios) > 1.0,
          f"640/512 time ratio {min(ratios):.2f}-{max(ratios):.2f}x (ideal if purely bandwidth-bound: 1.25x)")


def vllm_part(args):
    print("\nvLLM: stock run, then plugin run (each loads the model; several minutes) ...", flush=True)
    stock = vllm_compare.run("stock", args)
    kv = vllm_compare.run("kv512", args)
    n_global = args.expect_global_layers
    check(f"plugin verified all {n_global} global layers", kv["verified_layers"] == n_global and not kv["disabled"],
          f"{kv['verified_layers']} verified" + (f"; {kv['disabled']}" if kv["disabled"] else ""))
    check("stock run untouched by the plugin", stock["verified_layers"] == 0, f"{stock['verified_layers']} verified")
    if stock["kv_tokens"] and kv["kv_tokens"]:
        ratio = kv["kv_tokens"] / stock["kv_tokens"]
        check("more tokens fit in the same KV pool", ratio > 1.05,
              f"stock {stock['kv_tokens']:,} -> 512-value {kv['kv_tokens']:,} tokens ({ratio:.2f}x; the global "
              f"layers' share halves, sliding-window layers are unchanged)")
    else:
        check("more tokens fit in the same KV pool", False, "vLLM's capacity log line not found")
    rows = vllm_compare.compare_answers(stock, kv)
    decisive = [r for r in rows if r[0] == "DECISIVE"]
    check("greedy answers identical or diverging only at near-ties", not decisive,
          ", ".join(f"{s}" + (f"@{d} ({m if m is None else round(m, 3)})" if d is not None else "") for s, d, m in rows))
    r = kv["decode_tok_s"] / stock["decode_tok_s"]
    check("decode speed within 10% of stock (or faster)", r >= 0.9,
          f"stock {stock['decode_tok_s']:.1f} tok/s ({stock['decode_ms_per_step']:.1f} ms/step), 512-value "
          f"{kv['decode_tok_s']:.1f} tok/s ({kv['decode_ms_per_step']:.1f} ms/step) -> {r:.2f}x. At this context "
          f"length a decode step mostly reads weights; eager-mode overhead is the plugin's main cost")


def main():
    ap = vllm_compare.add_args(argparse.ArgumentParser(description=__doc__,
                                                       formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--skip-vllm", action="store_true")
    ap.add_argument("--expect-global-layers", type=int, default=8, help="8 for gemma-4-12B")
    args = ap.parse_args()
    if args.skip_vllm:
        if not torch.cuda.is_available():
            sys.exit("needs a CUDA GPU")
        kernel_part(args)
    else:
        # the kernel part runs in its own process: a CUDA context left in this process would take memory vLLM
        # needs (on a 24 GB card the 12B leaves well under 1 GB)
        import subprocess
        p = subprocess.run([sys.executable, __file__, "--skip-vllm"], capture_output=True, text=True)
        print(p.stdout, end="", flush=True)
        for line in p.stdout.splitlines():
            if line.startswith(("[PASS] ", "[FAIL] ")):
                name, _, detail = line[7:].partition(": ")
                results.append((name, line.startswith("[PASS]"), detail))
        if p.returncode != 0 and not any(not ok for _, ok, _ in results):
            check("kernel part runs", False, p.stderr[-2000:])
        try:
            vllm_part(args)
        except RuntimeError as e:
            check("vLLM runs", False, str(e))
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed" + ("" if not n_fail else " -- see FAIL lines above"))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

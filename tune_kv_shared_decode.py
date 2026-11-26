"""GPU tuning sweep (needs CUDA). Prints time and achieved bandwidth per config.

Usage:  python tune_kv_shared_decode.py [512|640] [B Hq Hkv L]
        512 (default) tunes the v-only kernel, 640 tunes the [k_R | v] baseline.
"""
import sys, torch, triton
from kv_shared_decode import kv_shared_decode, kv_kr640_decode

args = sys.argv[1:]
layout = args.pop(0) if args and args[0] in ("512", "640") else "512"
fn = kv_shared_decode if layout == "512" else kv_kr640_decode

dev, dt, D, PAGE = "cuda", torch.bfloat16, 512, 64
B, Hq, Hkv, L = (int(x) for x in (args[:4] if len(args) >= 4 else (4, 32, 4, 32768)))
print(f"{torch.cuda.get_device_name()}  layout={layout}  B={B} Hq={Hq} Hkv={Hkv} L={L}")
inv = (1 / 1e6 ** (torch.arange(64).float() * 2 / D)).to(dev)
width = D if layout == "512" else D + 128
vc = torch.randn(B * L // PAGE, PAGE, Hkv, width, device=dev, dtype=dt)
bt = torch.arange(B * L // PAGE, device=dev, dtype=torch.int32).view(B, -1)
lens = torch.full((B,), L, device=dev, dtype=torch.int32)
q, w = torch.randn(B, Hq, D, device=dev, dtype=dt), torch.ones(D, device=dev, dtype=dt)
nbytes = vc.numel() * vc.element_size()
results = []
for bn in (16, 32):
    for nw in (4, 8):
        for ns in (1, 2, 3):
            for tps in (None, 256, 512, 1024):
                tag = f"block_n={bn:2d} warps={nw} stages={ns} split={str(tps):>4}"
                try:
                    ms = triton.testing.do_bench(lambda: fn(
                        q, w, vc, bt, lens, inv, sm_scale=1.0, max_seq_len=L, block_n=bn, num_warps=nw,
                        num_stages=ns, tokens_per_split=tps))
                    results.append((ms, tag))
                    print(f"{tag}: {ms:.3f} ms  {nbytes / ms / 1e6:.0f} GB/s", flush=True)
                except Exception as e:
                    print(f"{tag}: failed ({type(e).__name__})", flush=True)
results.sort()
print("\nbest 3:")
for ms, tag in results[:3]:
    print(f"  {tag}: {ms:.3f} ms  {nbytes / ms / 1e6:.0f} GB/s")

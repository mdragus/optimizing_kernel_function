"""GPU tuning sweep for kv_shared_decode (needs CUDA). Prints time and achieved bandwidth per config."""
import sys, torch, triton
from kv_shared_decode import kv_shared_decode

dev, dt, D, PAGE = "cuda", torch.bfloat16, 512, 64
B, Hq, Hkv, L = (int(x) for x in (sys.argv[1:5] if len(sys.argv) >= 5 else (4, 32, 4, 32768)))
print(f"{torch.cuda.get_device_name()}  B={B} Hq={Hq} Hkv={Hkv} L={L}")
inv = (1 / 1e6 ** (torch.arange(64).float() * 2 / D)).to(dev)
vc = torch.randn(B * L // PAGE, PAGE, Hkv, D, device=dev, dtype=dt)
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
                    ms = triton.testing.do_bench(lambda: kv_shared_decode(
                        q, w, vc, bt, lens, inv, max_seq_len=L, block_n=bn, num_warps=nw,
                        num_stages=ns, tokens_per_split=tps))
                    results.append((ms, tag))
                    print(f"{tag}: {ms:.3f} ms  {nbytes / ms / 1e6:.0f} GB/s", flush=True)
                except Exception as e:
                    print(f"{tag}: failed ({type(e).__name__})", flush=True)
results.sort()
print("\nbest 3:")
for ms, tag in results[:3]:
    print(f"  {tag}: {ms:.3f} ms  {nbytes / ms / 1e6:.0f} GB/s")

"""GPU benchmark (needs CUDA).

For each shape it times, with the same kernel design and settings:
  512  - this work: cache holds only v, k_R rebuilt in registers
  640  - the 640-value row of Bainsla, arXiv:2611.23035 (37.5% per the Gemma 4 report, arXiv:2607.02770):
         cache holds [k_R (128) | v (512)], k_R loaded
  SDPA - PyTorch scaled_dot_product_attention on a materialised 1024-value K+V cache (weak reference:
         no fast path for head_dim=512; reported as OOM if it runs out of memory)
GB/s is each kernel's own cache bytes / time.  "640/512" > 1 means the 512-value kernel is faster.

Usage:  python bench_kv_shared_decode.py [--no-sdpa]
"""
import sys, torch, triton
import torch.nn.functional as F
from kv_shared_decode import kv_shared_decode, kv_kr640_decode

assert torch.cuda.is_available(), "benchmark needs a GPU"
run_sdpa = "--no-sdpa" not in sys.argv
dev, dt = "cuda", torch.bfloat16
D, n_pairs, PAGE = 512, 64, 64
SM_SCALE = 1.0          # Gemma 4's attention scaling
inv_freq = (1.0 / 1e6 ** (torch.arange(n_pairs).float() * 2 / D)).to(dev)

props = torch.cuda.get_device_properties(0)
mem_gb = props.total_memory / 2**30
print(f"GPU: {props.name}  ({mem_gb:.0f} GB, sm_{props.major}{props.minor}), torch {torch.__version__}, "
      f"triton {triton.__version__}")

shapes = [(1, 32, 4, 8192), (1, 32, 4, 32768), (8, 32, 4, 8192), (4, 32, 4, 32768), (1, 32, 4, 131072)]
if mem_gb > 60:
    shapes += [(16, 32, 4, 32768)]

print(f"{'shape':>16} | {'512 (v only)':>22} | {'640 (k_R + v)':>22} | {'640/512':>7} |"
      f"{' SDPA 1024 (K+V)' if run_sdpa else ''}")
for B, Hq, Hkv, L in shapes:
    torch.cuda.empty_cache()
    pages = B * L // PAGE
    bt = torch.arange(pages, device=dev, dtype=torch.int32).view(B, L // PAGE)
    lens = torch.full((B,), L, device=dev, dtype=torch.int32)
    q = torch.randn(B, Hq, D, device=dev, dtype=dt)
    w = torch.ones(D, device=dev, dtype=dt)

    v_cache = torch.randn(pages, PAGE, Hkv, D, device=dev, dtype=dt)
    ms512 = triton.testing.do_bench(
        lambda: kv_shared_decode(q, w, v_cache, bt, lens, inv_freq, sm_scale=SM_SCALE, max_seq_len=L))
    gb512 = v_cache.numel() * v_cache.element_size() / ms512 / 1e6
    del v_cache

    # timing only, so random contents are fine (reference.build_kr640_cache makes a real one)
    kv640 = torch.randn(pages, PAGE, Hkv, 2 * n_pairs + D, device=dev, dtype=dt)
    ms640 = triton.testing.do_bench(
        lambda: kv_kr640_decode(q, w, kv640, bt, lens, inv_freq, sm_scale=SM_SCALE, max_seq_len=L))
    gb640 = kv640.numel() * kv640.element_size() / ms640 / 1e6
    del kv640

    line = (f"B={B:3d} L={L:6d} | {ms512:7.3f} ms {gb512:6.0f} GB/s | {ms640:7.3f} ms {gb640:6.0f} GB/s | "
            f"{ms640 / ms512:6.2f}x |")
    if run_sdpa:
        torch.cuda.empty_cache()
        try:
            k = torch.randn(B, Hkv, L, D, device=dev, dtype=dt); v = torch.randn_like(k)
            qs = q.view(B, Hq, 1, D)
            ms_ref = triton.testing.do_bench(
                lambda: F.scaled_dot_product_attention(qs, k, v, enable_gqa=True))
            line += f" {ms_ref:8.3f} ms"
        except torch.OutOfMemoryError:
            line += "      OOM"
        finally:
            k = v = None
    print(line, flush=True)

print("\nIdeal if both were purely bandwidth-bound at equal efficiency: 640/512 = 1.25x")

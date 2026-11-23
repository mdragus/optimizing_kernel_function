"""GPU benchmark (needs CUDA). Times the fused 512-value kernel and reports achieved HBM bandwidth,
next to a PyTorch SDPA baseline that has to read a materialised 1024-value K+V cache."""
import math, torch, triton
import torch.nn.functional as F
from kv_shared_decode import kv_shared_decode

assert torch.cuda.is_available(), "benchmark needs a GPU"
dev, dt = "cuda", torch.bfloat16
D, n_pairs, PAGE = 512, 64, 64
inv_freq = (1.0 / 1e6 ** (torch.arange(n_pairs).float() * 2 / D)).to(dev)

for B, Hq, Hkv, L in [(1, 32, 4, 32768), (8, 32, 4, 8192), (16, 32, 4, 32768), (1, 32, 4, 131072)]:
    pages = B * L // PAGE
    v_cache = torch.randn(pages, PAGE, Hkv, D, device=dev, dtype=dt)
    bt = torch.arange(pages, device=dev, dtype=torch.int32).view(B, L // PAGE)
    lens = torch.full((B,), L, device=dev, dtype=torch.int32)
    q = torch.randn(B, Hq, D, device=dev, dtype=dt)
    w = torch.ones(D, device=dev, dtype=dt)
    fn = lambda: kv_shared_decode(q, w, v_cache, bt, lens, inv_freq, tokens_per_split=1024)
    ms = triton.testing.do_bench(fn)
    gbps = v_cache.numel() * v_cache.element_size() / ms / 1e6

    k = torch.randn(B, Hkv, L, D, device=dev, dtype=dt); v = torch.randn_like(k)
    qs = q.view(B, Hq, 1, D)
    ms_ref = triton.testing.do_bench(lambda: F.scaled_dot_product_attention(qs, k, v, enable_gqa=True))
    print(f"B={B:3d} L={L:6d}  fused(512 vals) {ms:7.3f} ms  {gbps:6.0f} GB/s   |  "
          f"SDPA(K+V, 1024 vals) {ms_ref:7.3f} ms   speedup {ms_ref/ms:4.2f}x")

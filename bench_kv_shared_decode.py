"""GPU benchmark (needs CUDA). Times the fused 512-value kernel and reports achieved HBM bandwidth,
next to a PyTorch SDPA baseline that has to read a materialised 1024-value K+V cache.

Shapes are scaled to the GPU's memory, so it runs on 24 GB cards (RTX 4090) as well as 80 GB (H100).
SDPA has no fast path for head_dim=512 and may fall back to a math path that expands K/V per query
head; if the baseline runs out of memory it is reported as OOM and the fused kernel is still timed."""
import torch, triton
import torch.nn.functional as F
from kv_shared_decode import kv_shared_decode

assert torch.cuda.is_available(), "benchmark needs a GPU"
dev, dt = "cuda", torch.bfloat16
D, n_pairs, PAGE = 512, 64, 64
inv_freq = (1.0 / 1e6 ** (torch.arange(n_pairs).float() * 2 / D)).to(dev)

props = torch.cuda.get_device_properties(0)
mem_gb = props.total_memory / 2**30
print(f"GPU: {props.name}  ({mem_gb:.0f} GB, sm_{props.major}{props.minor}), torch {torch.__version__}, "
      f"triton {triton.__version__}")

shapes = [(1, 32, 4, 8192), (1, 32, 4, 32768), (8, 32, 4, 8192), (4, 32, 4, 32768), (1, 32, 4, 131072)]
if mem_gb > 60:
    shapes += [(16, 32, 4, 32768)]

for B, Hq, Hkv, L in shapes:
    torch.cuda.empty_cache()
    pages = B * L // PAGE
    v_cache = torch.randn(pages, PAGE, Hkv, D, device=dev, dtype=dt)
    bt = torch.arange(pages, device=dev, dtype=torch.int32).view(B, L // PAGE)
    lens = torch.full((B,), L, device=dev, dtype=torch.int32)
    q = torch.randn(B, Hq, D, device=dev, dtype=dt)
    w = torch.ones(D, device=dev, dtype=dt)
    fn = lambda: kv_shared_decode(q, w, v_cache, bt, lens, inv_freq, tokens_per_split=1024)
    ms = triton.testing.do_bench(fn)
    gbps = v_cache.numel() * v_cache.element_size() / ms / 1e6
    line = (f"B={B:3d} L={L:6d}  fused(512 vals) {ms:7.3f} ms  {gbps:6.0f} GB/s   |  ")
    del v_cache, bt

    try:
        k = torch.randn(B, Hkv, L, D, device=dev, dtype=dt); v = torch.randn_like(k)
        qs = q.view(B, Hq, 1, D)
        ms_ref = triton.testing.do_bench(
            lambda: F.scaled_dot_product_attention(qs, k, v, enable_gqa=True))
        line += f"SDPA(K+V, 1024 vals) {ms_ref:7.3f} ms   speedup {ms_ref/ms:5.2f}x"
    except torch.OutOfMemoryError:
        line += "SDPA(K+V, 1024 vals)  OOM"
    finally:
        k = v = None
    print(line, flush=True)

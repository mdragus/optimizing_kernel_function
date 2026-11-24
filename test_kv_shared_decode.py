"""Correctness test vs. a plain PyTorch reference that materialises K = RoPE(w⊙v) and V = v.
Runs on GPU, or on CPU with TRITON_INTERPRET=1."""
import math, os, sys, torch
from kv_shared_decode import kv_shared_decode, rope_pairs, LAYOUT_HALF_SPLIT, LAYOUT_LEADING

dev = "cuda" if torch.cuda.is_available() else "cpu"


def apply_partial_rope(x, pos, inv_freq, layout):
    """HF-style: out = x*cos + rotate_half(x)*sin, restricted to the rotated pairs."""
    D = x.shape[-1]
    a, b = rope_pairs(D, inv_freq.numel(), layout)
    ang = pos.float()[..., None] * inv_freq                       # [..., n_pairs]
    c, s = torch.cos(ang), torch.sin(ang)
    out = x.clone()
    out[..., a] = x[..., a] * c - x[..., b] * s
    out[..., b] = x[..., b] * c + x[..., a] * s
    return out


def reference(q, w, v_cache, block_table, seq_lens, inv_freq, pos_offset, sm_scale, layout):
    B, Hq, D = q.shape
    _, PAGE, Hkv, _ = v_cache.shape
    G = Hq // Hkv
    out = torch.empty(B, Hq, D, dtype=torch.float32)
    for bi in range(B):
        L = int(seq_lens[bi])
        tok = torch.arange(L)
        v = v_cache[block_table[bi, tok // PAGE].long(), tok % PAGE].float().cpu()   # [L, Hkv, D]
        pos = (tok + int(pos_offset[bi]))[:, None].expand(L, Hkv)
        k = apply_partial_rope(w.float().cpu() * v, pos, inv_freq.cpu(), layout)    # explicit K
        k, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)                 # [L, Hq, D]
        s = torch.einsum("hd,lhd->hl", q[bi].float().cpu(), k) * sm_scale
        out[bi] = torch.einsum("hl,lhd->hd", s.softmax(-1), vv)
    return out


INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def run(B, Hq, Hkv, seq_lens, layout, dtype, PAGE=32, tokens_per_split=64, seed=0, ref_pos_shift=0,
        max_seq_len=None, pos_base=0):
    torch.manual_seed(seed)
    D, n_pairs, base = 512, 64, 1_000_000.0
    if layout == LAYOUT_HALF_SPLIT:   # HF "proportional": exponent over full head_dim
        inv_freq = 1.0 / base ** (torch.arange(n_pairs).float() * 2 / D)
    else:
        inv_freq = 1.0 / base ** (torch.arange(n_pairs).float() * 2 / (2 * n_pairs))
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    max_pages = math.ceil(max(seq_lens) / PAGE)
    n_pages = B * max_pages + 3
    # shuffled physical pages to exercise the block table
    block_table = torch.randperm(n_pages)[: B * max_pages].view(B, max_pages).int()
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    v_cache = rms(torch.randn(n_pages, PAGE, Hkv, D)).to(dtype)                     # v = RMSNorm(.)
    w = (1.0 + 0.5 * torch.randn(D)).to(dtype)
    q = (rms(torch.randn(B, Hq, D)) * 3).to(dtype)
    pos_offset = torch.randint(0, 5000, (B,), dtype=torch.int32) + pos_base
    sm_scale = 1.0 / math.sqrt(D)

    out = kv_shared_decode(q.to(dev), w.to(dev), v_cache.to(dev), block_table.to(dev),
                           seq_lens_t.to(dev), inv_freq.to(dev), pos_offset=pos_offset.to(dev),
                           sm_scale=sm_scale, layout=layout, block_n=16,
                           tokens_per_split=tokens_per_split, max_seq_len=max_seq_len).float().cpu()
    ref = reference(q, w, v_cache, block_table, seq_lens_t, inv_freq, pos_offset + ref_pos_shift,
                    sm_scale, layout)
    err = (out - ref).abs().max().item()
    ok = err < 2e-2
    print(f"B={B} Hq={Hq} Hkv={Hkv} lens={seq_lens} layout={layout} {dtype}: max|err|={err:.2e} "
          f"{'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    oks = [
        run(1, 8, 1, [37], LAYOUT_HALF_SPLIT, torch.float16),            # Gemma-4-like GQA 8:1
        run(2, 16, 2, [200, 65], LAYOUT_HALF_SPLIT, torch.float16),      # ragged batch, 4 splits
        run(3, 4, 4, [1, 130, 96], LAYOUT_HALF_SPLIT, torch.float16),    # 1-token seq, empty splits
        run(2, 8, 2, [150, 33], LAYOUT_LEADING, torch.float16),          # other p-RoPE layout
        run(1, 32, 4, [1000], LAYOUT_HALF_SPLIT, torch.float16, PAGE=64, tokens_per_split=256),
        # automatic split sizing + caller-provided max_seq_len (no GPU->CPU sync)
        run(2, 32, 4, [3000, 700], LAYOUT_HALF_SPLIT, torch.float16, PAGE=64, tokens_per_split=None,
            max_seq_len=3000),
        # positions ~200K: angles > 1e5 rad (range-reduction path)
        run(1, 8, 1, [300], LAYOUT_HALF_SPLIT, torch.float16, pos_base=200_000),
    ]
    if INTERPRET:
        # Triton's CPU interpreter computes bf16 tl.dot incorrectly (even a bare 16x16 dot),
        # so bf16 is only checked on a real GPU.
        print("bf16 skipped under TRITON_INTERPRET=1 (interpreter bf16 dot bug)")
    else:
        oks.append(run(3, 4, 4, [1, 130, 96], LAYOUT_HALF_SPLIT, torch.bfloat16))
    # sensitivity check: reference with RoPE positions off by one must NOT match
    print("negative control (reference positions shifted by 1, expected FAIL):")
    oks.append(not run(1, 8, 1, [37], LAYOUT_HALF_SPLIT, torch.float16, ref_pos_shift=1))
    print("ALL PASSED" if all(oks) else "SOME TESTS FAILED")
    sys.exit(0 if all(oks) else 1)

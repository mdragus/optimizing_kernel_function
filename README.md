# Fused K=V decode attention for Gemma 4 global layers (512 values/token)

A Triton decode kernel that keeps **only `v` (512 values per token per KV head)** in the paged KV
cache. It rebuilds the key `k_j = p-RoPE(w ⊙ v_j, pos_j)` in registers and reuses the same `v_j`
registers for the `P·V` accumulation. Each cached token is read from HBM exactly once.

| layout | values / token / KV head | global-KV saving |
|---|---|---|
| standard K + V | 1024 | – |
| arXiv:2611.23035 (k_R + v, overlapping views) | 640 | 37.5 % |
| **this kernel (v only)** | **512** | **50 %** |

## Files
- `kv_shared_decode.py`: the split-K (flash-decoding) Triton kernel, the split-combine kernel and the Python wrapper.
- `test_kv_shared_decode.py`: correctness test against a PyTorch reference that builds K explicitly.
- `bench_kv_shared_decode.py`: GPU benchmark.

```bash
TRITON_INTERPRET=1 python test_kv_shared_decode.py   # CPU, no GPU needed
python test_kv_shared_decode.py                      # GPU (also tests bf16)
python bench_kv_shared_decode.py                     # GPU timing
```

## How it works

### The obstacle
RoPE pairs dimension `a` with a partner `b`. Gemma 4's proportional p-RoPE uses `b = a + 256`
for `a < 64`. To rotate `w ⊙ v` in registers, each partner value has to move across the register
tile, which costs shuffles or a trip through shared memory. You also can't fold the rotation into
`q` once, because the angle depends on each token's `pos_j`.

### The trick: move the permutation onto the query
Write RoPE as `RoPE(x) = x ⊙ C_j + rot_half(x) ⊙ S_j`. Here `C = cos`, `S = sin` on the rotated
dims and `C = 1`, `S = 0` on the other 384. `rot_half` is a fixed **signed permutation** `P`, so

```
q · (P x ⊙ S_j) = (Pᵀ q) · (x ⊙ S_j)
```

The permutation moves off the per-token key and onto the query, which is the same for every token.
With `x = w ⊙ v_j`:

```
q · k_j = (q ⊙ w) · (C_j ⊙ v_j)  +  (q̂ ⊙ w) · (S_j ⊙ v_j),     q̂ = Pᵀ q
```

`q⊙w` and `q̂⊙w` are computed **once per decode step** (`prepare_query`, a few KB). This step also
folds `w_U` into `q_U`, the same move the 640-value paper made, and extends it to the rotated dims.

### The inner loop (per tile of `BLOCK_N` cached tokens)
1. **Single HBM load.** Load the `[BLOCK_N, 512]` tile of `v` once, through the block table for the paged cache.
2. **Rebuild the key in registers.** Compute `angle = pos_j · inv_freq`: only **64 cos + 64 sin per token**.
   View the tile as `[BLOCK_N, 8 chunks, 64]`. Only chunks 0 and 4 are rotary, so cos/sin are just
   *broadcast* over the chunk axis, with no gathers or shuffles. This produces `C⊙v` and `S⊙v`.
3. **Fused logits.** Two tensor-core dots: `(q⊙w)·(C⊙v)ᵀ + (q̂⊙w)·(S⊙v)ᵀ`. The result is exactly `q·k_j`.
4. **Reuse `v` for the output.** Online softmax, then `acc += P · v` on the *same* registers. There is no second read.

### Other design choices
- **GQA grouping.** One program handles every query head that shares a KV head, so a `v` tile is read once for the whole group. The group is padded to 16 rows because `tl.dot` needs M ≥ 16.
- **Split-K (flash-decoding).** The sequence is split across programs so that batch-1 decode still fills the GPU. A small second kernel combines the partial `(acc, m, l)` results and handles empty splits.
- **Paged cache.** Tiles never cross a page, so each tile needs only one scalar block-table lookup.
- **Two p-RoPE layouts.** `LAYOUT_HALF_SPLIT` is HF "proportional" RoPE, Gemma 4 global, pairs `(i, i+256)`. `LAYOUT_LEADING` uses pairs `(i, i+64)` inside the first 128 dims.

### Cost
Per token, the kernel saves 512 × 2 B = 1 KB of HBM reads compared with K+V (256 B compared with the
640-value layout). In exchange it runs 128 trig ops, about 1.5 K multiplies and a second
`[G,512]×[512,N]` dot. In decode the tensor cores are mostly idle and the kernel is limited by
bandwidth, so this extra work should cost little.

## Integration notes
- **Cache write:** store `v = RMSNorm(W_k x)` only. Never compute or store `k`.
- **Prefill** is compute-bound, so it can build `k` on the fly and use any standard attention kernel. Only the cache contents change.
- `q` must already be RoPE'd at its own position, as usual. `w` is the *effective* k-norm multiplier. If the checkpoint uses the `x·(1+weight)` convention, pass `1 + weight`.
- `sm_scale` defaults to `1/√D`. Pass the model's own value. Gemma 3/4-style q/k-norm models usually use `1.0`; check the config.

## Status
- Correctness is verified in the Triton CPU interpreter (fp16): GQA, ragged batches, a 1-token sequence, empty splits, a shuffled paged block table, both layouts, and a 1000-token case with 8 splits. Max error is about 1.9e-3 against the explicit-K reference. A negative control (positions off by one) fails with an error of 0.62.
- **Not yet run on a GPU:** bf16 (the CPU interpreter has a bf16 `tl.dot` bug), performance, and tuning of `block_n`, `num_warps`, `num_stages` and `tokens_per_split`.
- Possible next step: shrink the `sin` dot from K=512 to K=128, since `S⊙v` is zero outside the rotary chunks.

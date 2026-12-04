# Fused K=V decode attention for Gemma 4 global layers (512 values/token)

A Triton decode kernel that keeps **only `v` (512 values per token per KV head)** in the paged KV
cache. It rebuilds the key `k_j = p-RoPE(w ⊙ v_j, pos_j)` in registers and reuses the same `v_j`
registers for the `P·V` accumulation. Each cached token is read from HBM exactly once.

| layout | values / token / KV head | global-KV saving |
|---|---|---|
| standard K + V | 1024 | – |
| k_R + v, read by stock kernels through two overlapping views [2] | 640 | 37.5 % [1] |
| **this kernel (v only)** | **512** | **50 %** |

Counts are cached **values** (tensor elements) per token per KV head, independent of the number format; at 16 bits per
value (bf16/fp16), 1,024 / 640 / 512 values take 2,048 / 1,280 / 1,024 bytes.

The 640-value layout follows directly from the Gemma 4 design: on the 384 unrotated dims `k_U = w_U ⊙ v_U`, and `w_U` is a constant that folds into the query, so only the
128 rotated key dims `k_R` need storing next to `v`. The Gemma 4 technical report [1] states that key-as-value reuse
plus p-RoPE reduce the global KV cache by up to 37.5%. Bainsla [2] stores this 640-value row in vLLM, reads it with
unchanged attention kernels through two overlapping views, and measures the serving effect (Gemma 4 31B on A100).
That paper leaves the 512-value row open (its §3, "Why not 512 values"): rebuilding `k_R` from `v` for every cached
token needs a new kernel, because each token's rotation angle differs. That kernel is what this repository is.

[1] Gemma Team, *Gemma 4 technical report*, arXiv:2607.02770, 2026. https://huggingface.co/papers/2607.02770
[2] K. Bainsla, *Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with
    Unchanged Attention Kernels*, arXiv:2611.23035v2, 19 Nov 2026.

Our 640-value baseline stores the same 640 values as [2] (`[k_A | k_B | v]` rather than its `[k_R | v_U | v_R]`) and
reads them with this repository's kernel, not vLLM's. It isolates the cost of the layout; it does not reproduce [2]'s
measurements.

## Files
- `kv_shared_decode.py`: the split-K (flash-decoding) Triton kernel, the split-combine kernel and the Python wrappers
  `kv_shared_decode` (512 values, v only) and `kv_kr640_decode` (640-value baseline). Inputs are validated
  (shapes, dtypes, contiguity, devices) and **`sm_scale` is required**: Gemma 4 uses 1.0, not 1/√D.
- `reference.py`: the single plain-PyTorch definition of the math (RoPE, K = RoPE(w·v), attention, the 640-value cache
  builder). Every test compares against it, and `tests/test_reference.py` checks it against Hugging Face's Gemma 4.
- `tests/`: pytest suite. It runs on CPU through the Triton interpreter (automatic without a GPU), or on a GPU, which adds
  the bf16 and compile-cache tests. CI runs it on every push (`.github/workflows/tests.yml`).
- `bench_kv_shared_decode.py`: GPU benchmark, 512 vs 640 vs SDPA (`--no-sdpa` to skip SDPA).
- `gemma4_e2e_check.py`: end-to-end check inside a real Gemma 4 model (Hugging Face `transformers`): layer outputs,
  logits and generated tokens against stock HF, plus measured KV-cache memory. `--tiny-random` self-tests on CPU.
- `vllm_kv512/`, `pyproject.toml`, `vllm_compare.py`: a vLLM 0.34 plugin (prototype, eager mode) that stores v only
  for Gemma 4's global K=V layers and decodes them with the kernel; see `docs/vllm_integration.md` for how each
  change fits into vLLM, with diagrams. It is fail-closed: `vllm_kv512/guard.py` checks the served model
  (allowlist, load-time probes of its own RoPE/projection/norms, sampled runtime key checks) and falls back to stock.
- `check_4090.py`: one command that checks the kernel and the vLLM plugin on a GPU (written for an RTX 4090): no
  register spills in the kernels compiled there, bandwidth at Gemma 4 12B shapes, 512 vs 640, plugin verified,
  KV capacity, answers vs stock, decode speed vs stock. Prints PASS/FAIL per check.
- `check_spills.py`: registers, spills and shared memory of the kernels for sm_89 / sm_80 / sm_90, compiled offline
  with Triton's bundled ptxas (no GPU needed; run in CI by `tests/test_spills.py`).
- `chat.py`: ask a Gemma 4 K=V instruct model questions with the kernel on (or `--stock`); see below.
- `tune_kv_shared_decode.py`: GPU tuning sweep (`block_n`, `num_warps`, `num_stages`, split size); `python tune_kv_shared_decode.py 640` tunes the baseline.

```bash
pip install pytest
pytest -q tests/                                     # CPU (interpreter) or GPU, picked automatically
python bench_kv_shared_decode.py                     # GPU timing
python tune_kv_shared_decode.py                      # GPU tuning sweep
```

## How it works

### The obstacle
RoPE pairs dimension `a` with a partner `b` (Gemma 4's proportional p-RoPE: `b = a + 256`, `a < 64`).
Rotating `w ⊙ v` in registers needs each partner value, which normally means shuffles or a trip through
shared memory. And you can't fold the rotation into `q` once, because the angle depends on each token's `pos_j`.

### The trick: the rotary dims are two contiguous 64-wide blocks
Block A is dims `[0, 64)` and block B is dims `[256, 320)`. Load each block as its own `[BLOCK_N, 64]` tile,
and pair *i* sits at the **same register position** in both tiles, so the rotation is purely element-wise.
The logit splits into:

```
q·k_j = (q ⊙ w ⊙ 1_U) · v_j          one K=512 dot on the raw v tile (q's rotated dims zeroed; w_U folded in)
      + q_A · k_A  +  q_B · k_B       two K=64 dots on the rebuilt rotary key blocks
k_A = (w_A⊙v_A)·cos − (w_B⊙v_B)·sin,   k_B = (w_B⊙v_B)·cos + (w_A⊙v_A)·sin
```

### The inner loop (per tile of `BLOCK_N` cached tokens)
1. **Single HBM load.** Load the `[BLOCK_N, 512]` tile of `v` through the block table (paged cache). The two
   64-wide rotary blocks are read again from the same, just-fetched cache lines, so they're L2 hits with no extra HBM bytes.
2. **Rebuild the key in registers.** cos/sin come from the angle-addition formula,
   `angle(n0+t) = angle(n0) + angle(t)`, with an `angle(t)` table built once before the loop. That's
   **64 sin + 64 cos per tile** (not per token) plus 4 FMAs per element, on `[BLOCK_N, 64]` tiles only.
   The tile's base angle is first reduced to [−π, π] (Cody–Waite, two-constant 2π), so sin/cos never take
   libdevice's slow path for angles > ~1e5 rad (positions > ~100K with the fastest RoPE frequency).
3. **Fused logits.** Three accumulating tensor-core dots, unrotated (K=512) + A (K=64) + B (K=64), which equal `q·k_j` exactly.
4. **Reuse `v` for the output.** Online softmax, then `acc += P · v` on the *same* tile. There is no second read.

All query prep (fold `w`, zero the rotary dims, load `q_A`/`q_B`) happens inside the kernel, once per program.
The wrapper launches nothing else.

### Other design choices
- **GQA grouping.** One program handles every query head that shares a KV head, so a `v` tile is read once for the whole group. The group is padded to 16 rows because `tl.dot` needs M ≥ 16.
- **Split-K (flash-decoding).** The split size is chosen automatically to fill the GPU about 2×, but with ≥256 tokens per split so the fp32 partials stay small. A small second kernel combines the partial `(acc, m, l)` results and handles empty splits.
- **No host sync.** Pass `max_seq_len` (a Python int) so the wrapper doesn't need `seq_lens.max().item()`.
- **Paged cache.** Tiles never cross a page, so each tile needs only one scalar block-table lookup.
- **Two p-RoPE layouts** (`reference.RopeLayout`). `HALF_SPLIT` is HF "proportional" RoPE, Gemma 4 global, pairs `(i, i+256)`. `LEADING` uses pairs `(i, i+64)`.
- **Exact RoPE angles.** `pos × inv_freq` is kept exact with one `fma` (product + rounding error) and reduced to [−π, π]
  before sin/cos. A plain fp32 product is off by up to ~0.008 rad at position ~2e5, which matters with scale 1.0.

### The 640-value baseline
To measure 512 against the 640-value layout like-for-like, the same kernel has a compile-time flag `KR_STORED`.
With it set, the cache row is `[k_A (64) | k_B (64) | v (512)]`, where the rotated key dims were computed when the token
was written (`build_kr640_cache`). The loop then *loads* `k_A`/`k_B` instead of rebuilding them. Everything else is
identical: tiles, dots, softmax, splits and launch settings. The two runs differ only in cache layout:
512 reads 20% fewer bytes but does the rotation math, while 640 does no math but reads 128 more values per token.
If both were purely bandwidth-bound at equal efficiency, 640 would take 1.25× as long.

### History: v1 → v2
v1 rebuilt cos/sin-weighted copies of the whole 512-wide tile through `[BLOCK_N, 8, 64]` reshapes and ran
two K=512 dots (one of them 75% zeros). It was correct, but on an RTX 4090 it reached only about 40–235 GB/s of
about 1,008 GB/s: it was limited by instruction count, not memory. Compiled for sm_89, v2 has about 2.7× fewer
SASS instructions (2,352 vs 6,272) and uses 45 KB of shared memory instead of 80 KB (BLOCK_N=16, 8 warps, no spills).

### Cost
Per token, the kernel saves 512 × 2 B = 1 KB of HBM reads compared with K+V (256 B compared with the
640-value layout). In exchange it adds 2 × 64-wide L2 re-reads, a few FMAs per rotary element, and two small K=64 dots.

## Checking it inside a real Gemma 4
The architecture was confirmed against `transformers` 5.24.1 (`models/gemma4/modeling_gemma4.py`). With
`attention_k_eq_v`, global layers have no `v_proj`. `v = v_norm(k_proj(x))` with no scale, `k = RoPE(k_norm(k_proj(x)))`
where `k_norm` multiplies by `weight` directly, and RoPE is "proportional" (`partial_rotary_factor` 0.25, θ = 1e6,
head_dim 512, 64 pairs `(i, i+256)`). **Attention scaling is 1.0**, so pass `sm_scale=1.0` (the argument is required, with no default).

Of the Gemma 4 checkpoints, `gemma-4-12B`, `26B-A4B` and `31B` set `attention_k_eq_v: true`; `E2B` and `E4B` don't.
`gemma-4-12B` fits a 48 GB GPU in bf16 (global layers: 16 query heads sharing 1 KV head).

```bash
pip install transformers==5.24.1 accelerate huggingface_hub
python gemma4_e2e_check.py --model google/gemma-4-12B --prompt-tokens 1024 --new-tokens 128
```

`gemma4_e2e_check.py` wraps `Gemma4TextAttention.forward`. For global K=V layers it keeps a paged v-only cache and
calls the kernel during decode, using the layer's own `k_norm` weight and the model's own `inv_freq` and scaling.
Sliding-window layers and prefill stay stock. It runs:
1. **Layer check:** kernel vs HF attention output for every global layer at every decode step.
2. **End-to-end:** teacher-forced logits vs stock HF (top-1 agreement, KL), plus a free-running greedy decode.
3. **Lean run:** decodes with *no* global K/V in HF's cache, reporting measured cache bytes (1024 / 640 / 512) and peak GPU memory.

`google/gemma-4-12B` is a `gemma4_unified` checkpoint (`Gemma4UnifiedForConditionalGeneration`). Its text attention
is code-identical to `gemma4`'s, and the script patches both families. It loads the class the checkpoint declares.

Self-test on CPU with a tiny random Gemma 4, including a KV-shared global layer (`--tiny-random unified` for the
unified classes; `--model <dir> --device cpu` loads a saved small checkpoint through the real loading path):
`TRITON_INTERPRET=1 python gemma4_e2e_check.py --tiny-random` passes (also run by `tests/test_e2e_tiny.py`), with 0.4% max layer error, 100% top-1 agreement,
identical tokens, and 0 bytes of global K/V in HF's cache. With RoPE frequencies deliberately off by 1% it fails
(110% layer error, 42% top-1).

The whole-model saving is smaller than 50%: sliding-window layers keep their own, window-capped K+V cache.

## Asking the model questions
`chat.py` loads an instruction-tuned Gemma 4 K=V checkpoint with the kernel on its global layers. Those layers keep
only a v cache and decode through `kv_shared_decode`; sliding-window layers and the prompt prefill stay stock.
It needs an NVIDIA GPU (~24 GB for `gemma-4-12B-it` in bf16).

```bash
python chat.py                                          # interactive (/reset clears, empty line quits)
python chat.py --prompt "Explain rotary position embeddings in two sentences."
python chat.py --stock --prompt "..."                   # same model, plain Hugging Face, for comparison
python chat.py --temperature 0.7 --top-p 0.95           # sample instead of greedy
```

After each answer it prints the token count, decode speed and the size of the global v cache. Decode speed here is
dominated by Hugging Face's Python overhead, not the kernel. `tests/test_e2e_tiny.py` checks that `chat.py` gives the
same greedy tokens with and without the kernel on a tiny saved checkpoint.

## Integration notes
- **Cache write:** store `v = RMSNorm(W_k x)` only. Never compute or store `k`.
- **Prefill** is compute-bound, so it can build `k` on the fly and use any standard attention kernel. Only the cache contents change.
- `q` must already be RoPE'd at its own position, as usual. `w` is the *effective* k-norm multiplier. If the checkpoint uses the `x·(1+weight)` convention, pass `1 + weight`.
- `sm_scale` is required. Pass the model's own value: Gemma 4 uses `1.0`. Other q/k-norm models may differ; check the config.
- `max_seq_len` (a Python int) avoids a GPU→CPU sync, but it is trusted, not checked against `seq_lens`.

## Status
- **Inside the real `google/gemma-4-12B`** (RTX 4090 24 GB, bf16, transformers 5.24.1, 1,024-token prompt + 128 decode
  steps): `gemma4_e2e_check.py` **PASS**.
  - Layer check: 1,024 kernel calls (8 global layers × 128 steps), max relative error 1.75% (mean 0.35%) against HF's
    attention output. This is bf16 rounding.
  - Logits (teacher-forced): 100% top-1 agreement, mean KL 7.6e-5 (max 7.6e-3).
  - Lean run with no global K/V in HF's cache: 128/128 greedy tokens identical to stock HF. The default prompt is a
    repeated paragraph (an easy copy task); `--prompt-file` takes real text.
  - Global KV cache: 18.00 MiB (HF K+V) → **9.00 MiB** (v only), measured, at 1,152 tokens: 8 KB/token saved, about
    1 GB per 128K-token sequence. Peak GPU memory didn't drop at this length (weights and prefill buffers dominate).
- **Kernel tests:** v1 passes on an RTX 4090 (fp16, bf16). v2 passes in the Triton CPU interpreter (fp16), including both
  layouts (512 and 640), positions around 200K and automatic split sizing. v2 in bf16 on a GPU is covered by the Gemma run above.
- **Performance, RTX 4090 (≈1,008 GB/s peak):** v1 reached 40–235 GB/s. v2 reaches about 630–790 GB/s on the benchmark
  shapes and **858 GB/s (85% of peak)** at B=4, L=32K with tuned settings (now the defaults). Still to measure: the
  512-vs-640 comparison on a GPU, long-context peak memory on a ≥48 GB GPU, and H100.

# vLLM integration: how the 512-value cache plugs into vLLM 0.34

Prototype status: correctness-first, **eager mode only** (no CUDA graphs), 16-bit KV cache, Gemma 4 K=V models.
The decode path uses the fused kernel; prefill chunks use a slow fallback (rebuild K from `v`, plain attention).
Everything outside the global K=V layers (sliding-window layers, scheduler, sampler, ...) is unchanged.

Files: `vllm_kv512/plugin.py` (start-up hook), `vllm_kv512/backend.py` (vLLM classes), `vllm_kv512/core.py`
(cache write and attention, no vLLM import), `pyproject.toml` (entry point), `vllm_compare.py` (stock vs plugin).

## 0. Where a global layer's attention runs: stock vs plugin

```
STOCK vLLM (one decode step, one global K=V layer)

 Gemma4Attention.forward                         vllm/model_executor/models/gemma4.py
   qkv_proj -> q, k, v   (k_proj weights loaded into the K and V slots)
   k = RoPE(k_norm(k));  v = v_norm(v)
   self.attn(q, k, v) ─────────────────────┐
                                           ▼
 Attention.forward                               vllm/model_executor/layers/attention/attention.py
   ├─ unified_kv_cache_update  ──► TritonAttentionImpl.do_kv_cache_update
   │                                  writes K and V  ─────────► cache page: [K 512 | V 512] per token per head
   └─ unified_attention_with_output ► TritonAttentionImpl.forward
                                      Triton paged attention reads K and V (1,024 values / token / head)

WITH THE PLUGIN (GEMMA4_KV512=1)

 Gemma4Attention.forward                         unchanged
   self.attn(q, k, v) ─────────────────────┐     self.attn is now a KV512Attention
                                           ▼
 Attention.forward                               unchanged (KV512Attention inherits it)
   ├─ unified_kv_cache_update  ──► KV512Impl.do_kv_cache_update
   │                                  core.write_v: writes v only ──► cache page: [v 512] per token per head
   └─ unified_attention_with_output ► KV512Impl.forward ─► core.attend
                                      ├─ decode requests ──► kv_shared_decode   (our Triton kernel)
                                      │                      reads v once, rebuilds k_R in registers
                                      └─ prefill chunks ───► rebuild K = RoPE(w ⊙ v), SDPA  (fallback)
```

## 1. Start-up: getting our code into every vLLM process

vLLM runs the model in a separate engine process, so patching from the launching script would not reach it.
vLLM loads every installed `vllm.general_plugins` entry point in **each** process.

```
 pip install -e .   ──► pyproject.toml: [project.entry-points."vllm.general_plugins"]
                        gemma4_kv512 = "vllm_kv512.plugin:register"

 vLLM process start ──► load_general_plugins() ──► vllm_kv512.plugin.register()
                                                    │  GEMMA4_KV512 != "1" ─► return (stock vLLM)
                                                    ├─ register_backend(CUSTOM, "vllm_kv512.backend.KV512Backend")
                                                    ├─ gemma4.Attention          := attention_factory
                                                    └─ gemma4.Gemma4Attention.__init__ := wrapper
```

## 2. Model build: which layers get the new attention

```
 Gemma4Attention.__init__ (wrapper)
   set flag = config.attention_k_eq_v
   stock __init__ ... calls Attention(...)  ──► attention_factory
                                                 flag and global (no sliding window) and owns its cache?
                                                   yes ─► KV512Attention(..., attn_backend=KV512Backend)
                                                   no  ─► stock Attention(...)        (sliding / shared / non-K=V)
   after __init__, for KV512 layers:
     attn.kv512_w        = k_norm.weight                 (same Parameter: filled when weights load)
     attn.kv512_inv_freq = rotary_emb's own frequencies  (64 nonzero pairs; cannot drift from the model's RoPE)
```

## 3. Memory planning: reserving half the bytes

vLLM sizes the KV pool from each layer's spec. Bytes per token per KV head = `state_content_bytes`
(default: `(head_size + head_size_v) × dtype size`).

```
 KVCacheManager / page planner
   asks each layer: get_kv_cache_spec()
     stock Attention   ─► FullAttentionSpec(head 512, head_v 512)          = 2,048 bytes / token / head
     KV512Attention    ─► FullAttentionSpec(..., state_content_bytes=1024) = 1,024 bytes / token / head
   ─► fixed pool holds twice as many global-layer tokens ─► more requests fit
   ─► runner builds the layer's cache as [blocks, kv_heads, block_size, 512]
```

## 4. Cache write: storing v only

```
 step tokens' v [T, kv_heads, 512] + slot_mapping (flat slot = block × block_size + offset; -1 = padding)
   KV512Impl.do_kv_cache_update ─► core.write_v
     view kv_cache[blocks, H, N, 512] as [blocks, N, H, 512] (transpose, no copy)
     cache[slot // N, slot % N] = v          (padding slots skipped; K is never stored)
```

## 5. Attention: decode through the kernel, prefill through a fallback

```
 KV512Impl.forward(query [T, Hq, 512], kv_cache, metadata)
   metadata from the reused Triton builder: query_start_loc, seq_lens, block_table, max_seq_len
   core.attend
     requests with 1 query token (decode) ──► one launch of kv_shared_decode for all of them
                                                (cache view [pages, slot, H, 512], their block-table rows,
                                                 w = k_norm weight, inv_freq, sm_scale = 1.0)
     requests with >1 query token (prefill / chunked prefill), one at a time:
        gather v for positions 0..L-1 ─► K = RoPE(w ⊙ v) (reference.keys_from_v) ─► causal SDPA
   writes into vLLM's output buffer ─► o_proj (unchanged)
```

## 6. Metadata and CUDA graphs

```
 KV512Backend (subclass of TritonAttentionBackend)
   get_name()        = "CUSTOM"                 (registered in step 1)
   get_builder_cls() = KV512Builder             = Triton's builder, but _cudagraph_support = NEVER
   get_impl_cls()    = KV512Impl                = Triton's impl with the two methods above replaced
 ─► the decode path syncs once per layer (query_start_loc to CPU) and allocates per call: eager mode only.
```

## 7. Fail-closed checks: the kernel only runs where its assumptions are proven

The kernel assumes the model's key is `RoPE(w ⊙ v)` with a specific RoPE. Tests only cover the models they run on,
so the plugin checks **the model it is actually serving** and falls back to stock attention when in doubt
(`vllm_kv512/guard.py`, no vLLM import; tested against Hugging Face's Gemma 4 and deliberately altered models).

```
 1. MODEL BUILD (allowlist)            Gemma4Attention.__init__ ─► guard.allowlist(config)
      only verified configurations       Gemma 4, K=V, head_dim 512, proportional p-RoPE  ─► KV512Attention
      get the new layer                  anything else (e.g. a "gemma5", other RoPE)       ─► stock Attention
                                         GEMMA4_KV512_FORCE=1 skips this step only

 2. WEIGHTS LOADED (load-time checks)  vLLM: process_weights_after_loading, children first, BEFORE memory planning
      probe the layer's own code         check_rope:   feed unit vectors through the layer's rotary_emb at positions
      and weights                                      1..200,003; require disjoint 2-D rotations, angle =
                                                       position × inv_freq, a pair layout the kernel supports
                                                       (the measured layout is what the kernel then uses)
                                         check_k_eq_v: K and V slots of the fused projection agree;
                                                       k_norm(x) == w ⊙ v_norm(x)
      pass ─► stays on;  fail ─► kv512_disable(reason): stock K+V spec, stock write, stock attention
                                 (GEMMA4_KV512_STRICT=1 raises instead)

 3. SERVING (runtime check)            KV512Impl.forward receives vLLM's own key for the new tokens
      vLLM's key is ground truth         guard.check_keys(key, v, positions): key == RoPE(w ⊙ v)?
                                         GEMMA4_KV512_CHECK = sampled (default: first 16 steps per layer, then
                                         every 256th) | always | off.   mismatch ─► RuntimeError (never served)
```

The Hugging Face tools (`gemma4_e2e_check.py`, `chat.py`) run steps 1 and 2 with Hugging Face adapters and refuse
to use the kernel on a model that fails them.

## Not covered yet
- CUDA graphs (needs preallocated buffers and no CPU syncs), a real prefill kernel, speculative decoding.
- FP8 KV cache, KV-sharing consumer layers (Gemma 4 12B has none), prefix caching, KV transfer and offload.
- Tensor parallelism (the 12B's global layers have one KV head).

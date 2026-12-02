"""
vLLM-independent core of the 512-value integration (testable on CPU with the Triton interpreter).

vLLM hands each attention layer its cache as a logical page tensor  kv_cache[blocks, kv_heads, block_size, C].
For the global K=V layers we declare C = 512 values (v only), so  kv_cache.transpose(1, 2)  is exactly the
[pages, slot, kv_head, 512] layout kv_shared_decode reads (it takes arbitrary strides; no copy).

  write_v(...)  replaces the stock "write K and V" step: stores v at each token's slot.
  attend(...)   replaces the stock attention call:
                  decode requests (1 query token)  -> kv_shared_decode (the fused 512-value kernel)
                  prefill chunks  (>1 query token) -> rebuild K = RoPE(w * v) from the cache, plain attention
"""
import torch
import torch.nn.functional as F

from kv_shared_decode import kv_shared_decode
from reference import RopeLayout, gather_paged, keys_from_v

PAD_SLOT_ID = -1          # vLLM marks padding tokens with slot -1


def as_token_major(kv_cache: torch.Tensor) -> torch.Tensor:
    """[blocks, kv_heads, block_size, 512] -> [blocks, block_size, kv_heads, 512] view (no copy)."""
    return kv_cache.transpose(1, 2)


def write_v(kv_cache: torch.Tensor, value: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """Store v for each new token. value: [T, kv_heads, 512]; slot_mapping: [>=T] (flat slot = block * N + offset)."""
    cache = as_token_major(kv_cache)
    block_size = cache.shape[1]
    slots = slot_mapping[: value.shape[0]].long()
    keep = slots != PAD_SLOT_ID
    slots, value = slots[keep], value[keep]
    cache[slots // block_size, slots % block_size] = value.to(cache.dtype)


def token_positions(query_start_loc, seq_lens, num_tokens):
    """Position of each of this step's tokens: request r's tokens are the last q_len of its seq_len."""
    qsl = query_start_loc.cpu().long()
    seq = seq_lens.cpu().long()
    pos = torch.empty(num_tokens, dtype=torch.long)
    for r in range(qsl.numel() - 1):
        s, e = int(qsl[r]), min(int(qsl[r + 1]), num_tokens)
        if e > s:
            pos[s:e] = torch.arange(int(seq[r]) - (int(qsl[r + 1]) - s), int(seq[r]) - (int(qsl[r + 1]) - e))
    return pos


def attend(query, kv_cache, query_start_loc, seq_lens, block_table, max_seq_len, num_actual_tokens,
           w, inv_freq, sm_scale, output, layout=RopeLayout.HALF_SPLIT):
    """
    query:  [T, Hq, 512] (RoPE'd);  output: [T, Hq, 512], written in place for the first num_actual_tokens rows.
    query_start_loc: [R + 1] token offsets per request; seq_lens: [R] context length INCLUDING this step's tokens
    (their v is already written); block_table: [R, max_blocks]. Positions are 0..seq_len-1 (vLLM's).
    """
    cache = as_token_major(kv_cache)
    qsl = query_start_loc.cpu()                                   # eager prototype: one small sync per layer
    n_req = qsl.numel() - 1
    q_lens = (qsl[1:] - qsl[:-1])[:n_req]
    is_decode = q_lens == 1
    dec = torch.nonzero(is_decode).flatten()

    if dec.numel() > 0:                                           # all decode tokens in one kernel launch
        dev = query.device
        dec_dev = dec.to(dev)
        tok = qsl[:-1][dec].to(dev).long()
        out = kv_shared_decode(
            query[tok].contiguous(), w, cache, block_table[dec_dev].contiguous(),
            seq_lens[dec_dev].to(torch.int32).contiguous(), inv_freq, sm_scale=sm_scale,
            max_seq_len=max_seq_len, layout=layout)
        output[tok] = out

    if dec.numel() < n_req:                                       # prefill chunks: correctness-first fallback
        seq_cpu = seq_lens.cpu()
        for r in torch.nonzero(~is_decode).flatten().tolist():
            s, e = int(qsl[r]), int(qsl[r + 1])
            if e <= s or s >= num_actual_tokens:
                continue
            L, Tq = int(seq_cpu[r]), e - s
            v = gather_paged(cache, block_table[r], L)            # [L, Hkv, 512]
            pos = torch.arange(L, device=v.device)[:, None]
            k = keys_from_v(v, w, pos, inv_freq, layout).to(query.dtype)
            q = query[s:e]                                        # positions L-Tq .. L-1
            allowed = torch.arange(L, device=v.device)[None, :] <= torch.arange(L - Tq, L, device=v.device)[:, None]
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.to(query.dtype).transpose(0, 1)[None], attn_mask=allowed,
                                               scale=sm_scale, enable_gqa=True)
            output[s:e] = o[0].transpose(0, 1).to(output.dtype)
    return output

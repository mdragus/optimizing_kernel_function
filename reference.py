"""
Plain-PyTorch reference for Gemma 4 K=V global attention. This module is the single definition of "correct":
the tests, the 640-value cache builder and the end-to-end check all use it, and tests/test_reference.py checks
it against Hugging Face transformers' own Gemma 4 RoPE.

Math (per KV head; D = head_dim, n_pairs rotary pairs, pair i = dims (i, partner_offset + i)):
    v = RMSNorm(W_k x)                    no learned scale; this is what the 512-value cache stores
    k = RoPE(w * v, pos)                  w = k_norm weight (a plain multiplier); HF rotate_half convention:
        k[a] = x[a] cos - x[b] sin,  k[b] = x[b] cos + x[a] sin,  angle = pos * inv_freq[i]
    o = softmax(q . k * sm_scale) @ v     q already RoPE'd at its own position; Gemma 4 uses sm_scale = 1.0
"""
import enum

import torch


class RopeLayout(enum.IntEnum):
    """Where the partner of rotary dim i (i < n_pairs) lives."""
    HALF_SPLIT = 0   # partner i + D/2: HF "proportional" p-RoPE, used by Gemma 4 global layers
    LEADING = 1      # partner i + n_pairs: rotary dims are the first 2*n_pairs (GPT-NeoX partial RoPE)


def partner_offset(head_dim: int, n_pairs: int, layout: RopeLayout) -> int:
    return head_dim // 2 if RopeLayout(layout) == RopeLayout.HALF_SPLIT else n_pairs


def rope_pairs(head_dim: int, n_pairs: int, layout: RopeLayout):
    """(first, partner) index tensors of the rotated pairs."""
    i = torch.arange(n_pairs)
    return i, i + partner_offset(head_dim, n_pairs, layout)


def apply_partial_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, layout: RopeLayout):
    """x: [..., D] (computed in fp32), pos: broadcastable to x.shape[:-1]. Unrotated dims pass through."""
    a, b = rope_pairs(x.shape[-1], inv_freq.numel(), layout)
    a, b = a.to(x.device), b.to(x.device)
    # angles in float64: this is the exact math (for the given fp32 inv_freq), not an fp32 approximation of it
    ang = pos.double()[..., None] * inv_freq.float().double().to(x.device)
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    x = x.float()
    out = x.clone()
    out[..., a] = x[..., a] * c - x[..., b] * s
    out[..., b] = x[..., b] * c + x[..., a] * s
    return out


def keys_from_v(v: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor,
                layout: RopeLayout):
    """k = RoPE(w * v, pos) in fp32. v: [..., D], pos broadcastable to v.shape[:-1]."""
    return apply_partial_rope(v.float() * w.float().to(v.device), pos, inv_freq, layout)


def gather_paged(cache: torch.Tensor, block_table_row: torch.Tensor, length: int):
    """Tokens 0..length-1 of one sequence from a paged cache [P, PAGE, H, ...] -> [length, H, ...]."""
    page = cache.shape[1]
    tok = torch.arange(length, device=cache.device)
    return cache[block_table_row[tok // page].long(), tok % page]


def attention_reference(q, w, v_cache, block_table, seq_lens, inv_freq, pos_offset, sm_scale, layout):
    """Decode attention with an explicitly materialised K, fp32. Shapes as in kv_shared_decode."""
    B, Hq, D = q.shape
    Hkv = v_cache.shape[2]
    G = Hq // Hkv
    out = torch.empty(B, Hq, D, dtype=torch.float32, device=q.device)
    for bi in range(B):
        L = int(seq_lens[bi])
        v = gather_paged(v_cache, block_table[bi], L).float()                       # [L, Hkv, D]
        pos = (torch.arange(L, device=q.device) + int(pos_offset[bi]))[:, None]
        k = keys_from_v(v, w, pos, inv_freq, layout)
        k, v = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)                 # [L, Hq, D]
        s = torch.einsum("hd,lhd->hl", q[bi].float(), k) * sm_scale
        out[bi] = torch.einsum("hl,lhd->hd", s.softmax(-1), v)
    return out


def build_kr640_cache(v_cache, w, block_table, seq_lens, inv_freq, pos_offset=None,
                      layout=RopeLayout.HALF_SPLIT):
    """512-value v cache -> 640-value [k_A | k_B | v] cache (the rotated key dims stored at write time, as in
    the 640-value layout). Slots no sequence uses get position 0."""
    P, PAGE, Hkv, D = v_cache.shape
    n_pairs = inv_freq.numel()
    off = partner_offset(D, n_pairs, layout)
    B, max_pages = block_table.shape
    if pos_offset is None:
        pos_offset = torch.zeros(B, dtype=torch.int32, device=v_cache.device)
    pos = torch.zeros(P, PAGE, dtype=torch.float32, device=v_cache.device)
    for bi in range(B):
        L = int(seq_lens[bi])
        tok = torch.arange(L, device=v_cache.device)
        pos[block_table[bi, tok // PAGE].long(), tok % PAGE] = (tok + int(pos_offset[bi])).float()
    k = keys_from_v(v_cache, w, pos[:, :, None], inv_freq, layout)                  # [P, PAGE, Hkv, D]
    k_a, k_b = k[..., :n_pairs], k[..., off:off + n_pairs]
    return torch.cat([k_a.to(v_cache.dtype), k_b.to(v_cache.dtype), v_cache], dim=-1).contiguous()

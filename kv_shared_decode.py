"""
Fused decode attention for Gemma-4-style K=V global layers, storing ONLY v (512 values / token / KV head).

Model math (per KV head, head_dim D=512, partial RoPE p=0.25 -> 128 rotated dims = 64 pairs):
    v_j = RMSNorm(W_k x_j)                    (no learned scale)        <- the ONLY thing in the KV cache
    k_j = RoPE(w ⊙ v_j, pos_j)                (rotates 64 pairs (a_i, b_i); the other 384 dims pass through)
    o   = softmax(q · k_j * scale) @ v_j

The rotated pairs live in two contiguous 64-wide blocks of the head:
    block A = dims [0, 64)        block B = dims [ROT_B, ROT_B + 64)
    (ROT_B = 256 for HF "proportional" p-RoPE used by Gemma 4 global layers; 64 for GPT-NeoX-style partial RoPE)
Pair i is (A_i, B_i), so in two [BLOCK_N, 64] tiles the partners sit at the SAME register position:
the rotation is purely element-wise, no permutation/shuffle is needed.

The logit is split into an unrotated part and a rotated part:
    q·k_j = (q ⊙ w ⊙ 1_U) · v_j                       (one K=512 dot on the raw v tile; rotated dims of q zeroed)
          + q_A · k_A  +  q_B · k_B                     (two K=64 dots)
    k_A = (w_A⊙v_A) cos - (w_B⊙v_B) sin,   k_B = (w_B⊙v_B) cos + (w_A⊙v_A) sin
cos/sin for the 16-64 tokens of a tile come from the angle-addition formula:
    angle(n0 + t) = angle(n0) + angle(t)   ->  64 sin + 64 cos per TILE (not per token) + 4 FMAs per element.
The same raw v tile then feeds P @ V.

Cache layout (vLLM-style paged): cache[num_pages, PAGE_SIZE, H_kv, D], block_table[B, max_pages].
"""
import functools
import math
import torch
import triton
import triton.language as tl

LAYOUT_HALF_SPLIT = 0   # pairs (i, i + D/2), i < n_pairs  -> HF "proportional" p-RoPE (Gemma 4 global)
LAYOUT_LEADING = 1      # pairs (i, i + R/2) inside the first R dims (GPT-NeoX partial_rotary_factor)


@triton.jit
def _kv_shared_decode_split_kernel(
    Q,                            # [B, Hq, D]  decode query, already RoPE'd at the query position
    W,                            # [D]         k-norm weight (effective multiplier)
    Cache,                        # [P, PAGE, Hkv, D] (v only) or [P, PAGE, Hkv, 2*N_PAIRS + D] (k_A|k_B|v)
    BlockTable,                   # [B, max_pages] int32
    SeqLens,                      # [B] int32
    PosOffset,                    # [B] int32: RoPE position of cache slot 0
    InvFreq,                      # [N_PAIRS] fp32
    PartAcc, PartM, PartL,        # [B, Hq, NSPLIT, D], [B, Hq, NSPLIT], [B, Hq, NSPLIT]  fp32
    qk_scale,                     # sm_scale * log2(e)
    tokens_per_split,             # runtime, multiple of BLOCK_N
    s_qb, s_qh,
    s_cp, s_cs, s_ch,
    s_bt,
    s_ab, s_ah, s_as,
    s_mb, s_mh,
    H_KV: tl.constexpr, G: tl.constexpr, G_PAD: tl.constexpr,
    D: tl.constexpr, N_PAIRS: tl.constexpr, ROT_B: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
    KR_STORED: tl.constexpr,      # False: 512-value cache, rebuild k_R.  True: 640-value cache, load k_R.
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // H_KV
    kvh = pid_bh % H_KV

    seq_len = tl.load(SeqLens + b)
    pos_off = tl.load(PosOffset + b)
    start = pid_s * tokens_per_split
    end = tl.minimum(start + tokens_per_split, seq_len)

    # ---- once per program: query prep for the G query heads sharing this KV head (GQA) ----------------
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, N_PAIRS)
    qh = kvh * G + offs_g
    q_row = Q + b * s_qb + qh[:, None] * s_qh
    w = tl.load(W + offs_d).to(tl.float32)
    q = tl.load(q_row + offs_d[None, :], mask=mask_g[:, None], other=0.0).to(tl.float32)
    is_rot = (offs_d < N_PAIRS) | ((offs_d >= ROT_B) & (offs_d < ROT_B + N_PAIRS))
    dtype = Cache.dtype.element_ty
    q_u = tl.where(is_rot[None, :], 0.0, q * w[None, :]).to(dtype)                    # [G_PAD, D]
    q_a = tl.load(q_row + offs_r[None, :], mask=mask_g[:, None], other=0.0).to(dtype)  # [G_PAD, 64]
    q_b = tl.load(q_row + ROT_B + offs_r[None, :], mask=mask_g[:, None], other=0.0).to(dtype)
    w_a = tl.load(W + offs_r).to(tl.float32)
    w_b = tl.load(W + ROT_B + offs_r).to(tl.float32)
    inv_freq = tl.load(InvFreq + offs_r)
    # in-tile rotation table: angle(t) for t = 0..BLOCK_N-1
    t_ang = tl.arange(0, BLOCK_N).to(tl.float32)[:, None] * inv_freq[None, :]          # [BLOCK_N, 64]
    cos_t = tl.cos(t_ang)
    sin_t = tl.sin(t_ang)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)

    for n0 in range(start, end, BLOCK_N):
        tok = n0 + offs_n
        mask_n = tok < end
        # a tile never crosses a page (PAGE % BLOCK_N == 0, n0 % BLOCK_N == 0) -> one scalar lookup
        page = tl.load(BlockTable + b * s_bt + n0 // PAGE).to(tl.int64)
        row = Cache + page * s_cp + (tok % PAGE)[:, None] * s_cs + kvh * s_ch

        if KR_STORED:
            # 640-value baseline (arXiv:2611.23035 layout): k_R was rotated at write time and stored
            # in front of v.  128 extra HBM values per token, no math.
            v = tl.load(row + 2 * N_PAIRS + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            k_a = tl.load(row + offs_r[None, :], mask=mask_n[:, None], other=0.0)
            k_b = tl.load(row + N_PAIRS + offs_r[None, :], mask=mask_n[:, None], other=0.0)
        else:
            # (1) the only HBM traffic for this tile: 512 values per token.  The two 64-wide rotary
            #     blocks are re-read from the same, just-fetched cache lines (L2 hits, no extra HBM bytes).
            v = tl.load(row + offs_d[None, :], mask=mask_n[:, None], other=0.0)             # [BN, 512]
            v_a = tl.load(row + offs_r[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
            v_b = tl.load(row + ROT_B + offs_r[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

            # (2) rebuild the 128 rotary key dims in registers.  cos/sin via angle addition.
            base = (n0 + pos_off).to(tl.float32) * inv_freq                                 # [64]
            # reduce to [-pi, pi] (Cody-Waite, 2pi = C1 + C2 with C1 exact in few bits) so sin/cos
            # never take libdevice's slow Payne-Hanek path for |angle| > ~1e5 (positions > ~100K).
            kq = tl.floor(base * 0.15915494309189535 + 0.5)                                # round(base/2pi)
            base = tl.fma(kq, -6.28125, base)
            base = tl.fma(kq, -0.0019353071795864769, base)
            cb = tl.cos(base)[None, :]
            sb = tl.sin(base)[None, :]
            c = cb * cos_t - sb * sin_t
            s = sb * cos_t + cb * sin_t
            x_a = v_a * w_a[None, :]
            x_b = v_b * w_b[None, :]
            k_a = (x_a * c - x_b * s).to(dtype)
            k_b = (x_b * c + x_a * s).to(dtype)

        # (3) fused logits: unrotated part on the raw tile + rotated part on the rebuilt key blocks
        qk = tl.dot(q_u, tl.trans(v))
        qk = tl.dot(q_a, tl.trans(k_a), qk)
        qk = tl.dot(q_b, tl.trans(k_b), qk)
        qk = qk * qk_scale
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        # online softmax
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        # (4) value accumulation re-uses the same v tile
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(dtype), v, acc)
        m_i = m_new

    a_off = b * s_ab + qh[:, None] * s_ah + pid_s * s_as + offs_d[None, :]
    tl.store(PartAcc + a_off, acc, mask=mask_g[:, None])
    ml_off = b * s_mb + qh * s_mh + pid_s
    tl.store(PartM + ml_off, m_i, mask=mask_g)
    tl.store(PartL + ml_off, l_i, mask=mask_g)


@triton.jit
def _combine_splits_kernel(
    PartAcc, PartM, PartL, Out,
    s_ab, s_ah, s_as, s_mb, s_mh, s_ob, s_oh,
    H_Q: tl.constexpr, NSPLIT: tl.constexpr, NSPLIT_PAD: tl.constexpr, D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_Q
    h = pid % H_Q
    offs_s = tl.arange(0, NSPLIT_PAD)
    mask_s = offs_s < NSPLIT
    m = tl.load(PartM + b * s_mb + h * s_mh + offs_s, mask=mask_s, other=float("-inf"))
    l = tl.load(PartL + b * s_mb + h * s_mh + offs_s, mask=mask_s, other=0.0)
    m_max = tl.max(m, 0)
    w = tl.where(m > float("-inf"), tl.exp2(m - m_max), 0.0)      # empty splits contribute 0
    offs_d = tl.arange(0, D)
    acc = tl.load(PartAcc + b * s_ab + h * s_ah + offs_s[:, None] * s_as + offs_d[None, :],
                  mask=mask_s[:, None], other=0.0)
    o = tl.sum(acc * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(Out + b * s_ob + h * s_oh + offs_d, o.to(Out.dtype.element_ty))


# ----------------------------------------------------------------------------------------------------
def rope_pairs(D, n_pairs, layout):
    """(first, partner) index tensors of the rotated pairs, matching HF rotate_half convention."""
    i = torch.arange(n_pairs)
    return i, i + _rot_b(D, n_pairs, layout)


def _rot_b(D, n_pairs, layout):
    return D // 2 if layout == LAYOUT_HALF_SPLIT else n_pairs


@functools.lru_cache(maxsize=None)
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def kv_shared_decode(q, w, v_cache, block_table, seq_lens, inv_freq, **kw):
    """
    512-value path: the cache holds ONLY v.
    q:           [B, Hq, D]   decode query (already RoPE'd at its own position, q-norm applied)
    w:           [D]          the k-norm weight (effective multiplier, e.g. 1+weight if that convention)
    v_cache:     [num_pages, PAGE, Hkv, D]
    block_table: [B, max_pages] int32;  seq_lens: [B] int32;  inv_freq: [n_pairs] fp32
    keyword args: max_seq_len (python int, avoids a GPU->CPU sync), pos_offset, sm_scale, layout,
                  block_n, tokens_per_split, num_warps, num_stages
    returns      [B, Hq, D]
    """
    return _decode(q, w, v_cache, block_table, seq_lens, inv_freq, kr_stored=False, **kw)


def kv_kr640_decode(q, w, kv_cache, block_table, seq_lens, inv_freq, **kw):
    """
    640-value baseline (the arXiv:2611.23035 layout), same kernel design, for a like-for-like comparison.
    kv_cache: [num_pages, PAGE, Hkv, 2*n_pairs + D] = [k_A (64) | k_B (64) | v (512)] per token, where
    k_A/k_B are the rotated key dims stored at write time (see build_kr640_cache). Other args as above.
    """
    return _decode(q, w, kv_cache, block_table, seq_lens, inv_freq, kr_stored=True, **kw)


def build_kr640_cache(v_cache, w, block_table, seq_lens, inv_freq, pos_offset=None,
                      layout=LAYOUT_HALF_SPLIT):
    """Convert a 512-value v cache into the 640-value [k_A | k_B | v] cache (what a model would write)."""
    P, PAGE, Hkv, D = v_cache.shape
    n_pairs = inv_freq.numel()
    rot_b = _rot_b(D, n_pairs, layout)
    B, max_pages = block_table.shape
    if pos_offset is None:
        pos_offset = torch.zeros(B, dtype=torch.int32, device=v_cache.device)
    # position of every physical slot (slots no sequence uses get position 0)
    pos = torch.zeros(P, PAGE, dtype=torch.float32, device=v_cache.device)
    slot = torch.arange(max_pages * PAGE, device=v_cache.device)
    for bi in range(B):
        L = int(seq_lens[bi])
        tok = slot[:L]
        pos[block_table[bi, tok // PAGE].long(), tok % PAGE] = (tok + int(pos_offset[bi])).float()
    ang = pos[:, :, None, None] * inv_freq.float().to(v_cache.device)          # [P, PAGE, 1, n_pairs]
    c, s = torch.cos(ang), torch.sin(ang)
    x_a = v_cache[..., :n_pairs].float() * w[:n_pairs].float()
    x_b = v_cache[..., rot_b:rot_b + n_pairs].float() * w[rot_b:rot_b + n_pairs].float()
    k_a = x_a * c - x_b * s
    k_b = x_b * c + x_a * s
    return torch.cat([k_a.to(v_cache.dtype), k_b.to(v_cache.dtype), v_cache], dim=-1).contiguous()


def _decode(q, w, cache, block_table, seq_lens, inv_freq, *, kr_stored, max_seq_len=None,
            pos_offset=None, sm_scale=None, layout=LAYOUT_HALF_SPLIT, block_n=16,
            tokens_per_split=None, num_warps=8, num_stages=3):
    B, Hq, D = q.shape
    _, PAGE, Hkv, Dc = cache.shape
    n_pairs = inv_freq.numel()
    assert Dc == (D + 2 * n_pairs if kr_stored else D) and Hq % Hkv == 0
    rot_b = _rot_b(D, n_pairs, layout)
    assert rot_b + n_pairs <= D and rot_b >= n_pairs
    assert PAGE % block_n == 0
    G = Hq // Hkv
    G_PAD = max(16, triton.next_power_of_2(G))          # tl.dot needs M >= 16
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    if pos_offset is None:
        pos_offset = torch.zeros(B, dtype=torch.int32, device=q.device)
    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item())        # GPU->CPU sync; pass max_seq_len to avoid
    max_seq_len = max(1, max_seq_len)

    if tokens_per_split is None:
        # enough programs to fill the GPU ~2x, but >=256 tokens per split so the partial results
        # (fp32 [G, D] per split) stay small next to the cache bytes read.
        sms = _num_sms(q.device.index or 0) if q.is_cuda else 128
        want_splits = triton.cdiv(2 * sms, B * Hkv)
        tokens_per_split = max(256, triton.cdiv(max_seq_len, want_splits))
    tokens_per_split = triton.cdiv(tokens_per_split, block_n) * block_n
    nsplit = triton.cdiv(max_seq_len, tokens_per_split)

    part_acc = torch.empty(B, Hq, nsplit, D, dtype=torch.float32, device=q.device)
    part_m = torch.empty(B, Hq, nsplit, dtype=torch.float32, device=q.device)
    part_l = torch.empty(B, Hq, nsplit, dtype=torch.float32, device=q.device)

    _kv_shared_decode_split_kernel[(B * Hkv, nsplit)](
        q, w, cache, block_table, seq_lens, pos_offset, inv_freq,
        part_acc, part_m, part_l,
        sm_scale * 1.4426950408889634, tokens_per_split,
        q.stride(0), q.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2),
        block_table.stride(0),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        H_KV=Hkv, G=G, G_PAD=G_PAD, D=D, N_PAIRS=n_pairs, ROT_B=rot_b,
        PAGE=PAGE, BLOCK_N=block_n, KR_STORED=kr_stored,
        num_warps=num_warps, num_stages=num_stages,
    )
    out = torch.empty_like(q)
    _combine_splits_kernel[(B * Hq,)](
        part_acc, part_m, part_l, out,
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1), out.stride(0), out.stride(1),
        H_Q=Hq, NSPLIT=nsplit, NSPLIT_PAD=triton.next_power_of_2(nsplit), D=D,
        num_warps=4,
    )
    return out

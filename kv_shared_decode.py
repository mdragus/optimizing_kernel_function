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

from reference import RopeLayout, partner_offset

LOG2E = 1.4426950408889634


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
            # 640-value baseline (the Gemma 4 report's 37.5% layout): k_R was rotated at write time and stored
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
            # angle = pos * inv_freq, kept exact: pos (< 2^24) and inv_freq are fp32, so the product is
            # base + err exactly, with err recovered by one fma. (A plain fp32 product is off by up to
            # ~0.008 rad at pos ~ 2e5, which a sharp softmax with Gemma 4's scale 1.0 can see.)
            posf = (n0 + pos_off).to(tl.float32)
            base = posf * inv_freq                                                          # [64]
            err = tl.fma(posf, inv_freq, -base)
            # reduce to [-pi, pi] (Cody-Waite: 2pi = C1 + C2, C1 has 8 significant bits so kq * C1 is exact
            # for kq < 2^16, i.e. angles up to ~4e5 rad) so sin/cos never take libdevice's slow path.
            kq = tl.floor(base * 0.15915494309189535 + 0.5)                                # round(base/2pi)
            base = tl.fma(kq, -6.28125, base)
            base = tl.fma(kq, -0.0019353071795864769, base) + err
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
    nsplit,                       # runtime: changes with max_seq_len, so it must not trigger recompiles
    s_ab, s_ah, s_as, s_mb, s_mh, s_ob, s_oh,
    H_Q: tl.constexpr, D: tl.constexpr, SPLIT_BLOCK: tl.constexpr,
):
    """out[b, h] = sum_s exp2(m_s - m_max) acc_s / sum_s exp2(m_s - m_max) l_s, over the splits s."""
    pid = tl.program_id(0)
    b = pid // H_Q
    h = pid % H_Q
    ml = b * s_mb + h * s_mh
    offs = tl.arange(0, SPLIT_BLOCK)
    offs_d = tl.arange(0, D)
    # pass 1: global running max over the splits
    m_max = float("-inf")
    for s0 in range(0, nsplit, SPLIT_BLOCK):
        m = tl.load(PartM + ml + s0 + offs, mask=s0 + offs < nsplit, other=float("-inf"))
        m_max = tl.maximum(m_max, tl.max(m, 0))
    m_max = tl.where(m_max > float("-inf"), m_max, 0.0)        # all splits empty (seq_len 0): avoid -inf - -inf
    # pass 2: rescale and sum. Empty splits (m = -inf, l = 0) contribute nothing.
    acc = tl.zeros([D], tl.float32)
    l_sum = 0.0
    for s0 in range(0, nsplit, SPLIT_BLOCK):
        mask = s0 + offs < nsplit
        m = tl.load(PartM + ml + s0 + offs, mask=mask, other=float("-inf"))
        l = tl.load(PartL + ml + s0 + offs, mask=mask, other=0.0)
        wgt = tl.where(m > float("-inf"), tl.exp2(m - m_max), 0.0)
        a = tl.load(PartAcc + b * s_ab + h * s_ah + (s0 + offs)[:, None] * s_as + offs_d[None, :],
                    mask=mask[:, None], other=0.0)
        acc += tl.sum(a * wgt[:, None], 0)
        l_sum += tl.sum(l * wgt, 0)
    # l_sum == 0 only for an empty sequence (seq_len 0): output zeros instead of NaN
    o = acc / tl.where(l_sum > 0.0, l_sum, 1.0)
    tl.store(Out + b * s_ob + h * s_oh + offs_d, o.to(Out.dtype.element_ty))


# ----------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def kv_shared_decode(q, w, v_cache, block_table, seq_lens, inv_freq, *, sm_scale, **kw):
    """
    Decode attention with a 512-value cache that holds ONLY v; the rotary key dims are rebuilt in registers.

    q:           [B, Hq, D]  fp16/bf16, last dim contiguous. Decode query, q-norm applied, RoPE'd at its own position.
    w:           [D]         the k-norm weight as a plain multiplier (k = RoPE(w * v)).
    v_cache:     [num_pages, PAGE, Hkv, D], same dtype as q, last dim contiguous.
    block_table: [B, max_pages] int32;  seq_lens: [B] int32 (>= 1);  inv_freq: [n_pairs] fp32 (> 0).
    sm_scale:    required, no default: Gemma 4 uses 1.0, not 1/sqrt(D). A wrong scale gives plausible but wrong output.
    keyword-only options:
      max_seq_len    python int >= max(seq_lens). Pass it to avoid a GPU->CPU sync; it is NOT checked against seq_lens.
      pos_offset     [B] int32, RoPE position of cache slot 0 (default 0).
      layout         RopeLayout (default HALF_SPLIT, Gemma 4).
      block_n, tokens_per_split, num_warps, num_stages   tuning (defaults tuned on an RTX 4090).
    returns      [B, Hq, D] in q's dtype.
    """
    return _decode(q, w, v_cache, block_table, seq_lens, inv_freq, kr_stored=False, sm_scale=sm_scale, **kw)


def kv_kr640_decode(q, w, kv_cache, block_table, seq_lens, inv_freq, *, sm_scale, **kw):
    """
    Same kernel on the 640-value layout, for a like-for-like comparison: kv_cache is
    [num_pages, PAGE, Hkv, 2*n_pairs + D] = [k_A | k_B | v] per token, with the rotated key dims stored at write
    time (see reference.build_kr640_cache). Other arguments as in kv_shared_decode.
    """
    return _decode(q, w, kv_cache, block_table, seq_lens, inv_freq, kr_stored=True, sm_scale=sm_scale, **kw)


def _check_inputs(q, w, cache, block_table, seq_lens, inv_freq, pos_offset, sm_scale, kr_stored, layout,
                  block_n, max_seq_len):
    """Cheap checks only (no GPU->CPU sync). Raises ValueError with the offending argument named."""
    def need(cond, msg):
        if not cond:
            raise ValueError(msg)

    need(q.dim() == 3, f"q must be [B, Hq, D], got shape {tuple(q.shape)}")
    need(cache.dim() == 4, f"cache must be [num_pages, PAGE, Hkv, width], got shape {tuple(cache.shape)}")
    B, Hq, D = q.shape
    _, PAGE, Hkv, width = cache.shape
    n_pairs = inv_freq.numel()
    need(q.dtype in (torch.float16, torch.bfloat16), f"q must be fp16/bf16, got {q.dtype}")
    need(cache.dtype == q.dtype, f"cache dtype {cache.dtype} must match q dtype {q.dtype}")
    need(w.dim() == 1 and w.numel() == D, f"w must be [{D}], got shape {tuple(w.shape)}")
    need(inv_freq.dim() == 1 and inv_freq.dtype == torch.float32, "inv_freq must be a 1-D fp32 tensor")
    need(block_table.dim() == 2 and block_table.shape[0] == B and block_table.dtype == torch.int32,
         f"block_table must be [{B}, max_pages] int32, got {tuple(block_table.shape)} {block_table.dtype}")
    need(seq_lens.dim() == 1 and seq_lens.shape[0] == B and seq_lens.dtype == torch.int32,
         f"seq_lens must be [{B}] int32, got {tuple(seq_lens.shape)} {seq_lens.dtype}")
    need(pos_offset.dim() == 1 and pos_offset.shape[0] == B and pos_offset.dtype == torch.int32,
         f"pos_offset must be [{B}] int32, got {tuple(pos_offset.shape)} {pos_offset.dtype}")
    # the kernel indexes the last dimension as contiguous
    for name, t in (("q", q), ("w", w), ("cache", cache), ("inv_freq", inv_freq)):
        need(t.stride(-1) == 1, f"{name} must be contiguous in its last dimension (stride {t.stride(-1)})")
    for name, t in (("w", w), ("cache", cache), ("block_table", block_table), ("seq_lens", seq_lens),
                    ("inv_freq", inv_freq), ("pos_offset", pos_offset)):
        need(t.device == q.device, f"{name} is on {t.device}, q is on {q.device}")
    need(Hq % Hkv == 0, f"query heads ({Hq}) must be a multiple of KV heads ({Hkv})")
    need(width == (D + 2 * n_pairs if kr_stored else D),
         f"cache width {width} != {'D + 2*n_pairs' if kr_stored else 'D'} ({D}, n_pairs={n_pairs})")
    need(D & (D - 1) == 0 and n_pairs & (n_pairs - 1) == 0, "D and n_pairs must be powers of two")
    off = partner_offset(D, n_pairs, layout)
    need(n_pairs <= off and off + n_pairs <= D, f"rotary pairs don't fit: n_pairs={n_pairs}, D={D}, {layout!r}")
    need(PAGE % block_n == 0, f"page size {PAGE} must be a multiple of block_n {block_n}")
    need(isinstance(sm_scale, (int, float)) and math.isfinite(sm_scale) and sm_scale > 0,
         f"sm_scale must be a positive finite number, got {sm_scale!r}")
    if max_seq_len is not None:
        need(block_table.shape[1] * PAGE >= max_seq_len,
             f"block_table holds {block_table.shape[1] * PAGE} tokens < max_seq_len {max_seq_len}")


def _decode(q, w, cache, block_table, seq_lens, inv_freq, *, kr_stored, sm_scale, max_seq_len=None,
            pos_offset=None, layout=RopeLayout.HALF_SPLIT, block_n=16, tokens_per_split=None,
            num_warps=8, num_stages=3):
    B, Hq, D = q.shape
    if pos_offset is None:
        pos_offset = torch.zeros(B, dtype=torch.int32, device=q.device)
    layout = RopeLayout(layout)
    _check_inputs(q, w, cache, block_table, seq_lens, inv_freq, pos_offset, sm_scale, kr_stored, layout,
                  block_n, max_seq_len)
    _, PAGE, Hkv, _ = cache.shape
    n_pairs = inv_freq.numel()
    G = Hq // Hkv
    G_PAD = max(16, triton.next_power_of_2(G))          # tl.dot needs M >= 16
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
        sm_scale * LOG2E, tokens_per_split,
        q.stride(0), q.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2),
        block_table.stride(0),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        H_KV=Hkv, G=G, G_PAD=G_PAD, D=D, N_PAIRS=n_pairs, ROT_B=partner_offset(D, n_pairs, layout),
        PAGE=PAGE, BLOCK_N=block_n, KR_STORED=kr_stored,
        num_warps=num_warps, num_stages=num_stages,
    )
    out = torch.empty_like(q)
    _combine_splits_kernel[(B * Hq,)](
        part_acc, part_m, part_l, out, nsplit,
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1), out.stride(0), out.stride(1),
        H_Q=Hq, D=D, SPLIT_BLOCK=16,
        num_warps=4,
    )
    return out

"""
Fused decode attention for Gemma-4-style K=V global layers, storing ONLY v (512 values / token / KV head).

Model math (per KV head, head_dim D=512, partial RoPE p=0.25 -> 128 rotated dims = 64 pairs):
    v_j = RMSNorm(W_k x_j)                    (no learned scale)        <- the ONLY thing in the KV cache
    k_j = RoPE(w ⊙ v_j, pos_j)                (rotates 64 pairs, the other 384 dims pass through)
    o   = softmax(q · k_j * scale) @ v_j

Key trick used here ("move the permutation to the query"):
    RoPE(x)_d = x_d * C_jd + rot_half(x)_d * S_jd      with C=1, S=0 on unrotated dims.
    rot_half is a signed permutation P, so  q·(P x ⊙ S) = (Pᵀq)·(x ⊙ S).
    Hence, with x = w ⊙ v:
        q·k_j = (q⊙w) · (C_j ⊙ v_j)  +  (q̂⊙w) · (S_j ⊙ v_j),     q̂ = Pᵀ q
    q⊙w and q̂⊙w are computed ONCE per decode step (per query head).  Inside the loop over cached
    tokens the kernel only does element-wise multiplies by cos/sin (broadcast, no register shuffles),
    then two tensor-core dots, then reuses the very same v tile for P@V.

Cache layout (vLLM-style paged): cache[num_pages, PAGE_SIZE, H_kv, D], block_table[B, max_pages].
"""
import math
import torch
import triton
import triton.language as tl

LAYOUT_HALF_SPLIT = 0   # pairs (i, i + D/2), i < n_pairs  -> HF "proportional" p-RoPE (Gemma 4 global)
LAYOUT_LEADING = 1      # pairs (i, i + R/2) inside the first R dims (GPT-NeoX partial_rotary_factor)


@triton.jit
def _kv_shared_decode_split_kernel(
    QW, QHW,                      # [B, Hq, D]  q⊙w and q̂⊙w  (fp16/bf16)
    Cache,                        # [P, PAGE, Hkv, D]  holds only v
    BlockTable,                   # [B, max_pages] int32
    SeqLens,                      # [B] int32
    PosOffset,                    # [B] int32: RoPE position of cache slot 0 (0 unless left-padded etc.)
    InvFreq,                      # [N_PAIRS] fp32
    PartAcc, PartM, PartL,        # [B, Hq, NSPLIT, D], [B, Hq, NSPLIT], [B, Hq, NSPLIT]  fp32
    qk_scale,                     # sm_scale * log2(e)
    s_qb, s_qh,
    s_cp, s_cs, s_ch,
    s_bt,
    s_ab, s_ah, s_as,
    s_mb, s_mh,
    H_KV: tl.constexpr, G: tl.constexpr, G_PAD: tl.constexpr,
    D: tl.constexpr, N_PAIRS: tl.constexpr, LAYOUT: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, TOKENS_PER_SPLIT: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // H_KV
    kvh = pid_bh % H_KV

    seq_len = tl.load(SeqLens + b)
    pos_off = tl.load(PosOffset + b)
    start = pid_s * TOKENS_PER_SPLIT
    end = tl.minimum(start + TOKENS_PER_SPLIT, seq_len)

    # ---- per-step query prep (all G query heads that share this KV head: GQA => v read once for all) --
    offs_g = tl.arange(0, G_PAD)
    mask_g = offs_g < G
    offs_d = tl.arange(0, D)
    qh = kvh * G + offs_g
    q_off = b * s_qb + qh[:, None] * s_qh + offs_d[None, :]
    qw = tl.load(QW + q_off, mask=mask_g[:, None], other=0.0)       # [G_PAD, D]
    qhw = tl.load(QHW + q_off, mask=mask_g[:, None], other=0.0)     # [G_PAD, D]

    # ---- which 64-wide chunks of the 512-dim vector are rotary (compile-time pattern) ----------------
    N_CHUNK: tl.constexpr = D // N_PAIRS
    chunk = tl.arange(0, N_CHUNK)
    if LAYOUT == 0:
        is_rot = (chunk % (N_CHUNK // 2)) == 0          # chunks 0 and N_CHUNK/2
    else:
        is_rot = chunk < 2                              # chunks 0 and 1
    is_rot3 = is_rot[None, :, None]                     # [1, N_CHUNK, 1]
    inv_freq = tl.load(InvFreq + tl.arange(0, N_PAIRS))  # [N_PAIRS]

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)

    for n0 in range(start, end, BLOCK_N):
        tok = n0 + offs_n
        mask_n = tok < end
        # tile never crosses a page (PAGE % BLOCK_N == 0, n0 % BLOCK_N == 0) -> one scalar lookup
        page = tl.load(BlockTable + b * s_bt + n0 // PAGE).to(tl.int64)
        slot = tok % PAGE
        v_ptr = Cache + page * s_cp + slot[:, None] * s_cs + kvh * s_ch + offs_d[None, :]

        # (1) the ONLY HBM read for this tile: 512 values per token
        v = tl.load(v_ptr, mask=mask_n[:, None], other=0.0)          # [BLOCK_N, D]

        # (2) key reconstruction in registers: 64 sin + 64 cos per token, broadcast over the chunk axis
        pos = (tok + pos_off).to(tl.float32)
        ang = pos[:, None] * inv_freq[None, :]                        # [BLOCK_N, N_PAIRS]
        cos3 = tl.where(is_rot3, tl.cos(ang)[:, None, :], 1.0)       # [BLOCK_N, N_CHUNK, N_PAIRS]
        sin3 = tl.where(is_rot3, tl.sin(ang)[:, None, :], 0.0)
        v3 = tl.reshape(v.to(tl.float32), [BLOCK_N, N_CHUNK, N_PAIRS])
        kc = tl.reshape(v3 * cos3, [BLOCK_N, D]).to(v.dtype)
        ks = tl.reshape(v3 * sin3, [BLOCK_N, D]).to(v.dtype)

        # (3) fused logits: (q⊙w)·(C⊙v) + (q̂⊙w)·(S⊙v)  ==  q · RoPE(w⊙v, pos_j)
        s = tl.dot(qw, tl.trans(kc)) + tl.dot(qhw, tl.trans(ks))     # [G_PAD, BLOCK_N] fp32
        s = s * qk_scale
        s = tl.where(mask_n[None, :], s, float("-inf"))

        # online softmax
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        # (4) value accumulation re-uses the same v registers -- no second read
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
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
    off = D // 2 if layout == LAYOUT_HALF_SPLIT else n_pairs
    return i, i + off


def prepare_query(q, w, n_pairs, layout=LAYOUT_HALF_SPLIT):
    """Once per decode step. q: [B, Hq, D], already RoPE'd at the query position (as usual).
    Returns (q⊙w, q̂⊙w) where q̂ = rot_halfᵀ(q) on the rotated pairs and 0 elsewhere."""
    D = q.shape[-1]
    a, bb = rope_pairs(D, n_pairs, layout)
    a, bb = a.to(q.device), bb.to(q.device)
    qf, wf = q.float(), w.float()
    qhat = torch.zeros_like(qf)
    # rot_half(x)[a] = -x[b], rot_half(x)[b] = x[a]  =>  adjoint: q̂[a] = q[b], q̂[b] = -q[a]
    qhat[..., a] = qf[..., bb]
    qhat[..., bb] = -qf[..., a]
    return (qf * wf).to(q.dtype).contiguous(), (qhat * wf).to(q.dtype).contiguous()


def kv_shared_decode(q, w, v_cache, block_table, seq_lens, inv_freq, *, pos_offset=None,
                     sm_scale=None, layout=LAYOUT_HALF_SPLIT, block_n=16, tokens_per_split=512,
                     num_warps=8, num_stages=2):
    """
    q:           [B, Hq, D]   decode query (already RoPE'd at its own position, q-norm applied)
    w:           [D]          the k-norm weight (effective multiplier, e.g. 1+weight if that convention)
    v_cache:     [num_pages, PAGE, Hkv, D]   ONLY v is stored
    block_table: [B, max_pages] int32;  seq_lens: [B] int32;  inv_freq: [n_pairs] fp32
    returns      [B, Hq, D]
    """
    B, Hq, D = q.shape
    _, PAGE, Hkv, Dc = v_cache.shape
    assert Dc == D and Hq % Hkv == 0
    n_pairs = inv_freq.numel()
    assert D % n_pairs == 0 and (D // n_pairs) & (D // n_pairs - 1) == 0
    assert PAGE % block_n == 0 and tokens_per_split % block_n == 0
    G = Hq // Hkv
    G_PAD = max(16, triton.next_power_of_2(G))          # tl.dot needs M >= 16
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    if pos_offset is None:
        pos_offset = torch.zeros(B, dtype=torch.int32, device=q.device)

    qw, qhw = prepare_query(q, w, n_pairs, layout)
    max_len = int(seq_lens.max().item())
    nsplit = max(1, triton.cdiv(max_len, tokens_per_split))
    part_acc = torch.empty(B, Hq, nsplit, D, dtype=torch.float32, device=q.device)
    part_m = torch.empty(B, Hq, nsplit, dtype=torch.float32, device=q.device)
    part_l = torch.empty(B, Hq, nsplit, dtype=torch.float32, device=q.device)

    _kv_shared_decode_split_kernel[(B * Hkv, nsplit)](
        qw, qhw, v_cache, block_table, seq_lens, pos_offset, inv_freq.float().contiguous(),
        part_acc, part_m, part_l,
        sm_scale * 1.4426950408889634,
        qw.stride(0), qw.stride(1),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        H_KV=Hkv, G=G, G_PAD=G_PAD, D=D, N_PAIRS=n_pairs, LAYOUT=layout,
        PAGE=PAGE, BLOCK_N=block_n, TOKENS_PER_SPLIT=tokens_per_split,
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

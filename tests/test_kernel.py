"""Kernel output vs the plain-PyTorch reference (reference.attention_reference), for both cache layouts."""
import math

import pytest
import torch

from conftest import DEVICE, bf16_needs_gpu, gpu_only, needs_exact_fma
from kv_shared_decode import kv_kr640_decode, kv_shared_decode, _combine_splits_kernel
from reference import RopeLayout, attention_reference, build_kr640_cache

D, N_PAIRS, THETA = 512, 64, 1_000_000.0
# Tolerances, fp16, Gemma 4's sm_scale = 1.0. The kernel feeds q*w and the keys to fp16 tensor cores; with scale 1.0
# a logit is a sum of 512 products, so rounding gives max errors of ~1e-2 (measured worst 1.5e-2, mean 8.6e-4).
# Both cache layouts show identical errors, so this is rounding, not key reconstruction. Real bugs are >= ~2
# (RoPE positions off by one: 1.9 to 5.2), so these limits keep >3x headroom and stay ~40x below a bug.
MAX_TOL = 5e-2
MEAN_TOL = 3e-3


def assert_close(out, ref):
    d = (out - ref).abs()
    assert d.max().item() < MAX_TOL, f"max abs error {d.max().item():.3e} >= {MAX_TOL}"
    assert d.mean().item() < MEAN_TOL, f"mean abs error {d.mean().item():.3e} >= {MEAN_TOL}"


def inv_freq_for(layout):
    # HF "proportional" RoPE (Gemma 4 global) uses exponents over the full head_dim
    span = D if layout == RopeLayout.HALF_SPLIT else 2 * N_PAIRS
    return 1.0 / THETA ** (torch.arange(N_PAIRS).float() * 2 / span)


def make_case(B, Hq, Hkv, seq_lens, layout, dtype, page=32, seed=0, pos_base=0):
    g = torch.Generator().manual_seed(seed)
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    max_pages = math.ceil(max(seq_lens) / page)
    n_pages = B * max_pages + 3
    c = dict(
        q=rms(torch.randn(B, Hq, D, generator=g)).to(dtype),       # like Gemma's q_norm output (RMS ~ 1)
        w=(1.0 + 0.5 * torch.randn(D, generator=g)).to(dtype),
        v_cache=rms(torch.randn(n_pages, page, Hkv, D, generator=g)).to(dtype),
        # shuffled physical pages exercise the block table
        block_table=torch.randperm(n_pages, generator=g)[: B * max_pages].view(B, max_pages).int(),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        inv_freq=inv_freq_for(layout),
        pos_offset=torch.randint(0, 5000, (B,), generator=g, dtype=torch.int32) + pos_base,
    )
    return {k: v.to(DEVICE) for k, v in c.items()}


def run_both(c, layout, sm_scale=1.0, **kw):
    args = (c["q"], c["w"])
    common = dict(pos_offset=c["pos_offset"], sm_scale=sm_scale, layout=layout, **kw)
    out512 = kv_shared_decode(*args, c["v_cache"], c["block_table"], c["seq_lens"], c["inv_freq"], **common)
    kv640 = build_kr640_cache(c["v_cache"], c["w"], c["block_table"], c["seq_lens"], c["inv_freq"],
                              c["pos_offset"], layout)
    out640 = kv_kr640_decode(*args, kv640, c["block_table"], c["seq_lens"], c["inv_freq"], **common)
    return out512.float(), out640.float()


def reference_of(c, layout, sm_scale=1.0, pos_shift=0):
    return attention_reference(c["q"], c["w"], c["v_cache"], c["block_table"], c["seq_lens"], c["inv_freq"],
                               c["pos_offset"] + pos_shift, sm_scale, layout)


CASES = [
    # id, (B, Hq, Hkv, seq_lens, layout), kernel kwargs, case kwargs
    ("gqa8_single", (1, 8, 1, [37], RopeLayout.HALF_SPLIT), dict(tokens_per_split=64), {}),
    ("ragged_batch", (2, 16, 2, [200, 65], RopeLayout.HALF_SPLIT), dict(tokens_per_split=64), {}),
    ("one_token_and_empty_splits", (3, 4, 4, [1, 130, 96], RopeLayout.HALF_SPLIT), dict(tokens_per_split=64), {}),
    ("leading_layout", (2, 8, 2, [150, 33], RopeLayout.LEADING), dict(tokens_per_split=64), {}),
    ("gemma12b_heads", (1, 16, 1, [300], RopeLayout.HALF_SPLIT), dict(tokens_per_split=64), {}),
    ("many_splits_combine_loop", (1, 32, 4, [1000], RopeLayout.HALF_SPLIT), dict(tokens_per_split=16),
     dict(page=64)),                                            # 63 splits > SPLIT_BLOCK (16)
    ("auto_split_no_sync", (2, 32, 4, [3000, 700], RopeLayout.HALF_SPLIT), dict(max_seq_len=3000),
     dict(page=64)),
    pytest.param("positions_200k", (1, 8, 1, [300], RopeLayout.HALF_SPLIT), dict(tokens_per_split=64),
                 dict(pos_base=200_000), marks=needs_exact_fma),    # exact, range-reduced RoPE angles
]


def _params(cases):
    for c in cases:
        if hasattr(c, "values"):                               # pytest.param(...): keep its marks
            yield pytest.param(*c.values[1:], id=c.values[0], marks=c.marks)
        else:
            yield pytest.param(*c[1:], id=c[0])


@pytest.mark.parametrize("shape,kw,case_kw", list(_params(CASES)))
def test_matches_reference_fp16(shape, kw, case_kw):
    B, Hq, Hkv, lens, layout = shape
    c = make_case(B, Hq, Hkv, lens, layout, torch.float16, **case_kw)
    out512, out640 = run_both(c, layout, block_n=16, **kw)
    ref = reference_of(c, layout)
    assert_close(out512, ref)
    assert_close(out640, ref)


@bf16_needs_gpu
def test_matches_reference_bf16():
    c = make_case(3, 4, 4, [1, 130, 96], RopeLayout.HALF_SPLIT, torch.bfloat16)
    out512, out640 = run_both(c, RopeLayout.HALF_SPLIT, tokens_per_split=64)
    ref = reference_of(c, RopeLayout.HALF_SPLIT)
    # bf16 keeps 8 mantissa bits vs fp16's 11: allow 8x the fp16 limits
    d512, d640 = (out512 - ref).abs(), (out640 - ref).abs()
    assert d512.max().item() < 8 * MAX_TOL and d512.mean().item() < 8 * MEAN_TOL
    assert d640.max().item() < 8 * MAX_TOL and d640.mean().item() < 8 * MEAN_TOL


@pytest.mark.parametrize("sm_scale", [1.0, 1.0 / math.sqrt(D)])
def test_sm_scale_is_honoured(sm_scale):
    c = make_case(1, 8, 1, [100], RopeLayout.HALF_SPLIT, torch.float16)
    out512, _ = run_both(c, RopeLayout.HALF_SPLIT, sm_scale=sm_scale, tokens_per_split=64)
    assert_close(out512, reference_of(c, RopeLayout.HALF_SPLIT, sm_scale))


def test_negative_control_detects_wrong_positions():
    """The test must be able to fail: RoPE positions off by one have to be caught."""
    c = make_case(1, 8, 1, [37], RopeLayout.HALF_SPLIT, torch.float16)
    out512, out640 = run_both(c, RopeLayout.HALF_SPLIT, tokens_per_split=64)
    wrong = reference_of(c, RopeLayout.HALF_SPLIT, pos_shift=1)
    assert (out512 - wrong).abs().max().item() > 20 * MAX_TOL
    assert (out640 - wrong).abs().max().item() > 20 * MAX_TOL


def test_empty_sequence_gives_zeros_not_nan():
    c = make_case(2, 8, 1, [50, 1], RopeLayout.HALF_SPLIT, torch.float16)
    c["seq_lens"] = torch.tensor([50, 0], dtype=torch.int32, device=DEVICE)
    out = kv_shared_decode(c["q"], c["w"], c["v_cache"], c["block_table"], c["seq_lens"], c["inv_freq"],
                           sm_scale=1.0, max_seq_len=50, tokens_per_split=64)
    assert torch.isfinite(out).all() and out[1].abs().max().item() == 0.0


@gpu_only
def test_combine_kernel_does_not_recompile_per_split_count():
    c = make_case(1, 8, 1, [2000], RopeLayout.HALF_SPLIT, torch.bfloat16, page=64)
    for L in (100, 700, 1300, 2000):                            # 1, 3, 6, 8 splits
        kv_shared_decode(c["q"], c["w"], c["v_cache"], c["block_table"], c["seq_lens"].clamp(max=L),
                         c["inv_freq"], sm_scale=1.0, max_seq_len=L, tokens_per_split=256)
    compiled = sum(len(v) for v in _combine_splits_kernel.device_caches.values()) \
        if hasattr(_combine_splits_kernel, "device_caches") else len(_combine_splits_kernel.cache)
    assert compiled == 1

"""Input validation: wrong inputs must fail loudly, never produce silently wrong attention."""
import pytest
import torch

from conftest import DEVICE
from kv_shared_decode import kv_shared_decode
from reference import RopeLayout


def good():
    B, Hq, Hkv, D, page = 1, 8, 1, 512, 32
    return dict(
        q=torch.randn(B, Hq, D, dtype=torch.float16),
        w=torch.ones(D, dtype=torch.float16),
        v_cache=torch.randn(4, page, Hkv, D, dtype=torch.float16),
        block_table=torch.arange(4, dtype=torch.int32)[None],
        seq_lens=torch.tensor([40], dtype=torch.int32),
        inv_freq=torch.rand(64) + 0.01,
    )


def call(args, **kw):
    a = {k: v.to(DEVICE) for k, v in args.items()}
    kw.setdefault("sm_scale", 1.0)
    return kv_shared_decode(a["q"], a["w"], a["v_cache"], a["block_table"], a["seq_lens"], a["inv_freq"], **kw)


def test_good_inputs_run():
    assert call(good(), max_seq_len=40).shape == (1, 8, 512)


def test_sm_scale_is_required():
    a = {k: v.to(DEVICE) for k, v in good().items()}
    with pytest.raises(TypeError):
        kv_shared_decode(a["q"], a["w"], a["v_cache"], a["block_table"], a["seq_lens"], a["inv_freq"])


@pytest.mark.parametrize("mutate,match", [
    (lambda a: a.update(q=a["q"].transpose(1, 2).contiguous().transpose(1, 2)), "contiguous in its last"),
    (lambda a: a.update(v_cache=torch.randn(4, 32, 1, 1024, dtype=torch.float16)[..., ::2]), "contiguous"),
    (lambda a: a.update(block_table=a["block_table"].long()), "block_table must be"),
    (lambda a: a.update(seq_lens=a["seq_lens"].long()), "seq_lens must be"),
    (lambda a: a.update(inv_freq=a["inv_freq"].half()), "inv_freq must be"),
    (lambda a: a.update(q=a["q"].float()), "fp16/bf16"),
    (lambda a: a.update(v_cache=a["v_cache"].bfloat16()), "must match q dtype"),
    (lambda a: a.update(w=a["w"][:256]), "w must be"),
    (lambda a: a.update(v_cache=torch.randn(4, 32, 3, 512, dtype=torch.float16)), "multiple of KV heads"),
    (lambda a: a.update(v_cache=a["v_cache"][..., :256].contiguous()), "cache width"),
], ids=["q_strided", "cache_strided", "block_table_int64", "seq_lens_int64", "inv_freq_fp16", "q_fp32",
        "dtype_mismatch", "w_wrong_size", "heads_not_divisible", "cache_wrong_width"])
def test_bad_inputs_raise(mutate, match):
    a = good()
    mutate(a)
    with pytest.raises(ValueError, match=match):
        call(a, max_seq_len=40)


@pytest.mark.parametrize("sm_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_sm_scale_raises(sm_scale):
    with pytest.raises(ValueError, match="sm_scale"):
        call(good(), sm_scale=sm_scale, max_seq_len=40)


def test_block_table_too_small_for_max_seq_len():
    with pytest.raises(ValueError, match="block_table holds"):
        call(good(), max_seq_len=10_000)


def test_layout_must_be_valid():
    with pytest.raises(ValueError):
        call(good(), layout=7, max_seq_len=40)


def test_page_must_be_multiple_of_block_n():
    with pytest.raises(ValueError, match="multiple of block_n"):
        call(good(), block_n=64, max_seq_len=40)                  # page size 32

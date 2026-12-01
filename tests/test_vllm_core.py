"""vllm_kv512.core against reference.py, imitating one vLLM step on a paged cache in vLLM's own layout
([blocks, kv_heads, block_size, C]): mixed decode requests and a prefill chunk with earlier context, padding slots
and a shuffled block table. No vLLM needed."""
import torch

from conftest import DEVICE
from reference import RopeLayout, keys_from_v
from vllm_kv512.core import PAD_SLOT_ID, as_token_major, attend, write_v

D, N_PAIRS = 512, 64
INV_FREQ = 1.0 / 1e6 ** (torch.arange(N_PAIRS).float() * 2 / D)


def naive_attention(q, v_hist, w, sm_scale, positions):
    """q: [Tq, Hq, D] at `positions`; v_hist: [L, Hkv, D] (positions 0..L-1). Exact fp32, one query at a time."""
    L, Hkv, _ = v_hist.shape
    G = q.shape[1] // Hkv
    k = keys_from_v(v_hist, w, torch.arange(L, device=v_hist.device)[:, None], INV_FREQ.to(v_hist.device),
                    RopeLayout.HALF_SPLIT)
    k, v = k.repeat_interleave(G, 1), v_hist.float().repeat_interleave(G, 1)
    out = []
    for i, p in enumerate(positions):
        s = torch.einsum("hd,lhd->hl", q[i].float(), k[: p + 1]) * sm_scale
        out.append(torch.einsum("hl,lhd->hd", s.softmax(-1), v[: p + 1]))
    return torch.stack(out)


def test_mixed_decode_and_prefill_step():
    g = torch.Generator().manual_seed(0)
    Hq, Hkv, block_size, n_blocks = 16, 1, 32, 24
    dt = torch.float16
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    kv_cache = torch.zeros(n_blocks, Hkv, block_size, D, dtype=dt)          # vLLM's logical page layout
    w = (1.0 + 0.3 * torch.randn(D, generator=g)).to(dt)
    # three requests: two decodes (context 70 and 33) and a prefill chunk of 20 tokens on top of 40 cached ones
    prior = [69, 32, 40]                     # tokens already in the cache before this step
    new = [1, 1, 20]                         # tokens this step
    blocks = torch.randperm(n_blocks, generator=g)
    block_table = torch.zeros(3, 4, dtype=torch.int32)
    for r in range(3):
        block_table[r] = blocks[4 * r: 4 * r + 4].int()
    v_all = [rms(torch.randn(prior[r] + new[r], Hkv, D, generator=g)).to(dt) for r in range(3)]

    def slots(r, toks):
        return torch.tensor([int(block_table[r, t // block_size]) * block_size + t % block_size for t in toks])

    for r in range(3):                                                    # earlier steps filled the cache
        write_v(kv_cache, v_all[r][: prior[r]], slots(r, range(prior[r])))
    # this step: new tokens of all requests, flattened, plus 3 padding tokens (slot -1)
    step_v = torch.cat([v_all[r][prior[r]:] for r in range(3)] + [torch.zeros(3, Hkv, D, dtype=dt)])
    step_slots = torch.cat([slots(r, range(prior[r], prior[r] + new[r])) for r in range(3)]
                           + [torch.full((3,), PAD_SLOT_ID)])
    write_v(kv_cache, step_v, step_slots)

    T = sum(new)
    query = rms(torch.randn(T + 3, Hq, D, generator=g)).to(dt)
    qsl = torch.tensor([0, 1, 2, 22], dtype=torch.int32)
    seq_lens = torch.tensor([p + n for p, n in zip(prior, new)], dtype=torch.int32)
    out = torch.full((T + 3, Hq, D), float("nan"), dtype=dt)
    to = lambda t: t.to(DEVICE)
    out = to(out)
    attend(to(query), to(kv_cache), to(qsl), to(seq_lens), to(block_table), int(seq_lens.max()), T,
           to(w), to(INV_FREQ), 1.0, out)
    out = out.cpu()

    # the cache holds exactly each request's v, in order
    cache = as_token_major(kv_cache)
    for r in range(3):
        got = torch.stack([cache[int(block_table[r, t // block_size]), t % block_size] for t in range(seq_lens[r])])
        assert torch.equal(got, v_all[r])
    # every real output row matches the naive reference (padding rows are not computed)
    starts = qsl.tolist()
    for r in range(3):
        s, e = starts[r], starts[r + 1]
        positions = list(range(prior[r], prior[r] + new[r]))
        ref = naive_attention(query[s:e], v_all[r], w, 1.0, positions)
        d = (out[s:e].float() - ref).abs()
        assert d.max().item() < 5e-2 and d.mean().item() < 3e-3, (r, d.max().item(), d.mean().item())
    assert torch.isnan(out[T:]).all()

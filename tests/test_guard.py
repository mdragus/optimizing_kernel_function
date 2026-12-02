"""The fail-closed guard. The real implementation checked against is Hugging Face's Gemma 4 (an engine
independent of our code); deliberately altered variants must be refused with a reason."""
import pytest
import torch

from reference import RopeLayout, apply_partial_rope, keys_from_v
from vllm_kv512.guard import Unsupported, allowlist, check_k_eq_v, check_keys, check_rope

G = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
D = 512


@pytest.fixture(scope="module")
def tiny():
    cfg = G.Gemma4TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, attention_k_eq_v=True, global_head_dim=512,
        num_global_key_value_heads=1, hidden_size_per_layer_input=0)
    torch.manual_seed(0)
    model = G.Gemma4ForCausalLM(cfg).eval()
    attn = next(m for m in model.modules() if isinstance(m, G.Gemma4TextAttention) and m.use_alternative_attention)
    with torch.no_grad():
        attn.k_norm.weight.normal_(1.0, 0.5)
    rot = next(m for m in model.modules() if isinstance(m, G.Gemma4TextRotaryEmbedding))
    return cfg, attn, rot


def hf_rope(rot):
    def apply(x, pos):                                       # x [T, D], pos [T]
        cos, sin = rot(x[None], pos[None], "full_attention")
        return G.apply_rotary_pos_emb(x[None, :, None, :], cos, sin, unsqueeze_dim=2)[0, :, 0, :]
    return apply


def inv_freq_of(rot):
    inv = rot.full_attention_inv_freq.float()
    return inv[: int((inv > 0).sum())]


# ---------------------------------------------------------------- layer 1
def test_allowlist_accepts_gemma4_k_eq_v(tiny):
    assert "Gemma 4" in allowlist(tiny[0])


@pytest.mark.parametrize("change", [
    dict(attention_k_eq_v=False),
    dict(model_type="gemma5_text"),
    dict(rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 1e6},
                          "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}),
])
def test_allowlist_refuses_other_configs(tiny, change):
    import copy
    cfg = copy.deepcopy(tiny[0])
    for k, v in change.items():
        object.__setattr__(cfg, k, v)
    with pytest.raises(Unsupported, match="not in the verified list"):
        allowlist(cfg)


# ---------------------------------------------------------------- layer 2: RoPE
def test_rope_accepts_the_real_gemma4_rope(tiny):
    rot = tiny[2]
    assert check_rope(hf_rope(rot), D, inv_freq_of(rot), "cpu", torch.float32) == RopeLayout.HALF_SPLIT


def test_rope_accepts_leading_layout():
    inv = 1.0 / 1e4 ** (torch.arange(64).float() / 64)
    rope = lambda x, p: apply_partial_rope(x, p, inv, RopeLayout.LEADING)
    assert check_rope(rope, D, inv, "cpu", torch.float32) == RopeLayout.LEADING


def _fake(inv, angle_fn=None, pair="half"):
    """A RoPE-like op with a twist; pairs (i, i+256) unless pair='interleaved' (GPT-J style (2i, 2i+1))."""
    def apply(x, pos):
        x = x.float()
        out = x.clone()
        ang = (angle_fn(pos) if angle_fn else pos.double()[:, None] * inv.double())
        c, s = torch.cos(ang).float(), torch.sin(ang).float()
        a = torch.arange(64) * 2 if pair == "interleaved" else torch.arange(64)
        b = a + 1 if pair == "interleaved" else a + 256
        out[:, a] = x[:, a] * c - x[:, b] * s
        out[:, b] = x[:, b] * c + x[:, a] * s
        return out
    return apply


INV = 1.0 / 1e6 ** (torch.arange(64).float() * 2 / 512)


@pytest.mark.parametrize("rope,match", [
    (_fake(INV, pair="interleaved"), "layout the kernel does not support"),
    # "3-level positions" folded into one integer: the angle stops being linear in the position
    (_fake(INV, angle_fn=lambda p: (p.double() + (p.double() // 100) * 37)[:, None] * INV.double()), "angles differ"),
    (_fake(INV, angle_fn=lambda p: p.double()[:, None] * INV.double() * 1.01), "angles differ"),
    (lambda x, p: _fake(INV)(x, p) * 1.1, "angles differ|not passed through"),
], ids=["interleaved_pairs", "multi_axis_position", "frequencies_1pct_off", "not_a_rotation"])
def test_rope_refuses_altered_encodings(rope, match):
    with pytest.raises(Unsupported, match=match):
        check_rope(rope, D, INV, "cpu", torch.float32)


def test_rope_refuses_positions_it_cannot_take():
    def needs_3_axes(x, pos):
        if pos.dim() != 2 or pos.shape[0] != 3:
            raise ValueError("positions must be [3, T]")
        return x
    with pytest.raises(Unsupported, match="multi-axis"):
        check_rope(needs_3_axes, D, INV, "cpu", torch.float32)


# ---------------------------------------------------------------- layer 2: K = V
def _proj(attn):
    def project_kv(x):
        raw = attn.k_proj(x).view(x.shape[0], -1, attn.head_dim)
        return raw, raw                                      # HF: value_states = key_states when v_proj is None
    return project_kv


def test_k_eq_v_accepts_the_real_layer(tiny):
    attn = tiny[1]
    with torch.no_grad():
        check_k_eq_v(_proj(attn), attn.k_norm, attn.v_norm, attn.k_norm.weight, 64, "cpu", torch.float32)


def test_k_eq_v_refuses_a_separate_value_projection(tiny):
    attn = tiny[1]
    v_proj = torch.nn.Linear(64, attn.head_dim, bias=False)

    def project_kv(x):
        return attn.k_proj(x).view(x.shape[0], -1, attn.head_dim), v_proj(x).view(x.shape[0], -1, attn.head_dim)
    with torch.no_grad(), pytest.raises(Unsupported, match="same projection"):
        check_k_eq_v(project_kv, attn.k_norm, attn.v_norm, attn.k_norm.weight, 64, "cpu", torch.float32)


def test_k_eq_v_refuses_a_one_plus_w_norm(tiny):
    attn = tiny[1]
    one_plus_w = lambda raw: attn.v_norm(raw) * (1.0 + attn.k_norm.weight)
    with torch.no_grad(), pytest.raises(Unsupported, match="k_norm"):
        check_k_eq_v(_proj(attn), one_plus_w, attn.v_norm, attn.k_norm.weight, 64, "cpu", torch.float32)


# ---------------------------------------------------------------- layer 3
def test_runtime_key_check(tiny):
    _, attn, rot = tiny
    T = 9
    pos = torch.arange(100, 100 + T)
    with torch.no_grad():
        raw = attn.k_proj(torch.randn(T, 64)).view(T, -1, attn.head_dim)
        cos, sin = rot(raw, pos[None], "full_attention")
        key = G.apply_rotary_pos_emb(attn.k_norm(raw)[None], cos, sin, unsqueeze_dim=2)[0]
        value = attn.v_norm(raw)
    w, inv = attn.k_norm.weight, inv_freq_of(rot)
    assert check_keys(key, value, pos, w, inv, RopeLayout.HALF_SPLIT) < 1e-3
    with pytest.raises(Unsupported, match="differ"):
        check_keys(key, value, pos + 1, w, inv, RopeLayout.HALF_SPLIT)

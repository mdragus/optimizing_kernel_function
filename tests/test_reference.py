"""reference.py is the definition of "correct" for every other test, so it is itself checked against Hugging Face
transformers' Gemma 4 implementation (RoPE convention, proportional p-RoPE frequencies, K = V construction)."""
import pytest
import torch

from reference import RopeLayout, apply_partial_rope, keys_from_v

G = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")


@pytest.fixture(scope="module")
def tiny_model():
    cfg = G.Gemma4TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, attention_k_eq_v=True, global_head_dim=512,
        num_global_key_value_heads=1, hidden_size_per_layer_input=0)
    torch.manual_seed(0)
    model = G.Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():                         # non-trivial k_norm weights
        for m in model.modules():
            if isinstance(m, G.Gemma4TextAttention) and m.use_alternative_attention:
                m.k_norm.weight.normal_(1.0, 0.5)
    return model


def global_attn(model):
    return next(m for m in model.modules() if isinstance(m, G.Gemma4TextAttention) and m.use_alternative_attention)


def rotary(model):
    return next(m for m in model.modules() if isinstance(m, G.Gemma4TextRotaryEmbedding))


def test_hf_proportional_rope_has_the_assumed_layout(tiny_model):
    inv = rotary(tiny_model).full_attention_inv_freq
    assert inv.numel() == 256                                     # head_dim / 2 angles
    assert torch.all(inv[:64] > 0) and torch.all(inv[64:] == 0)   # 25% rotated, the rest are zero angles
    expected = 1.0 / 1e6 ** (torch.arange(64).float() * 2 / 512)
    torch.testing.assert_close(inv[:64], expected)


@pytest.mark.parametrize("start", [0, 1000, 100_000])
def test_apply_partial_rope_matches_hf(tiny_model, start):
    rot = rotary(tiny_model)
    T, H = 33, 3
    x = torch.randn(1, T, H, 512)
    pos = torch.arange(start, start + T)[None]
    cos, sin = rot(x, pos, "full_attention")
    hf = G.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    ours = apply_partial_rope(x, pos[0][:, None], rot.full_attention_inv_freq[:64], RopeLayout.HALF_SPLIT)
    # HF computes the angle in fp32 (error up to ~ulp(start)); the reference uses float64
    tol = 1e-4 + 2 * torch.finfo(torch.float32).eps * start * x.abs().max().item()
    torch.testing.assert_close(ours, hf, atol=tol, rtol=0)


def test_keys_from_v_matches_hf_k_eq_v(tiny_model):
    """HF: k = RoPE(k_norm(k_proj(x))), v = v_norm(k_proj(x)). Reference: k = RoPE(w * v) with w = k_norm.weight."""
    attn, rot = global_attn(tiny_model), rotary(tiny_model)
    assert attn.v_proj is None and attn.scaling == 1.0
    T = 17
    hidden = torch.randn(1, T, 64)
    pos = torch.arange(T)[None]
    with torch.no_grad():
        raw = attn.k_proj(hidden).view(1, T, -1, attn.head_dim)
        cos, sin = rot(raw, pos, "full_attention")
        hf_k = G.apply_rotary_pos_emb(attn.k_norm(raw), cos, sin, unsqueeze_dim=2)
        v = attn.v_norm(raw)
        ours = keys_from_v(v, attn.k_norm.weight, pos[0][:, None], rot.full_attention_inv_freq[:64],
                           RopeLayout.HALF_SPLIT)
    torch.testing.assert_close(ours, hf_k, atol=1e-4, rtol=1e-4)

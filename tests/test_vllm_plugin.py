"""The plugin's routing and fail-closed logic, with small stand-ins for the vLLM modules it touches (vLLM itself needs
CUDA). The stand-in Gemma4Attention has working RoPE / projection / norms built from reference.py, so the real guard
checks run against them. Checks: inert without GEMMA4_KV512=1; only allowlisted global K=V layers that own a cache get
KV512Attention; after weights load, a layer whose code fits the kernel is verified and stays on, while one that does
not is disabled (stock attention) or, with GEMMA4_KV512_STRICT=1, refused with an error."""
import importlib
import sys
import types

import pytest
import torch

from reference import RopeLayout, apply_partial_rope

D, HID = 512, 64
INV = 1.0 / 1e6 ** (torch.arange(64).float() * 2 / D)
GEMMA4 = dict(model_type="gemma4_text", attention_k_eq_v=True, global_head_dim=512,
              rope_parameters={"full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25,
                                                  "rope_theta": 1e6}})


class StockAttention:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.layer_name = kwargs.get("prefix", "?")


class Rope:
    base, max_position_embeddings = 1e6, 262_144

    def __init__(self, layout=RopeLayout.HALF_SPLIT):
        self.layout = layout

    def _compute_inv_freq(self, base):
        return torch.cat([INV, torch.zeros(192)])

    def __call__(self, positions, query, key=None):                    # vLLM: rotary_emb(positions, q, k)
        if self.layout == "interleaved":                               # GPT-J style pairs (2i, 2i+1)
            x = query.float()
            out = x.clone()
            ang = positions.double()[:, None] * INV.double()
            c, s = torch.cos(ang).float(), torch.sin(ang).float()
            a = torch.arange(64) * 2
            out[:, a] = x[:, a] * c - x[:, a + 1] * s
            out[:, a + 1] = x[:, a + 1] * c + x[:, a] * s
            return out.to(query.dtype), key
        return apply_partial_rope(query, positions, INV, self.layout).to(query.dtype), key


def rms(x):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)


def install_fakes(monkeypatch, rope_layout=RopeLayout.HALF_SPLIT, separate_v=False):
    calls = {}
    g4 = types.ModuleType("vllm.model_executor.models.gemma4")
    g4.Attention = StockAttention

    class Gemma4Attention:
        def __init__(self, config, sliding, shared, prefix):
            g = torch.Generator().manual_seed(0)
            self.head_dim, self.num_kv_heads, self.hidden_size = D, 1, HID
            self.q_size, self.kv_size = 8 * D, D
            wk = torch.randn(HID, D, generator=g) / 8
            wv = torch.randn(HID, D, generator=g) / 8 if separate_v else wk
            self.qkv_proj = lambda x: (torch.cat([torch.zeros(x.shape[0], self.q_size), x @ wk, x @ wv], -1), None)
            w = torch.nn.Parameter(1.0 + 0.3 * torch.randn(D, generator=g))
            self.k_norm = lambda raw: rms(raw) * w
            self.k_norm.weight = w
            self.v_norm = rms
            self.rotary_emb = Rope(rope_layout)
            self.attn = g4.Attention(8, D, 1.0, per_layer_sliding_window=1024 if sliding else None,
                                     kv_sharing_target_layer_name="layers.0.attn" if shared else None, prefix=prefix)

    g4.Gemma4Attention = Gemma4Attention

    class KV512Backend:
        pass

    class KV512Attention(StockAttention):
        kv512_enabled, kv512_reason, kv512_layout = True, "", None

        def __init__(self, *args, attn_backend=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.attn_backend = attn_backend

        def kv512_disable(self, reason):
            self.kv512_enabled, self.kv512_reason = False, reason

    backend = types.ModuleType("vllm_kv512.backend")
    backend.KV512Attention, backend.KV512Backend = KV512Attention, KV512Backend
    registry = types.ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = types.SimpleNamespace(CUSTOM="CUSTOM")
    registry.register_backend = lambda which, path: calls.setdefault("registered", (which, path))
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    fakes = {"vllm.model_executor.models.gemma4": g4, "vllm.v1.attention.backends.registry": registry,
             "vllm.logger": logger_mod}
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.models", "vllm.v1", "vllm.v1.attention",
                 "vllm.v1.attention.backends"):
        fakes[name] = types.ModuleType(name)
    for name, mod in fakes.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name, mod in fakes.items():                                    # `import a.b.c as x` walks attributes
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, mod)
    import vllm_kv512
    monkeypatch.setitem(sys.modules, "vllm_kv512.backend", backend)
    monkeypatch.setattr(vllm_kv512, "backend", backend, raising=False)
    return g4, KV512Attention, KV512Backend, calls


def load_plugin():
    import vllm_kv512.plugin as plugin
    return importlib.reload(plugin)


def cfg(**change):
    return types.SimpleNamespace(**{**GEMMA4, **change})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("GEMMA4_KV512_FORCE", "GEMMA4_KV512_STRICT"):
        monkeypatch.delenv(k, raising=False)
    yield
    sys.modules.pop("vllm_kv512.plugin", None)


def test_inert_without_env(monkeypatch):
    g4, _, _, calls = install_fakes(monkeypatch)
    monkeypatch.delenv("GEMMA4_KV512", raising=False)
    load_plugin().register()
    assert g4.Attention is StockAttention and "registered" not in calls


def test_routes_only_allowlisted_global_kv_layers(monkeypatch):
    g4, KV512Attention, KV512Backend, calls = install_fakes(monkeypatch)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    plugin = load_plugin()
    plugin.register()
    plugin.register()                                                  # vLLM may load plugins more than once
    assert calls["registered"] == ("CUSTOM", "vllm_kv512.backend.KV512Backend")

    layer = g4.Gemma4Attention(cfg(), sliding=False, shared=False, prefix="layers.5.self_attn.attn")
    assert isinstance(layer.attn, KV512Attention) and layer.attn.attn_backend is KV512Backend
    assert layer.attn.kv512_w is layer.k_norm.weight
    torch.testing.assert_close(layer.attn.kv512_inv_freq, INV)
    for other in (g4.Gemma4Attention(cfg(), sliding=True, shared=False, prefix="s"),          # sliding layer
                  g4.Gemma4Attention(cfg(), sliding=False, shared=True, prefix="r"),          # reuses a cache
                  g4.Gemma4Attention(cfg(attention_k_eq_v=False), False, False, "n"),         # no K=V
                  g4.Gemma4Attention(cfg(model_type="gemma5_text"), False, False, "g5"),       # not allowlisted
                  g4.Gemma4Attention(cfg(rope_parameters={"full_attention": {"rope_type": "default"}}),
                                     False, False, "rope")):                                   # other RoPE
        assert type(other.attn) is StockAttention
    assert type(g4.Attention(8, D, 1.0, per_layer_sliding_window=None)) is StockAttention


def test_force_skips_only_the_allowlist(monkeypatch):
    g4, KV512Attention, _, _ = install_fakes(monkeypatch)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    monkeypatch.setenv("GEMMA4_KV512_FORCE", "1")
    load_plugin().register()
    layer = g4.Gemma4Attention(cfg(model_type="gemma5_text"), False, False, "g5")
    assert isinstance(layer.attn, KV512Attention)
    layer.process_weights_after_loading()                              # the load-time checks still run
    assert layer.attn.kv512_enabled


def test_load_time_checks_keep_a_fitting_layer_on(monkeypatch):
    g4, _, _, _ = install_fakes(monkeypatch)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    load_plugin().register()
    layer = g4.Gemma4Attention(cfg(), False, False, "ok")
    layer.process_weights_after_loading()
    assert layer.attn.kv512_enabled and layer.attn.kv512_layout == RopeLayout.HALF_SPLIT


def test_kernel_follows_the_measured_rope_layout(monkeypatch):
    """A RoPE in the other supported pair layout is measured and used, not assumed."""
    g4, _, _, _ = install_fakes(monkeypatch, rope_layout=RopeLayout.LEADING)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    load_plugin().register()
    layer = g4.Gemma4Attention(cfg(), False, False, "leading")
    layer.process_weights_after_loading()
    assert layer.attn.kv512_enabled and layer.attn.kv512_layout == RopeLayout.LEADING


@pytest.mark.parametrize("fakes_kw,reason", [
    (dict(rope_layout="interleaved"), "layout the kernel does not support"),
    (dict(separate_v=True), "same projection"),
], ids=["unsupported_rope_layout", "separate_value_projection"])
def test_load_time_checks_disable_a_misfit_layer(monkeypatch, fakes_kw, reason):
    g4, _, _, _ = install_fakes(monkeypatch, **fakes_kw)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    load_plugin().register()
    layer = g4.Gemma4Attention(cfg(), False, False, "bad")
    layer.process_weights_after_loading()
    assert not layer.attn.kv512_enabled
    import re
    assert re.search(reason, layer.attn.kv512_reason), layer.attn.kv512_reason


def test_strict_mode_raises_instead(monkeypatch):
    g4, _, _, _ = install_fakes(monkeypatch, separate_v=True)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    monkeypatch.setenv("GEMMA4_KV512_STRICT", "1")
    load_plugin().register()
    layer = g4.Gemma4Attention(cfg(), False, False, "bad")
    with pytest.raises(RuntimeError, match="load-time check failed"):
        layer.process_weights_after_loading()

"""The plugin's routing logic, with small stand-ins for the vLLM modules it touches (vLLM itself needs CUDA).
Checks: inert without GEMMA4_KV512=1; only global K=V layers that own a cache get KV512Attention with
attn_backend=KV512Backend; they receive the k_norm weight and the RoPE frequencies of their own rotary_emb."""
import importlib
import sys
import types

import pytest
import torch


class StockAttention:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.layer_name = kwargs.get("prefix", "?")


class FakeRope:
    base = 1e6

    def _compute_inv_freq(self, base):
        inv = 1.0 / base ** (torch.arange(0, 128, 2).float() / 512)        # 64 pairs, as Gemma4RotaryEmbedding
        return torch.cat([inv, torch.zeros(192)])


def install_fakes(monkeypatch):
    calls = {}
    g4 = types.ModuleType("vllm.model_executor.models.gemma4")
    g4.Attention = StockAttention

    class Gemma4Attention:
        def __init__(self, config, sliding, shared, prefix):
            self.k_norm = types.SimpleNamespace(weight=torch.nn.Parameter(torch.ones(512)))
            self.rotary_emb = FakeRope()
            self.attn = g4.Attention(8, 512, 1.0, per_layer_sliding_window=1024 if sliding else None,
                                     kv_sharing_target_layer_name="layers.0.attn" if shared else None, prefix=prefix)

    g4.Gemma4Attention = Gemma4Attention

    class KV512Backend:
        pass

    class KV512Attention(StockAttention):
        def __init__(self, *args, attn_backend=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.attn_backend = attn_backend

    backend = types.ModuleType("vllm_kv512.backend")
    backend.KV512Attention, backend.KV512Backend = KV512Attention, KV512Backend
    registry = types.ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = types.SimpleNamespace(CUSTOM="CUSTOM")
    registry.register_backend = lambda which, path: calls.setdefault("registered", (which, path))
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: types.SimpleNamespace(info=lambda *a: None)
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


def test_inert_without_env(monkeypatch):
    g4, _, _, calls = install_fakes(monkeypatch)
    monkeypatch.delenv("GEMMA4_KV512", raising=False)
    load_plugin().register()
    assert g4.Attention is StockAttention and "registered" not in calls


def test_routes_only_global_kv_layers(monkeypatch):
    g4, KV512Attention, KV512Backend, calls = install_fakes(monkeypatch)
    monkeypatch.setenv("GEMMA4_KV512", "1")
    plugin = load_plugin()
    plugin.register()
    plugin.register()                                                  # vLLM may load plugins more than once
    assert calls["registered"] == ("CUSTOM", "vllm_kv512.backend.KV512Backend")
    k_eq_v = types.SimpleNamespace(attention_k_eq_v=True)
    no_k_eq_v = types.SimpleNamespace(attention_k_eq_v=False)

    glob = g4.Gemma4Attention(k_eq_v, sliding=False, shared=False, prefix="layers.5.self_attn.attn")
    assert isinstance(glob.attn, KV512Attention) and glob.attn.attn_backend is KV512Backend
    assert glob.attn.kv512_w is glob.k_norm.weight
    assert glob.attn.kv512_inv_freq.shape == (64,)
    torch.testing.assert_close(glob.attn.kv512_inv_freq, 1.0 / 1e6 ** (torch.arange(64).float() * 2 / 512))

    for layer in (g4.Gemma4Attention(k_eq_v, sliding=True, shared=False, prefix="s"),      # sliding layer
                  g4.Gemma4Attention(k_eq_v, sliding=False, shared=True, prefix="r"),      # reuses another cache
                  g4.Gemma4Attention(no_k_eq_v, sliding=False, shared=False, prefix="n")): # model without K=V
        assert type(layer.attn) is StockAttention
    # outside Gemma4Attention.__init__, Attention(...) is untouched
    assert type(g4.Attention(8, 512, 1.0, per_layer_sliding_window=None)) is StockAttention


@pytest.fixture(autouse=True)
def _restore_plugin_module():
    yield
    sys.modules.pop("vllm_kv512.plugin", None)

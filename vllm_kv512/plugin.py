"""
vLLM general plugin (entry point `vllm.general_plugins`; vLLM runs it in every process, possibly more than once).
Does nothing unless GEMMA4_KV512=1, so the same environment can run stock vLLM for comparison.

When enabled it:
  1. registers KV512Backend as vLLM's CUSTOM attention backend;
  2. wraps Gemma4Attention.__init__ so that, for global K=V layers that own a cache, the `Attention(...)` call inside
     it builds a KV512Attention with attn_backend=KV512Backend (all other layers are built exactly as before);
  3. after construction, hands that layer its k_norm weight and RoPE frequencies (taken from the layer's own
     rotary_emb, so they cannot drift from what the model uses).
"""
import contextvars
import os

_BUILD_KV512 = contextvars.ContextVar("build_kv512", default=False)


def enabled() -> bool:
    return os.environ.get("GEMMA4_KV512") == "1"


def register() -> None:
    if not enabled():
        return
    import vllm.model_executor.models.gemma4 as g4
    if getattr(g4, "_kv512_patched", False):
        return
    from vllm.logger import init_logger
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from vllm_kv512.backend import KV512Attention, KV512Backend

    register_backend(AttentionBackendEnum.CUSTOM, "vllm_kv512.backend.KV512Backend")
    logger = init_logger("vllm_kv512")
    stock_attention = g4.Attention
    stock_init = g4.Gemma4Attention.__init__

    def attention_factory(*args, **kwargs):
        global_layer = kwargs.get("per_layer_sliding_window") is None
        owns_cache = kwargs.get("kv_sharing_target_layer_name") is None
        if _BUILD_KV512.get() and global_layer and owns_cache:
            return KV512Attention(*args, attn_backend=KV512Backend, **kwargs)
        return stock_attention(*args, **kwargs)

    def gemma4_attention_init(self, config, *args, **kwargs):
        token = _BUILD_KV512.set(bool(getattr(config, "attention_k_eq_v", False)))
        try:
            stock_init(self, config, *args, **kwargs)
        finally:
            _BUILD_KV512.reset(token)
        if isinstance(self.attn, KV512Attention):
            inv = self.rotary_emb._compute_inv_freq(self.rotary_emb.base).float()
            n_pairs = int((inv > 0).sum())
            assert n_pairs > 0 and bool((inv[n_pairs:] == 0).all()), "unexpected p-RoPE layout"
            self.attn.kv512_inv_freq = inv[:n_pairs].contiguous()
            self.attn.kv512_w = self.k_norm.weight          # same Parameter object: filled in when weights load
            logger.info("KV512: %s stores v only (512 values/token/KV head), decode via kv_shared_decode",
                        self.attn.layer_name)

    g4.Attention = attention_factory
    g4.Gemma4Attention.__init__ = gemma4_attention_init
    g4._kv512_patched = True

"""
vLLM general plugin (entry point `vllm.general_plugins`; vLLM runs it in every process, possibly more than once).
Does nothing unless GEMMA4_KV512=1, so the same environment can run stock vLLM for comparison.

Fail-closed: a layer only uses the 512-value path when all three layers of checks agree (see guard.py).
  1. Model build  (allowlist)   Gemma4Attention.__init__ is wrapped; its `Attention(...)` call builds a
                                KV512Attention only for global K=V layers that own a cache AND whose config is on the
                                verified list. GEMMA4_KV512_FORCE=1 skips the allowlist (the other checks still run).
  2. Weights loaded             vLLM calls each module's process_weights_after_loading, children first, before it
     (load-time checks)         plans KV memory. Our hook on Gemma4Attention probes the layer's own RoPE, projection
                                and norms. On failure the layer is disabled -> stock K+V cache and stock attention
                                (GEMMA4_KV512_STRICT=1 raises instead).
  3. Serving (runtime check)    in backend.py: vLLM's own key vs the key rebuilt from v.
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
    import torch
    from vllm.logger import init_logger
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    from vllm_kv512 import guard
    from vllm_kv512.backend import KV512Attention, KV512Backend

    register_backend(AttentionBackendEnum.CUSTOM, "vllm_kv512.backend.KV512Backend")
    logger = init_logger("vllm_kv512")
    force = os.environ.get("GEMMA4_KV512_FORCE") == "1"
    strict = os.environ.get("GEMMA4_KV512_STRICT") == "1"
    stock_attention = g4.Attention
    stock_init = g4.Gemma4Attention.__init__
    stock_post_load = getattr(g4.Gemma4Attention, "process_weights_after_loading", None)
    refused = set()

    def attention_factory(*args, **kwargs):
        global_layer = kwargs.get("per_layer_sliding_window") is None
        owns_cache = kwargs.get("kv_sharing_target_layer_name") is None
        if _BUILD_KV512.get() and global_layer and owns_cache:
            return KV512Attention(*args, attn_backend=KV512Backend, **kwargs)
        return stock_attention(*args, **kwargs)

    def wants_kv512(config) -> bool:
        if not getattr(config, "attention_k_eq_v", False):
            return False
        try:
            guard.allowlist(config)
            return True
        except guard.Unsupported as e:
            if force:
                logger.warning("KV512: %s; GEMMA4_KV512_FORCE=1, continuing to the load-time checks", e)
                return True
            if str(e) not in refused:
                refused.add(str(e))
                logger.warning("KV512 stays off (stock attention): %s", e)
            return False

    def gemma4_attention_init(self, config, *args, **kwargs):
        token = _BUILD_KV512.set(wants_kv512(config))
        try:
            stock_init(self, config, *args, **kwargs)
        finally:
            _BUILD_KV512.reset(token)
        if isinstance(self.attn, KV512Attention):
            inv = self.rotary_emb._compute_inv_freq(self.rotary_emb.base).float()
            n_pairs = int((inv > 0).sum())
            self.attn.kv512_inv_freq = inv[:n_pairs].contiguous()
            self.attn.kv512_w = self.k_norm.weight          # same Parameter object: filled in when weights load

    def verify(self) -> None:
        """Layer 2: the loaded layer's own code and weights must match the kernel's assumptions."""
        w = self.k_norm.weight
        dev, dt = w.device, w.dtype
        rope = lambda x, pos: self.rotary_emb(pos, x, None)[0]
        layout = guard.check_rope(rope, self.head_dim, self.attn.kv512_inv_freq.to(dev), dev, dt,
                                  max_position=self.rotary_emb.max_position_embeddings)

        def project_kv(x):
            qkv, _ = self.qkv_proj(x)
            _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            return (k.unflatten(-1, (self.num_kv_heads, self.head_dim)),
                    v.unflatten(-1, (self.num_kv_heads, self.head_dim)))

        guard.check_k_eq_v(project_kv, self.k_norm, self.v_norm, w, self.hidden_size, dev, dt)
        self.attn.kv512_layout = layout

    def gemma4_attention_post_load(self) -> None:
        if stock_post_load is not None:
            stock_post_load(self)
        if not isinstance(getattr(self, "attn", None), KV512Attention):
            return
        try:
            with torch.inference_mode():
                verify(self)
            logger.info("KV512: %s verified; stores v only (512 values/token/KV head), decode via "
                        "kv_shared_decode", self.attn.layer_name)
        except guard.Unsupported as e:
            if strict:
                raise RuntimeError(f"KV512 load-time check failed for {self.attn.layer_name}: {e}") from e
            self.attn.kv512_disable(str(e))
            logger.warning("KV512 disabled for %s (stock K+V attention instead): %s", self.attn.layer_name, e)

    g4.Attention = attention_factory
    g4.Gemma4Attention.__init__ = gemma4_attention_init
    g4.Gemma4Attention.process_weights_after_loading = gemma4_attention_post_load
    g4._kv512_patched = True

"""
vLLM glue for the 512-value cache (tested against vLLM 0.34.0). Only Gemma 4's global K=V layers use it.

  KV512Attention  vLLM's Attention layer. While enabled, its KV cache spec declares 512 values per token per KV head
                  (state_content_bytes), so the memory planner reserves half of what K+V would need. If the
                  load-time checks (plugin.py, guard.py) refuse the model, it is disabled before memory planning
                  and behaves exactly like vLLM's stock Triton attention.
  KV512Backend    a Triton-backend subclass registered as vLLM's CUSTOM backend: reuses the Triton metadata builder,
                  eager only (CUDA graphs off), and swaps the implementation:
  KV512Impl       do_kv_cache_update -> core.write_v (store v only)
                  forward            -> core.attend  (decode: kv_shared_decode; prefill: rebuild K, attention)
                  plus the serving-time check: the key vLLM computed must equal RoPE(w * v) rebuilt from v.

Runtime check policy, GEMMA4_KV512_CHECK: "sampled" (default: the first 16 steps of each layer, then every 256th),
"always", or "off". A mismatch raises: wrong attention is never served silently.
"""
import os
from typing import ClassVar

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec

from reference import RopeLayout
from vllm_kv512 import core, guard


class KV512Attention(Attention):
    """Attention layer of one global K=V layer. Holds what its kernel needs and whether it is enabled."""

    kv512_enabled: bool = True
    kv512_reason: str = ""                          # why it was disabled
    kv512_w: torch.Tensor | None = None            # set by the Gemma4Attention hook (plugin.py)
    kv512_inv_freq: torch.Tensor | None = None
    kv512_layout: RopeLayout = RopeLayout.HALF_SPLIT
    kv512_calls: int = 0

    def kv512_disable(self, reason: str) -> None:
        self.kv512_enabled = False
        self.kv512_reason = reason

    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        if not self.kv512_enabled:
            return spec                             # stock K + V
        assert isinstance(spec, FullAttentionSpec), f"KV512 expects a full-attention layer, got {type(spec)}"
        assert spec.kv_quant_mode.name == "NONE", "KV512 supports a 16-bit KV cache only"
        # one v vector per token per KV head: 512 values instead of K (512) + V (512)
        return FullAttentionSpec(
            block_size=spec.block_size,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            head_size_v=spec.head_size_v,
            dtype=spec.dtype,
            state_content_bytes=spec.head_size_v * get_dtype_size(spec.dtype),
        )


def _should_check(layer) -> bool:
    policy = os.environ.get("GEMMA4_KV512_CHECK", "sampled")
    if policy == "off":
        return False
    if policy == "always":
        return True
    n = layer.kv512_calls
    return n < 16 or n % 256 == 0


class KV512Impl(TritonAttentionImpl):
    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if not layer.kv512_enabled:
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        core.write_v(kv_cache, value, slot_mapping)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if not layer.kv512_enabled:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output,
                                   output_scale=output_scale, output_block_scale=output_block_scale)
        if attn_metadata is None:                       # vLLM's memory-profiling dry run
            return output.fill_(0)
        assert output_scale is None and output_block_scale is None, "KV512: no fused output quantization"
        m = attn_metadata
        inv_freq = layer.kv512_inv_freq
        if inv_freq.device != query.device:
            inv_freq = layer.kv512_inv_freq = inv_freq.to(query.device)
        n = m.num_actual_tokens
        if key is not None and _should_check(layer):    # layer 3: vLLM's own key is the ground truth
            pos = core.token_positions(m.query_start_loc, m.seq_lens, n).to(query.device)
            try:
                guard.check_keys(key[:n], value[:n], pos, layer.kv512_w, inv_freq, layer.kv512_layout)
            except guard.Unsupported as e:
                raise RuntimeError(f"KV512 runtime check failed in {layer.layer_name} at step "
                                   f"{layer.kv512_calls}: {e}. Stop serving with GEMMA4_KV512=1 and report this.") from e
        layer.kv512_calls += 1
        q = query[:n].view(n, self.num_heads, self.head_size)
        out = output[:n].view(n, self.num_heads, self.head_size)
        core.attend(q, kv_cache, m.query_start_loc, m.seq_lens, m.block_table, m.max_seq_len, n,
                    layer.kv512_w, inv_freq, self.scale, out, layout=layer.kv512_layout)
        return output


class KV512Builder(TritonAttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER


class KV512Backend(TritonAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return KV512Impl

    @staticmethod
    def get_builder_cls():
        return KV512Builder

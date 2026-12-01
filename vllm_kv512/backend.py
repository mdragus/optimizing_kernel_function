"""
vLLM glue for the 512-value cache (tested against vLLM 0.34.0). Only Gemma 4's global K=V layers use it.

  KV512Attention  vLLM's Attention layer with one change: its KV cache spec declares 512 values per token per KV
                  head (state_content_bytes), so the memory planner reserves half of what K+V would need.
  KV512Backend    a Triton-backend subclass registered as vLLM's CUSTOM backend. It reuses the Triton metadata
                  builder (block table, seq lens, slot mapping), marks itself CUDA-graph-unsafe (eager only),
                  and swaps the implementation:
  KV512Impl       do_kv_cache_update -> core.write_v (store v only)
                  forward            -> core.attend  (decode: kv_shared_decode; prefill: rebuild K, attention)
"""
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

from vllm_kv512 import core


class KV512Attention(Attention):
    """Attention layer of one global K=V layer. Holds the k_norm weight and RoPE frequencies its kernel needs."""

    kv512_w: torch.Tensor | None = None            # set by the Gemma4Attention hook (plugin.py)
    kv512_inv_freq: torch.Tensor | None = None

    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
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


class KV512Impl(TritonAttentionImpl):
    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        core.write_v(kv_cache, value, slot_mapping)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:                       # vLLM's memory-profiling dry run
            return output.fill_(0)
        assert output_scale is None and output_block_scale is None, "KV512: no fused output quantization"
        m = attn_metadata
        w = layer.kv512_w
        inv_freq = layer.kv512_inv_freq
        if inv_freq.device != query.device:
            inv_freq = layer.kv512_inv_freq = inv_freq.to(query.device)
        n = m.num_actual_tokens
        q = query[:n].view(n, self.num_heads, self.head_size)
        out = output[:n].view(n, self.num_heads, self.head_size)
        core.attend(q, kv_cache, m.query_start_loc, m.seq_lens, m.block_table, m.max_seq_len, n,
                    w, inv_freq, self.scale, out)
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

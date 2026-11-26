"""Shared test setup. Without a CUDA GPU the Triton CPU interpreter is used (it must be enabled before any
@triton.jit function is defined, i.e. before kv_shared_decode is imported)."""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

HAS_GPU = torch.cuda.is_available()
if not HAS_GPU:
    os.environ.setdefault("TRITON_INTERPRET", "1")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if HAS_GPU and not INTERPRET else "cpu"

gpu_only = pytest.mark.skipif(DEVICE != "cuda", reason="needs a CUDA GPU (not the Triton interpreter)")
# The Triton CPU interpreter computes bf16 tl.dot incorrectly (even a bare 16x16 dot), so bf16 runs on GPU only.
bf16_needs_gpu = pytest.mark.skipif(DEVICE != "cuda", reason="Triton interpreter bf16 dot bug")


def _fma_rounds_once():
    """Some Triton interpreter versions (e.g. 3.4) emulate tl.fma as x*y + z, rounding twice. GPUs round once, and
    the kernel's exact RoPE-angle trick depends on it, so its precision test needs a single-rounding fma."""
    if DEVICE == "cuda":
        return True
    import triton
    import triton.language as tl

    @triton.jit
    def probe(X, Out):
        x = tl.load(X)
        p = x * x
        tl.store(Out, tl.fma(x, x, -p))       # exact rounding error of x*x: nonzero iff fma rounds once

    x = torch.tensor([1.0 + 2.0 ** -12], dtype=torch.float32)
    out = torch.zeros(1)
    probe[(1,)](x, out)
    return out.item() != 0.0


FMA_ROUNDS_ONCE = _fma_rounds_once()
needs_exact_fma = pytest.mark.skipif(not FMA_ROUNDS_ONCE,
                                     reason="this Triton interpreter emulates fma with two roundings (GPUs don't)")


@pytest.fixture
def device():
    return DEVICE

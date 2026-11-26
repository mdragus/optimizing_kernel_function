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


@pytest.fixture
def device():
    return DEVICE

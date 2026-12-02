"""The end-to-end harness on tiny random Gemma 4 models (both class families), plus proof that it can fail.
Runs in a subprocess: the harness patches transformers' attention classes when imported."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers.models.gemma4")
from conftest import ROOT  # noqa: E402


def run_check(*args):
    env = dict(os.environ, TRITON_INTERPRET="1")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "gemma4_e2e_check.py"), *args],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.parametrize("family", ["gemma4", "unified"])
def test_tiny_model_passes(family):
    code, out = run_check("--tiny-random", family)
    assert code == 0 and "RESULT: PASS" in out, out[-3000:]


def test_sabotaged_rope_fails():
    code, out = run_check("--tiny-random", "--sabotage-rope")
    assert code != 0 and "RESULT: PASS" not in out, out[-3000:]


def test_chat_kernel_matches_stock(tmp_path):
    """chat.py on a saved tiny multimodal gemma4_unified checkpoint (the real loading path): greedy tokens with the
    kernel must equal plain Hugging Face's."""
    import torch
    from transformers.models.gemma4_unified import modeling_gemma4_unified as GU
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig

    text = dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=8, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, sliding_window=16, attention_k_eq_v=True, global_head_dim=512,
                num_global_key_value_heads=1, hidden_size_per_layer_input=0, final_logit_softcapping=30.0,
                layer_types=["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2
                + ["full_attention", "sliding_attention", "full_attention"])
    cfg = Gemma4UnifiedConfig(text_config=text, vision_config=dict(hidden_size=32, intermediate_size=64,
                              num_hidden_layers=1, num_attention_heads=2, head_dim=16))
    torch.manual_seed(0)
    model = GU.Gemma4UnifiedForConditionalGeneration(cfg)
    with torch.no_grad():                    # decisive logits: random init leaves near-ties that rounding can flip
        model.get_input_embeddings().weight.mul_(20.0)
    model.to(torch.float16).save_pretrained(tmp_path)

    def tokens(*extra):
        env = dict(os.environ, TRITON_INTERPRET="1")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "chat.py"), "--model", str(tmp_path), "--device", "cpu",
                            "--max-new-tokens", "10", "--prompt", "hi", *extra],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        line = next(l for l in p.stdout.splitlines() if l.startswith("["))   # the printed token-id list
        return line

    assert tokens() == tokens("--stock")

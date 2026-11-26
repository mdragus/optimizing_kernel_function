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

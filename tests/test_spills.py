"""No register spills and shared memory within limits, for the default kernel configuration on sm_89 (RTX 4090),
sm_80 (A100) and sm_90 (H100). Compiles with Triton's bundled ptxas; no GPU needed. Runs in a subprocess because
the rest of the suite enables the Triton interpreter, which cannot compile."""
import os
import subprocess
import sys

from conftest import ROOT


def test_default_config_does_not_spill():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    p = subprocess.run([sys.executable, os.path.join(ROOT, "check_spills.py")], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]
    assert "OK: no spills" in p.stdout

"""
Fail-closed checks that decide whether the 512-value kernel may serve a model. No framework import: the model is
reached only through small adapter callables, so the same checks run against vLLM's or Hugging Face's modules.

  Layer 1  allowlist(config)            start-up: only configurations we have verified get the kernel by default
  Layer 2  check_rope(...)              load time, on the loaded model's own code and weights:
           check_k_eq_v(...)              the layer's RoPE is a rotation of disjoint pairs with angle = pos * inv_freq
                                          in a layout the kernel supports; K and V come from one projection and
                                          k_norm(x) = w * v_norm(x)
  Layer 3  check_keys(...)              serving time: the key the engine computed equals RoPE(w * v) rebuilt from v

Every check raises Unsupported with a reason. Callers turn that into "use stock attention" (load time) or a hard
error (serving time: wrong attention must never be served silently).
"""
import math

import torch

from reference import RopeLayout, keys_from_v, partner_offset


class Unsupported(Exception):
    """The model does not satisfy an assumption of the 512-value kernel."""


# ---------------------------------------------------------------- layer 1: allowlist
VERIFIED_CONFIGS = [
    # (description, predicate on the text config). Extend only after running the load-time checks and an end-to-end
    # comparison on the new configuration.
    ("Gemma 4 K=V global attention, head_dim 512, proportional p-RoPE",
     lambda c: "gemma4" in str(getattr(c, "model_type", ""))
     and getattr(c, "attention_k_eq_v", False) is True
     and _global_head_dim(c) == 512
     and _full_rope(c).get("rope_type") == "proportional"),
]


def _global_head_dim(config):
    """transformers moves global_head_dim into per_layer_config when loading; vLLM may keep it on the config."""
    if getattr(config, "global_head_dim", None) is not None:
        return config.global_head_dim
    full = list(getattr(config, "layer_types", []) or []).index("full_attention")
    entry = config.per_layer_config[full]
    return entry.get("head_dim") if isinstance(entry, dict) else getattr(entry, "head_dim", None)


def _full_rope(config) -> dict:
    rp = getattr(config, "rope_parameters", None) or {}
    return dict(rp.get("full_attention", {})) if isinstance(rp, dict) else {}


def allowlist(config) -> str:
    """Returns the matching entry's description, or raises Unsupported."""
    for desc, ok in VERIFIED_CONFIGS:
        try:
            if ok(config):
                return desc
        except Exception:                                   # an odd config never enables the kernel
            pass
    raise Unsupported(f"configuration not in the verified list (model_type={getattr(config, 'model_type', None)!r}, "
                      f"attention_k_eq_v={getattr(config, 'attention_k_eq_v', None)!r}, "
                      f"full-attention rope={_full_rope(config)!r})")


# ---------------------------------------------------------------- layer 2: load-time checks
def check_rope(apply_rope, head_dim: int, inv_freq: torch.Tensor, device, dtype, max_position=None,
               positions=(1, 2, 3, 5, 17, 1000, 65_537, 200_003)):
    """
    apply_rope(x [T, head_dim], positions [T] int64) -> [T, head_dim]: the layer's own RoPE.
    Probes it with unit vectors at several positions, reconstructs the rotation it applies and requires:
      - a rotation of disjoint dimension pairs (each output dim depends on at most one partner), others untouched,
      - pair i = (i, partner_offset + i) for i < n_pairs, in a layout the kernel supports,
      - angle = position * inv_freq[i] (mod 2*pi) at every probed position, with the given inv_freq,
      - linearity in x (random inputs match the reconstructed matrices).
    max_position: probes stay below it (engines precompute cos/sin tables only up to the model's maximum).
    Returns the RopeLayout. Raises Unsupported.
    """
    D = head_dim
    positions = [p for p in positions if max_position is None or p < max_position]
    tol = 3e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
    P = torch.tensor(positions, dtype=torch.int64, device=device)
    eye = torch.eye(D, dtype=dtype, device=device)
    try:
        out = apply_rope(eye.repeat(len(P), 1), P.repeat_interleave(D))          # [len(P) * D, D]
    except Exception as e:
        raise Unsupported(f"RoPE could not be applied with one integer position per token ({type(e).__name__}: "
                          f"{e}); multi-axis positions are not supported") from e
    if tuple(out.shape) != (len(P) * D, D):
        raise Unsupported(f"RoPE returned shape {tuple(out.shape)}, expected {(len(P) * D, D)}")
    M = out.float().view(len(P), D, D)                                           # M[p, i, :] = image of e_i

    # structure: which dims mix, from all probed positions together
    offdiag = M.abs().amax(0) * (1 - torch.eye(D, device=device))
    partners = [torch.nonzero(offdiag[i] > tol).flatten().tolist() for i in range(D)]
    if any(len(p) > 1 for p in partners):
        i = next(i for i, p in enumerate(partners) if len(p) > 1)
        raise Unsupported(f"RoPE is not a rotation of disjoint pairs: dim {i} mixes with dims {partners[i]}")
    rotated = sorted(i for i, p in enumerate(partners) if p)
    n_pairs = len(rotated) // 2
    if n_pairs == 0:
        raise Unsupported("RoPE rotates no dimensions")
    # kernel layouts: pairs (i, off + i), i < n_pairs
    layout = None
    for cand in (RopeLayout.HALF_SPLIT, RopeLayout.LEADING):
        off = partner_offset(D, n_pairs, cand)
        if all(partners[i] == [off + i] and partners[off + i] == [i] for i in range(n_pairs)) \
                and len(rotated) == 2 * n_pairs:
            layout = cand
            break
    if layout is None:
        raise Unsupported(f"RoPE pairs dims in a layout the kernel does not support (first pairs: "
                          f"{[(i, partners[i]) for i in rotated[:4]]})")
    if inv_freq.numel() != n_pairs:
        raise Unsupported(f"{n_pairs} rotated pairs in the model's RoPE but {inv_freq.numel()} frequencies given")

    # angles: rotate-half convention, out[a] = x_a cos - x_b sin, out[b] = x_b cos + x_a sin
    off = partner_offset(D, n_pairs, layout)
    a = torch.arange(n_pairs, device=device)
    b = a + off
    ang = P.double()[:, None] * inv_freq.double().to(device)[None, :]
    cos, sin = torch.cos(ang).float(), torch.sin(ang).float()
    err = torch.stack([(M[:, a, a] - cos).abs(), (M[:, a, b] - sin).abs(),
                       (M[:, b, a] + sin).abs(), (M[:, b, b] - cos).abs()]).amax(0).amax(-1)   # per position
    # engines compute pos * inv_freq in fp32, so their angle is off by up to ~pos * 2^-24 rad
    allowed = tol + 2.0 * P.double().float() * 2.0 ** -24
    if bool((err > allowed).any()):
        bad = int(torch.nonzero(err > allowed)[0])
        err = err[bad]
        raise Unsupported(f"RoPE angles differ from position * inv_freq at position {positions[bad]} (error "
                          f"{float(err):.3g}): the position encoding is not the one the kernel implements")
    unrot = torch.tensor([i for i in range(D) if not partners[i]], device=device)
    if unrot.numel() and (M[:, unrot, unrot] - 1).abs().amax() > tol:
        raise Unsupported("dimensions outside the rotated pairs are not passed through unchanged")

    # linearity: random inputs must match the reconstructed matrices
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(len(P), D, generator=g).to(device=device, dtype=dtype)
    y = apply_rope(x, P).float()
    y_lin = torch.einsum("pd,pde->pe", x.float(), M)
    if (y - y_lin).abs().amax() > tol * (1 + x.float().abs().amax()) * 4:
        raise Unsupported("RoPE is not linear in its input")
    return layout


def check_k_eq_v(project_kv, k_norm, v_norm, w: torch.Tensor, hidden_size: int, device, dtype):
    """
    project_kv(x [T, hidden]) -> (k_raw, v_raw), each [T, H, D]: the layer's own projection(s) before the norms.
    k_norm / v_norm: the layer's own norms ([T, H, D] -> same). w: the weight the kernel will multiply v by.
    Requires K and V to come from the same projection, and k_norm(raw) == w * v_norm(raw).
    """
    tol = 3e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(8, hidden_size, generator=g).to(device=device, dtype=dtype)
    k_raw, v_raw = project_kv(x)
    # identical weights give identical or rounding-close outputs (fused GEMMs may round the halves differently);
    # a separate value projection differs by O(1)
    diff = ((k_raw.float() - v_raw.float()).abs().amax() / k_raw.float().abs().amax().clamp_min(1e-6)).item()
    if diff > 1e-2:
        raise Unsupported(f"K and V do not come from the same projection (relative difference {diff:.3g}): the "
                          f"value is not redundant with the key")
    k_pre = k_norm(k_raw).float()
    v = v_norm(v_raw).float()
    expected = v * w.float().to(device)
    err = (k_pre - expected).abs().amax() / expected.abs().amax().clamp_min(1e-6)
    if err > tol:
        raise Unsupported(f"k_norm(x) != w * v_norm(x) (relative error {err:.3g}): the key is not the value scaled "
                          f"by the norm weight")


# ---------------------------------------------------------------- layer 3: serving-time check
def check_keys(key, value, positions, w, inv_freq, layout, tol=3e-2):
    """key/value: [T, H, D] as the engine computed them this step; positions: [T]. Raises Unsupported on mismatch.
    Returns the relative error."""
    rebuilt = keys_from_v(value, w, positions[:, None], inv_freq, layout)
    k = key.float()
    err = ((k - rebuilt).abs().amax() / k.abs().amax().clamp_min(1e-6)).item()
    if not math.isfinite(err) or err > tol:
        raise Unsupported(f"engine key and key rebuilt from v differ (relative error {err:.3g})")
    return err

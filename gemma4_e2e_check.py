"""
End-to-end check of the 512-value K=V decode kernel inside a real Gemma 4 model (HF transformers).

What it proves, on a real checkpoint with `attention_k_eq_v: true` (e.g. google/gemma-4-12B):
  1. Layer check     - at every decode step, every global K=V layer's attention output computed by the kernel
                       from a v-only cache is compared with Hugging Face's own attention output.
  2. End-to-end      - the same token sequence is decoded with stock HF and with the kernel (teacher-forced);
                       per-step logits, KL divergence and top-1 agreement are compared. A free-running greedy
                       decode with the kernel is compared token-by-token with stock HF.
  3. Memory          - a "lean" run decodes WITHOUT storing K/V in Hugging Face's cache for the global layers
                       (only the 512-value v cache exists). It reports the measured cache bytes of each layout and
                       the peak GPU memory of stock HF vs the lean run, and checks the lean run's tokens.

How it hooks in: Gemma4TextAttention.forward is wrapped. Sliding-window layers and the prefill are untouched;
for global K=V layers the wrapper keeps a paged v-only cache (v = v_norm(k_proj(x))) and, during decode, calls
kv_shared_decode with the layer's own k_norm weight, the model's own RoPE inv_freq and scaling. Batch size 1.

Usage (GPU):
    python gemma4_e2e_check.py --model google/gemma-4-12B --prompt-tokens 1024 --new-tokens 128
Self-test on CPU with a tiny random Gemma 4 (no weights needed; uses the Triton interpreter, fp16):
    TRITON_INTERPRET=1 python gemma4_e2e_check.py --tiny-random
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on tight GPUs

import torch
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4 as G

try:  # checkpoints such as google/gemma-4-12B use the "gemma4_unified" classes; the attention math is identical
    from transformers.models.gemma4_unified import modeling_gemma4_unified as GU
except ImportError:
    GU = None
ATTN_CLASSES = tuple(c for c in (G.Gemma4TextAttention, getattr(GU, "Gemma4UnifiedTextAttention", None)) if c)

from kv_shared_decode import kv_shared_decode
from reference import RopeLayout, keys_from_v
from vllm_kv512 import guard

PAGE = 64


# ------------------------------------------------------------------------------------------------ state
class VCache:
    """Paged v-only cache of one producing layer (batch 1). Holds the producing layer's k_norm weight too."""

    def __init__(self, n_kv, head_dim, max_len, dtype, device, w):
        pages = math.ceil(max_len / PAGE)
        self.buf = torch.zeros(pages, PAGE, n_kv, head_dim, dtype=dtype, device=device)
        self.block_table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        self.len = 0
        self.w = w

    def append(self, v):                         # v: [T, n_kv, D]
        idx = torch.arange(self.len, self.len + v.shape[0], device=v.device)
        assert self.len + v.shape[0] <= self.buf.shape[0] * PAGE, "v cache full: raise max_len"
        self.buf[idx // PAGE, idx % PAGE] = v.to(self.buf.dtype)
        self.len += v.shape[0]

    def tokens(self):                            # [len, n_kv, D] (contiguous slots, block table is identity)
        return self.buf.flatten(0, 1)[: self.len]

    def used_bytes(self):
        return self.len * self.buf.shape[2] * self.buf.shape[3] * self.buf.element_size()


class State:
    mode = "hf"                                  # "hf" | "verify" | "lean"
    max_len = 0
    inv_freq = None
    layout = RopeLayout.HALF_SPLIT               # measured by verify_model
    vcaches = {}                                 # layer_idx -> VCache (producing layers)
    shared = {}                                  # layer_type -> VCache of the "store" layer (KV sharing)
    layer_err = []                               # (layer_idx, rel max err) per decode step, verify mode
    kernel_calls = 0

    @classmethod
    def reset(cls, mode, max_len):
        cls.mode, cls.max_len = mode, max_len
        cls.vcaches, cls.shared, cls.layer_err, cls.kernel_calls = {}, {}, [], 0


ORIG_FORWARD = {cls: cls.forward for cls in ATTN_CLASSES}


def _rope_fn(attn):
    return sys.modules[type(attn).__module__].apply_rotary_pos_emb


def _vcache_for(attn, n_kv, dtype, device):
    vc = State.vcaches.get(attn.layer_idx)
    if vc is None:
        vc = VCache(n_kv, attn.head_dim, State.max_len, dtype, device, attn.k_norm.weight)
        State.vcaches[attn.layer_idx] = vc
    return vc


def _kernel_attention(attn, q, vc):
    """q: [1, 1, Hq, D] (RoPE'd) -> attention output [1, 1, Hq*D] via the fused kernel."""
    seq_lens = torch.tensor([vc.len], dtype=torch.int32, device=q.device)
    o = kv_shared_decode(q[:, 0].contiguous(), vc.w, vc.buf, vc.block_table, seq_lens, State.inv_freq,
                         max_seq_len=vc.len, sm_scale=attn.scaling, layout=State.layout)
    State.kernel_calls += 1
    return o.reshape(1, 1, -1)


def _torch_attention_from_v(attn, q, vc):
    """Prefill path of the lean run: rebuild K = RoPE(w * v) for the cached tokens (reference.keys_from_v) and run
    causal SDPA. q: [1, Tq, Hq, D] are the LAST Tq positions of the vc.len cached ones (positions 0..L-1)."""
    L, Tq = vc.len, q.shape[1]
    v = vc.tokens()[None]                                                     # [1, L, Hkv, D]
    pos = torch.arange(L, device=q.device)[None, :, None]
    k = keys_from_v(v, vc.w, pos, State.inv_freq, State.layout).to(q.dtype)
    q_pos = torch.arange(L - Tq, L, device=q.device)[:, None]
    allowed = torch.arange(L, device=q.device)[None, :] <= q_pos               # [Tq, L]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       attn_mask=allowed, scale=attn.scaling, enable_gqa=True)
    return o.transpose(1, 2).reshape(1, Tq, -1)


def patched_forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                    shared_kv_states=None, cache=None, **kwargs):
    orig = ORIG_FORWARD[type(self)]
    if State.mode == "hf" or not self.use_alternative_attention:
        return orig(self, hidden_states, position_embeddings=position_embeddings,
                            attention_mask=attention_mask, shared_kv_states=shared_kv_states,
                            cache=cache, **kwargs)
    B, T, _ = hidden_states.shape
    assert B == 1, "this check runs batch size 1"
    cos, sin = position_embeddings
    q = self.q_proj(hidden_states).view(B, T, -1, self.head_dim)
    q = _rope_fn(self)(self.q_norm(q), cos, sin, unsqueeze_dim=2)     # [1, T, Hq, D]

    if self.is_kv_shared_layer:
        vc = State.shared[self.layer_type]
    else:
        raw = self.k_proj(hidden_states).view(B, T, -1, self.head_dim)
        v = self.v_norm(raw)                                                    # the only thing cached
        vc = _vcache_for(self, v.shape[2], v.dtype, v.device)
        vc.append(v[0])
        if self.store_full_length_kv:
            State.shared[self.layer_type] = vc

    if State.mode == "verify":
        hf_out, hf_w = orig(self, hidden_states, position_embeddings=position_embeddings,
                                    attention_mask=attention_mask, shared_kv_states=shared_kv_states,
                                    cache=cache, **kwargs)
        if T != 1:
            return hf_out, hf_w                                                 # prefill: stock HF
        ours = self.o_proj(_kernel_attention(self, q, vc))
        rel = ((ours.float() - hf_out.float()).abs().max() / hf_out.float().abs().max().clamp_min(1e-6))
        State.layer_err.append((self.layer_idx, rel.item()))
        return ours, None

    # lean: Hugging Face's cache is never given K/V for this layer
    if T == 1:
        out = _kernel_attention(self, q, vc)
    else:
        # cos/sin for all cached positions: during prefill the model computed them for positions 0..T-1
        out = _torch_attention_from_v(self, q, vc) if vc.len == T else None
        assert out is not None, "lean prefill expects the whole prompt in one forward pass"
    return self.o_proj(out), None


for _cls in ATTN_CLASSES:
    _cls.forward = patched_forward


# ------------------------------------------------------------------------------------------------ model
def load(args):
    if args.tiny_random:
        conf_cls = GU.Gemma4UnifiedTextConfig if args.tiny_random == "unified" else G.Gemma4TextConfig
        lm_cls = GU.Gemma4UnifiedForCausalLM if args.tiny_random == "unified" else G.Gemma4ForCausalLM
        cfg = conf_cls(
            vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=8,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, sliding_window=16,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                         "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            attention_k_eq_v=True, global_head_dim=512, num_global_key_value_heads=1,
            num_kv_shared_layers=2, hidden_size_per_layer_input=16, vocab_size_per_layer_input=512,
            final_logit_softcapping=30.0)
        torch.manual_seed(getattr(args, "seed", 0))
        model = lm_cls(cfg).eval()
        # Random init gives nearly flat logits (top-2 margins below fp16 rounding), so any rounding difference flips
        # the argmax. Scaling the tied embedding spreads the logits over several units, like a trained model's.
        with torch.no_grad():
            model.get_input_embeddings().weight.mul_(20.0)
        model = model.to(dtype=args.dtype, device=args.device)
        return model, None
    import importlib.util
    from transformers import AutoConfig, AutoTokenizer
    # pick the class from the checkpoint's config instead of guessing: multimodal checkpoints have a text_config
    import transformers
    cfg = AutoConfig.from_pretrained(args.model)
    # use exactly the class the checkpoint declares (e.g. Gemma4UnifiedForConditionalGeneration)
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    cls = getattr(transformers, arch, None) if arch else None
    if cls is None:
        cls = G.Gemma4ForConditionalGeneration if hasattr(cfg, "text_config") else G.Gemma4ForCausalLM
    print(f"checkpoint model_type: {cfg.model_type}, loading with {cls.__name__}")
    if importlib.util.find_spec("accelerate") is not None:
        model = cls.from_pretrained(args.model, dtype=args.dtype, device_map=args.device)
    else:
        print("note: `accelerate` not installed; loading into CPU RAM first, then moving to the device "
              "(pip install accelerate to load straight to the GPU)")
        model = cls.from_pretrained(args.model, dtype=args.dtype).to(args.device)
    # text-only check: keep the image/audio encoders in CPU RAM to leave GPU memory for the KV cache
    moved = []
    for name, mod in model.named_modules():
        if name.split(".")[-1] in ("embed_vision", "embed_audio", "vision_tower", "audio_tower") and mod is not None \
                and not any(name.startswith(m + ".") for m in moved):
            mod.to("cpu")
            moved.append(name)
    if moved and args.device == "cuda":
        torch.cuda.empty_cache()
        print(f"moved to CPU (unused for text): {', '.join(moved)}")
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
    except (OSError, ValueError) as e:
        print(f"note: no tokenizer ({type(e).__name__}); using random token ids")
        tok = None
    return model.eval(), tok


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def setup_rope(model):
    # find the global-layer RoPE frequencies by buffer name, not by class (class names vary across versions)
    found = [(n, b) for n, b in model.named_buffers()
             if n.endswith("full_attention_inv_freq") and "original" not in n and "vision" not in n]
    if not found:
        names = [n for n, _ in model.named_buffers() if "inv_freq" in n]
        raise RuntimeError(f"no 'full_attention_inv_freq' buffer in this transformers version; inv_freq buffers: "
                           f"{names}. Use the tested version: pip install transformers==5.24.1")
    name, inv = found[0]
    owner = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    scale = getattr(owner, "full_attention_attention_scaling", 1.0)
    assert float(scale) == 1.0, f"unexpected RoPE attention scaling {scale}"
    inv = inv.float()
    n_pairs = int((inv > 0).sum())
    assert torch.all(inv[:n_pairs] > 0) and torch.all(inv[n_pairs:] == 0), "unexpected p-RoPE layout"
    State.inv_freq = inv[:n_pairs].contiguous()
    State.rope_module = owner
    return n_pairs, inv.numel() * 2


def verify_model(model):
    """Fail closed: the loaded model's own RoPE, projections and norms must match the kernel's assumptions
    (vllm_kv512/guard.py). Raises guard.Unsupported with the reason otherwise."""
    guard.allowlist(text_config(model))
    rot = State.rope_module
    attns = [m for m in model.modules()
             if isinstance(m, ATTN_CLASSES) and m.use_alternative_attention and not m.is_kv_shared_layer]
    a0 = attns[0]
    w0 = a0.k_norm.weight
    rope_fn = _rope_fn(a0)

    def apply_rope(x, pos):
        cos, sin = rot(x[None], pos[None], "full_attention")
        return rope_fn(x[None, :, None, :], cos, sin, unsqueeze_dim=2)[0, :, 0, :]

    with torch.no_grad():
        State.layout = guard.check_rope(apply_rope, a0.head_dim, State.inv_freq.to(w0.device), w0.device, w0.dtype)
        for a in attns:
            def project_kv(x, a=a):
                raw = a.k_proj(x).view(x.shape[0], -1, a.head_dim)
                v = a.v_proj(x).view(x.shape[0], -1, a.head_dim) if a.v_proj is not None else raw
                return raw, v
            guard.check_k_eq_v(project_kv, a.k_norm, a.v_norm, a.k_norm.weight, a.k_proj.in_features,
                               a.k_norm.weight.device, a.k_norm.weight.dtype)
    return len(attns)


def prompt_ids(args, tok, device, vocab):
    if tok is None:
        g = torch.Generator().manual_seed(1)
        return torch.randint(3, vocab, (1, args.prompt_tokens), generator=g).to(device)
    if args.prompt_file:
        with open(args.prompt_file) as f:
            ids = tok(f.read(), return_tensors="pt").input_ids[:, : args.prompt_tokens]
        return ids.to(device)
    para = ("The history of computing is a story of trading one scarce resource for another. Early machines "
            "were limited by memory, later ones by bandwidth, and modern accelerators spend most of their "
            "time waiting for data rather than computing on it. ")
    ids = tok(para * (args.prompt_tokens // 30 + 2), return_tensors="pt").input_ids[:, : args.prompt_tokens]
    return ids.to(device)


def forward(model, ids, cache):
    kw = {"input_ids": ids, "use_cache": True, "logits_to_keep": 1}   # only the last position's logits
    if cache is not None:
        kw["cache"] = cache
    out = model(**kw)
    new_cache = getattr(out, "cache", None)
    if new_cache is None:
        new_cache = getattr(out, "past_key_values", None)
    return out.logits[0, -1].float(), new_cache


@torch.no_grad()
def decode(model, ids, n_new, mode, forced=None):
    """Greedy decode (or teacher-forced on `forced`). Returns tokens, per-step logits, peak mem, s/token, cache."""
    State.reset(mode, ids.shape[1] + n_new + 1)      # drops the previous run's v caches
    import gc
    gc.collect()
    sync = torch.cuda.synchronize if ids.is_cuda else (lambda: None)
    if ids.is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    logits, cache = forward(model, ids, None)
    toks, all_logits = [], []
    sync(); t0 = time.perf_counter()
    for step in range(n_new):
        all_logits.append(logits.cpu())
        nxt = forced[step] if forced is not None else int(logits.argmax())
        toks.append(nxt)
        logits, cache = forward(model, torch.tensor([[nxt]], device=ids.device), cache)
    sync()
    dt = (time.perf_counter() - t0) / max(1, n_new)
    peak = torch.cuda.max_memory_allocated() if ids.is_cuda else 0
    return toks, torch.stack(all_logits), peak, dt, cache


def hf_global_cache_bytes(cache, layer_ids):
    total = 0
    for i in layer_ids:
        try:
            layer = cache.layers[i]
            total += sum(t.numel() * t.element_size() for t in (layer.keys, layer.values) if t is not None)
        except (AttributeError, IndexError, TypeError):
            return None
    return total


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B")
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--prompt-file", help="text file to use as the prompt (default: a repeated built-in paragraph, "
                                          "which makes greedy decoding an easy copy task)")
    ap.add_argument("--tiny-random", nargs="?", const="gemma4", choices=["gemma4", "unified"],
                    help="CPU self-test with a tiny random model (gemma4 or gemma4_unified classes)")
    ap.add_argument("--seed", type=int, default=0, help="--tiny-random: weight-init seed")
    ap.add_argument("--sabotage-rope", action="store_true",
                    help="for tests: feed the kernel RoPE frequencies that are 1%% off; the check must then FAIL")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="cpu = Triton interpreter + fp16, for testing the plumbing on small checkpoints")
    args = ap.parse_args()
    if args.tiny_random:
        args.device = "cpu"
    if args.device == "cpu":
        args.dtype = torch.float16          # the Triton CPU interpreter computes bf16 dots incorrectly
        args.prompt_tokens, args.new_tokens = min(args.prompt_tokens, 70), min(args.new_tokens, 12)
    else:
        assert torch.cuda.is_available(), "needs a GPU (or use --tiny-random / --device cpu)"
        args.dtype = torch.bfloat16

    import transformers
    print(f"transformers {transformers.__version__}, torch {torch.__version__}"
          + ("" if transformers.__version__ == "5.24.1" else "   (tested with transformers 5.24.1)"))
    model, tok = load(args)
    tc = text_config(model)
    assert getattr(tc, "attention_k_eq_v", False), "this checkpoint does not use K=V global attention"
    attns = [m for m in model.modules() if isinstance(m, ATTN_CLASSES)]
    if not attns:
        kinds = sorted({type(m).__name__ for m in model.modules() if "Attention" in type(m).__name__})
        raise RuntimeError(f"no supported Gemma 4 text-attention modules found (patched: "
                           f"{[c.__name__ for c in ATTN_CLASSES]}; model has: {kinds})")
    kv_layers = [a for a in attns if a.use_alternative_attention]
    producing = [a for a in kv_layers if not a.is_kv_shared_layer]
    n_pairs, head_dim = setup_rope(model)
    try:
        n_verified = verify_model(model)
    except guard.Unsupported as e:
        print(f"REFUSED: this model does not fit the 512-value kernel's assumptions: {e}")
        return False
    print(f"load-time checks passed for {n_verified} global K=V layers (RoPE layout {State.layout.name})")
    if args.sabotage_rope:
        State.inv_freq = State.inv_freq * 1.01
    n_kv = producing[0].k_proj.out_features // producing[0].head_dim
    print(f"model: {args.model if not args.tiny_random else 'tiny random Gemma 4'}  |  layers: {len(attns)}, "
          f"global K=V layers: {len(kv_layers)} ({len(producing)} with their own cache), "
          f"global KV heads: {n_kv}, query heads: {tc.num_attention_heads}, head_dim: {head_dim}, "
          f"rotary pairs: {n_pairs}, attention scaling: {kv_layers[0].scaling}")
    if args.device == "cuda":
        weights = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        print(f"weights on GPU: {weights / 2**30:.2f} GiB of {total / 2**30:.1f} GiB")

    ids = prompt_ids(args, tok, args.device, tc.vocab_size)
    print(f"prompt: {ids.shape[1]} tokens, decoding {args.new_tokens} new tokens\n")

    # 1) stock Hugging Face
    hf_toks, hf_logits, hf_peak, hf_dt, hf_cache = decode(model, ids, args.new_tokens, "hf")
    hf_kv = hf_global_cache_bytes(hf_cache, [a.layer_idx for a in producing])
    del hf_cache

    # 2) kernel, teacher-forced on HF's tokens: layer check + logits check
    _, k_logits, _, _, k_cache = decode(model, ids, args.new_tokens, "verify", forced=hf_toks)
    del k_cache                                   # free its KV cache before the lean run (tight 24 GB GPUs)
    errs = [e for _, e in State.layer_err]
    calls = State.kernel_calls
    lp_hf, lp_k = F.log_softmax(hf_logits, -1), F.log_softmax(k_logits, -1)
    kl = (lp_hf.exp() * (lp_hf - lp_k)).sum(-1)
    agree = hf_logits.argmax(-1) == k_logits.argmax(-1)
    top1 = agree.float().mean().item()
    dlogit = (hf_logits - k_logits).abs().amax(-1)
    # near-ties: a step is decisive when HF's top-2 margin clearly exceeds that step's rounding noise (99.9th
    # percentile of |logit difference|); disagreements at near-ties are rounding, not a kernel error
    noise = (hf_logits - k_logits).abs().float().quantile(0.999, dim=-1)
    top2 = hf_logits.topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    decisive = margin > 4 * noise
    n_dec = int(decisive.sum())
    top1_dec = agree[decisive].float().mean().item() if n_dec else 1.0

    # 3) lean run: kernel only, no K/V for global layers in HF's cache; free-running greedy
    lean_toks, _, lean_peak, lean_dt, lean_cache = decode(model, ids, args.new_tokens, "lean")
    v_bytes = sum(vc.used_bytes() for vc in State.vcaches.values())
    lean_hf_global = hf_global_cache_bytes(lean_cache, [a.layer_idx for a in producing])
    del lean_cache
    same = next((i for i, (a, b) in enumerate(zip(hf_toks, lean_toks)) if a != b), len(hf_toks))
    # the run is identical to HF up to `same`, so HF's margin there tells whether the first divergence is a near-tie
    diverged_at_tie = same == len(hf_toks) or not bool(decisive[same])

    print("=== 1. layer check (kernel vs HF attention output, every global layer, every decode step)")
    print(f"    kernel calls: {calls}   max relative error: {max(errs):.2e}   mean: {sum(errs)/len(errs):.2e}")
    print("=== 2. end-to-end logits (teacher-forced on HF's tokens)")
    print(f"    top-1 agreement: {top1*100:.1f}%   mean KL(HF||kernel): {kl.mean():.2e}   max KL: {kl.max():.2e}"
          f"   max |dlogit|: {dlogit.max():.3f}")
    print(f"    decisive steps (HF top-2 margin > 4x rounding noise): {n_dec}/{len(agree)}, top-1 agreement on "
          f"them: {top1_dec*100:.1f}%")
    print("=== 3. free-running greedy decode, lean run (no global K/V in HF's cache)")
    print(f"    identical to stock HF for the first {same} of {len(hf_toks)} tokens"
          + ("" if same == len(hf_toks) else
             f" (first divergence at a {'near-tie' if diverged_at_tie else 'DECISIVE step'}: HF margin "
             f"{float(margin[same]):.3g}, rounding noise {float(noise[same]):.3g})"))
    if tok is not None:
        print(f"    HF    : {tok.decode(hf_toks[:40])!r}")
        print(f"    kernel: {tok.decode(lean_toks[:40])!r}")
    print("=== 4. memory: global-layer KV cache after the run (measured tensor bytes)")
    toks_total = ids.shape[1] + args.new_tokens
    per_tok = len(producing) * n_kv * head_dim * (2 if args.dtype != torch.float32 else 4)
    print(f"    stock HF  K+V (1024 values/token/head): "
          f"{(hf_kv / 2**20) if hf_kv is not None else float('nan'):9.2f} MiB   (expected {2*per_tok*toks_total/2**20:.2f})")
    print(f"    k_R + v   (640, arXiv:2611.23035):        {1.25*per_tok*toks_total/2**20:9.2f} MiB   (computed)")
    print(f"    this work v only (512):                 {v_bytes/2**20:9.2f} MiB   (measured)")
    print(f"    global K/V left in HF's cache during the lean run: "
          f"{(lean_hf_global or 0)/2**20:.2f} MiB (should be 0)")
    if args.device == "cuda":
        print(f"    peak GPU memory: stock HF {hf_peak/2**30:.3f} GiB, lean {lean_peak/2**30:.3f} GiB "
              f"(includes weights {weights/2**30:.2f} GiB and transient prefill buffers)")
        print(f"    decode time per token: stock HF {hf_dt*1e3:.1f} ms, lean {lean_dt*1e3:.1f} ms "
              f"(HF has no fast head_dim=512 path; not a kernel benchmark)")

    ok = max(errs) < 5e-2 and top1_dec >= 0.97 and kl.mean() < 1e-2 and diverged_at_tie \
        and (lean_hf_global or 0) == 0 and v_bytes > 0 and calls > 0
    print("\nRESULT:", "PASS" if ok else "CHECK THE NUMBERS ABOVE")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

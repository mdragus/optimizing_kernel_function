"""
Chat with a Gemma 4 K=V checkpoint whose global layers decode through the 512-value kernel.

Global K=V layers keep only a v cache (512 values per token per KV head) and decode with kv_shared_decode; Hugging
Face's cache holds no K/V for them. Sliding-window layers and the prompt prefill stay stock. Batch size 1; each turn
re-runs the whole conversation as the prompt.

    python chat.py                                   # interactive, google/gemma-4-12B-it, kernel on
    python chat.py --prompt "Explain RoPE in two sentences."
    python chat.py --stock --prompt "..."            # same, plain Hugging Face (for comparison)
    python chat.py --temperature 0.7 --top-p 0.95    # sample instead of greedy

Needs an NVIDIA GPU with ~24 GB for the 12B in bf16. `--device cpu` (Triton interpreter, fp16) exists only to test
the plumbing on tiny checkpoints; it is far too slow for a real model.
"""
import argparse
import sys
import time

import torch

import gemma4_e2e_check as E          # importing it wraps the Gemma 4 attention classes (no effect in "hf" mode)


def prompt_to_ids(tok, messages, device):
    """Chat template -> input ids [1, T]. Thinking is turned off where the template supports it."""
    if getattr(tok, "chat_template", None):
        out = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False)
        ids = out["input_ids"] if hasattr(out, "keys") else out
    else:
        ids = tok(messages[-1]["content"], return_tensors="pt").input_ids
    return ids.to(device)


def stop_ids(model, tok):
    ids = set()
    for src in (getattr(model, "generation_config", None), tok):
        e = getattr(src, "eos_token_id", None) if src is not None else None
        ids.update(e if isinstance(e, (list, tuple)) else [e] if e is not None else [])
    if tok is not None:
        for t in ("<end_of_turn>", "<turn|>", "<eos>"):
            tid = tok.convert_tokens_to_ids(t) if t in tok.get_vocab() else None
            if tid is not None:
                ids.add(tid)
    return ids


def sample(logits, temperature, top_p, gen):
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, -1)
    sorted_p, idx = probs.sort(descending=True)
    keep = sorted_p.cumsum(-1) - sorted_p < top_p               # smallest set with mass >= top_p
    sorted_p = sorted_p * keep
    choice = torch.multinomial(sorted_p / sorted_p.sum(), 1, generator=gen)
    return int(idx[choice])


@torch.no_grad()
def generate(model, tok, ids, args, stops, gen, global_layers, stream=True):
    E.State.reset("hf" if args.stock else "lean", ids.shape[1] + args.max_new_tokens + 1)
    logits, cache = E.forward(model, ids, None)
    out, printed = [], ""
    sync = torch.cuda.synchronize if ids.is_cuda else (lambda: None)
    sync(); t0 = time.perf_counter()
    for _ in range(args.max_new_tokens):
        nxt = sample(logits, args.temperature, args.top_p, gen)
        if nxt in stops:
            break
        out.append(nxt)
        if stream and tok is not None:
            text = tok.decode(out, skip_special_tokens=True)
            print(text[len(printed):], end="", flush=True)
            printed = text
        logits, cache = E.forward(model, torch.tensor([[nxt]], device=ids.device), cache)
    sync()
    dt = time.perf_counter() - t0
    hf_global = E.hf_global_cache_bytes(cache, global_layers)   # K/V Hugging Face holds for global layers
    del cache
    return out, dt, hf_global


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--prompt", help="ask one question and exit (default: interactive)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stock", action="store_true", help="plain Hugging Face attention, no kernel")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("no CUDA GPU found: the kernel needs an NVIDIA GPU (see --device cpu for plumbing tests)")
    args.dtype = torch.bfloat16 if args.device == "cuda" else torch.float16
    args.tiny_random = None

    model, tok = E.load(args)
    tc = E.text_config(model)
    if not getattr(tc, "attention_k_eq_v", False) and not args.stock:
        sys.exit(f"{args.model} does not use K=V global attention; the kernel does not apply (try --stock)")
    E.setup_rope(model)
    if not args.stock:
        try:
            n = E.verify_model(model)
        except E.guard.Unsupported as e:
            sys.exit(f"refusing to run the kernel on {args.model}: {e} (use --stock)")
        print(f"load-time checks passed for {n} global K=V layers")
    # global layers that own a cache (KV-sharing consumers reuse another layer's)
    global_layers = [m.layer_idx for m in model.modules()
                     if isinstance(m, E.ATTN_CLASSES) and not m.is_sliding and not m.is_kv_shared_layer]
    stops = stop_ids(model, tok)
    gen = torch.Generator().manual_seed(args.seed)
    print(f"{args.model}: {'stock Hugging Face' if args.stock else '512-value kernel on global layers'}"
          f"{', greedy' if args.temperature <= 0 else f', temperature {args.temperature}, top-p {args.top_p}'}")

    def answer(messages):
        ids = prompt_to_ids(tok, messages, args.device) if tok is not None else \
            torch.randint(3, tc.vocab_size, (1, 16), generator=gen).to(args.device)
        out, dt, hf_global = generate(model, tok, ids, args, stops, gen, global_layers)
        if tok is None:
            print(out, end="")
        mib = lambda b: "n/a" if b is None else f"{b / 2**20:.2f} MiB"
        if args.stock:
            cache_info = f"global-layer cache: {mib(hf_global)} of K+V in Hugging Face's cache"
        else:
            v = sum(vc.used_bytes() for vc in E.State.vcaches.values())
            cache_info = f"global-layer cache: {mib(v)} of v only (Hugging Face's cache holds {mib(hf_global)})"
        print(f"\n[{len(out)} tokens, {len(out) / max(dt, 1e-9):.1f} tok/s, prompt {ids.shape[1]} tokens; "
              f"{cache_info}]")
        return tok.decode(out, skip_special_tokens=True) if tok is not None else ""

    if args.prompt:
        answer([{"role": "user", "content": args.prompt}])
        return
    print("Type a message (empty line or Ctrl-D to quit, /reset to clear the conversation).")
    messages = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except EOFError:
            break
        if not line:
            break
        if line == "/reset":
            messages = []
            print("(conversation cleared)")
            continue
        messages.append({"role": "user", "content": line})
        print("model> ", end="", flush=True)
        messages.append({"role": "assistant", "content": answer(messages)})


if __name__ == "__main__":
    main()

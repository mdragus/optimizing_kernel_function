"""
Stock vLLM vs vLLM with the 512-value plugin: same model, same fixed KV memory pool (GPU needed).

Each configuration runs in its own process (vLLM reads plugins and settings at start-up). Reported:
  - plugin status: global layers verified / disabled by the load-time checks (from vLLM's log),
  - KV capacity: tokens that fit in the pool and max concurrency, from vLLM's own log line,
  - correctness: greedy chat answers of both; where they diverge, stock's top-2 log-prob margin at that token tells
    whether it was a near-tie (rounding) or a real difference,
  - decode speed: batch of prompts timed twice, prompt-only (1 output token) and prompt + N tokens, prefix caching
    off; the difference is pure decode time. (The plugin's prefill path is a slow fallback, so total time is not a
    fair comparison; decode is what the kernel serves.)

    pip install -e .            # registers the plugin entry point (inert unless GEMMA4_KV512=1)
    python vllm_compare.py --model google/gemma-4-12B-it
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

PROMPTS = [
    "Explain rotary position embeddings in two sentences.",
    "What is a KV cache in a transformer, and why does it grow with context length?",
    "Write a haiku about GPU memory bandwidth.",
    "List three differences between prefill and decode in LLM inference.",
]
FILLER = ("Modern accelerators spend most of their time waiting for data rather than computing on it, so the cost "
          "of serving a language model is set by how many bytes each step must read. ")
CAPACITY_RE = re.compile(r"KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: "
                         r"([\d.]+)x")
NEAR_TIE_NATS = 0.2          # a divergence where stock's top-2 log-probs differ by less than this is a near-tie


def add_args(ap):
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--kv-cache-gib", type=float, default=0.6, help="fixed KV pool for both runs")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--answer-tokens", type=int, default=96, help="greedy chat answer length (correctness)")
    ap.add_argument("--batch", type=int, default=2, help="prompts in the decode-speed batch")
    ap.add_argument("--context-tokens", type=int, default=512, help="prompt length for the decode-speed batch")
    ap.add_argument("--decode-tokens", type=int, default=128, help="tokens generated per prompt when timing decode")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.97)
    return ap


def _top2_margin(step_logprobs):
    """Top-2 log-prob gap at one generated position (dict token_id -> Logprob, as vLLM returns it)."""
    try:
        vals = sorted((lp.logprob for lp in step_logprobs.values()), reverse=True)
    except AttributeError:
        return None
    return vals[0] - vals[1] if len(vals) >= 2 else None


def child(args):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=args.model, dtype="bfloat16", enforce_eager=True, max_model_len=args.max_model_len,
              max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
              kv_cache_memory_bytes=int(args.kv_cache_gib * 2**30), enable_prefix_caching=False,
              gpu_memory_utilization=args.gpu_memory_utilization, language_model_only=True, seed=0)
    res = {}
    # warm-up: compiles the Triton kernels and uses up the runtime check's initial always-on steps
    llm.generate(["Hello"], SamplingParams(max_tokens=40, ignore_eos=True), use_tqdm=False)

    # correctness: greedy chat answers with top-2 log-probs
    msgs = [[{"role": "user", "content": p}] for p in PROMPTS]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=args.answer_tokens, logprobs=2),
                    use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    res["texts"] = [o.outputs[0].text for o in outs]
    res["token_ids"] = [list(o.outputs[0].token_ids) for o in outs]
    res["margins"] = [[_top2_margin(s) for s in (o.outputs[0].logprobs or [])] for o in outs]

    # decode speed: prompt-only vs prompt + N tokens (same prompts, prefix caching off)
    tok = llm.get_tokenizer()
    base = tok.encode(FILLER * (args.context_tokens // 20 + 2), add_special_tokens=False)
    prompts = [TokensPrompt(prompt_token_ids=([i + 10] + base)[: args.context_tokens]) for i in range(args.batch)]
    timings = {}
    for name, n in (("prompt_only", 1), ("prompt_and_decode", args.decode_tokens)):
        sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        llm.generate(prompts, sp, use_tqdm=False)                      # one untimed pass per shape
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        timings[name] = time.perf_counter() - t0
    decode_s = timings["prompt_and_decode"] - timings["prompt_only"]
    res["decode_tok_s"] = args.batch * (args.decode_tokens - 1) / decode_s if decode_s > 0 else float("nan")
    res["decode_ms_per_step"] = 1e3 * decode_s / (args.decode_tokens - 1)
    res["timings"] = timings
    print("RESULT " + json.dumps(res), flush=True)


def child_cmd(args):
    """Forward only this script's own options (callers such as check_4090.py add options of their own)."""
    own = {a.dest for a in add_args(argparse.ArgumentParser())._actions if a.dest != "help"}
    cmd = [sys.executable, os.path.abspath(__file__), "--child"]
    for k, v in vars(args).items():
        if k in own and v is not None:
            cmd += [f"--{k.replace('_', '-')}", str(v)]
    return cmd


def run(mode, args):
    """Runs one configuration ("stock" or "kv512") in a fresh process; returns its results."""
    env = dict(os.environ, GEMMA4_KV512="1" if mode == "kv512" else "0")
    p = subprocess.run(child_cmd(args), env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"{mode} run failed (exit {p.returncode}); last lines of its log:\n"
                           + "\n".join(log.splitlines()[-40:]))
    res = json.loads(next(l for l in p.stdout.splitlines() if l.startswith("RESULT "))[7:])
    cap = CAPACITY_RE.search(log)
    res["kv_tokens"] = int(cap.group(1).replace(",", "")) if cap else None
    res["concurrency"] = float(cap.group(3)) if cap else None
    res["verified_layers"] = log.count("verified; stores v only")
    res["disabled"] = [l.strip() for l in log.splitlines() if "KV512 disabled for" in l or "KV512 stays off" in l]
    return res


def compare_answers(stock, kv):
    """Per prompt: identical, diverged at a near-tie, or diverged at a decisive token."""
    rows = []
    for a, b, margins in zip(stock["token_ids"], kv["token_ids"], stock["margins"]):
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if d is None and len(a) == len(b):
            rows.append(("identical", None, None))
        else:
            d = d if d is not None else min(len(a), len(b))
            m = margins[d] if d < len(margins) else None
            rows.append(("near-tie" if (m is not None and m < NEAR_TIE_NATS) else "DECISIVE", d, m))
    return rows


def main():
    ap = add_args(argparse.ArgumentParser())
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    stock, kv = run("stock", args), run("kv512", args)
    print(f"model {args.model}, KV pool {args.kv_cache_gib} GiB, eager mode\n")
    print(f"plugin: {kv['verified_layers']} global layers verified" + "".join(f"\n  {l}" for l in kv["disabled"]))
    if stock["kv_tokens"] and kv["kv_tokens"]:
        print(f"KV capacity: stock {stock['kv_tokens']:,} tokens ({stock['concurrency']:.2f}x)  |  512-value "
              f"{kv['kv_tokens']:,} tokens ({kv['concurrency']:.2f}x)  ->  {kv['kv_tokens'] / stock['kv_tokens']:.2f}x")
    for p, (status, d, m), a, b in zip(PROMPTS, compare_answers(stock, kv), stock["texts"], kv["texts"]):
        extra = "" if d is None else f" at token {d} (stock top-2 margin {m if m is None else round(m, 3)} nats)"
        print(f"\n> {p}\n  [{status}{extra}]\n  stock : {a[:160]!r}\n  kv512 : {b[:160]!r}")
    print(f"\ndecode: stock {stock['decode_tok_s']:.1f} tok/s ({stock['decode_ms_per_step']:.1f} ms/step)  |  "
          f"512-value {kv['decode_tok_s']:.1f} tok/s ({kv['decode_ms_per_step']:.1f} ms/step)")


if __name__ == "__main__":
    main()

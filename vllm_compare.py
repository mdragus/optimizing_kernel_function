"""
Stock vLLM vs vLLM with the 512-value plugin, same model, same fixed KV memory pool (GPU needed).

Runs each configuration in its own process (vLLM reads plugins and config at start-up) and reports:
  - whether the plugin was active (how many global layers it took over),
  - KV capacity from vLLM's own log line: tokens that fit in the pool and max concurrency,
  - greedy answers of both, token-identical or not,
  - wall time for the batch (eager mode; the plugin's prefill path is a slow correctness-first fallback, so this
    is NOT a speed result yet).

    pip install -e .            # registers the plugin entry point (inert unless GEMMA4_KV512=1)
    python vllm_compare.py --model google/gemma-4-12B-it --kv-cache-gib 1.0
"""
import argparse
import json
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
CAPACITY_RE = re.compile(r"KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: "
                         r"([\d.]+)x")


def child(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", enforce_eager=True, max_model_len=args.max_model_len,
              max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
              kv_cache_memory_bytes=int(args.kv_cache_gib * 2**30),
              gpu_memory_utilization=args.gpu_memory_utilization, language_model_only=True, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    msgs = [[{"role": "user", "content": p}] for p in PROMPTS]
    t0 = time.perf_counter()
    outs = llm.chat(msgs, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    dt = time.perf_counter() - t0
    print("RESULT " + json.dumps({"seconds": dt, "texts": [o.outputs[0].text for o in outs],
                                  "token_ids": [list(o.outputs[0].token_ids) for o in outs]}), flush=True)


def run(mode, args):
    env = dict(os.environ, GEMMA4_KV512="1" if mode == "kv512" else "0")
    cmd = [sys.executable, __file__, "--child"] + sys.argv[1:]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode != 0:
        print(f"--- {mode} run failed (exit {p.returncode}); last lines of its log:\n" + "\n".join(log.splitlines()[-40:]))
        sys.exit(1)
    res = json.loads(next(l for l in p.stdout.splitlines() if l.startswith("RESULT "))[7:])
    cap = CAPACITY_RE.search(log)
    res["kv_tokens"] = int(cap.group(1).replace(",", "")) if cap else None
    res["concurrency"] = float(cap.group(3)) if cap else None
    res["kv512_layers"] = log.count("stores v only")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--kv-cache-gib", type=float, default=1.0, help="fixed KV pool for both runs")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)

    stock, kv = run("stock", args), run("kv512", args)
    print(f"model {args.model}, KV pool {args.kv_cache_gib} GiB, max_model_len {args.max_model_len}, eager mode\n")
    print(f"plugin active: {kv['kv512_layers']} global layers store v only (stock run: {stock['kv512_layers']})")
    if stock["kv_tokens"] and kv["kv_tokens"]:
        print(f"KV capacity:   stock {stock['kv_tokens']:,} tokens ({stock['concurrency']:.2f}x concurrency)  |  "
              f"512-value {kv['kv_tokens']:,} tokens ({kv['concurrency']:.2f}x)  ->  "
              f"{kv['kv_tokens'] / stock['kv_tokens']:.2f}x the tokens in the same memory")
    else:
        print("KV capacity:   vLLM's capacity log line not found (format may differ in this vLLM version)")
    same = [a == b for a, b in zip(stock["token_ids"], kv["token_ids"])]
    print(f"greedy answers token-identical: {sum(same)}/{len(same)}")
    for p, a, b, s in zip(PROMPTS, stock["texts"], kv["texts"], same):
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        print(f"\n> {p}\n  stock : {a[:200]!r}\n  kv512 : {b[:200]!r}" + ("" if s else f"\n  (differs from char {first_diff})"))
    print(f"\nwall time for the batch: stock {stock['seconds']:.1f}s, kv512 {kv['seconds']:.1f}s "
          "(not a speed result: the plugin's prefill path is a slow fallback)")


if __name__ == "__main__":
    main()

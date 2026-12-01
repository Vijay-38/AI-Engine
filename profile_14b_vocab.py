"""
Resume-Safe 100-Question 14B Empirical Vocabulary Profiler
=========================================================
Queries the authentic 14B model across 100 diverse coding, algorithmic, systems,
math, and technical Q&A prompts to capture the real BPE token distribution that
the 14B model actually emits.

Checkpoints after every single question into `data/tiers/learned_14b_common.json`,
measuring how quickly cumulative coverage saturates as more questions complete.

Usage:
    python profile_14b_vocab.py --backend auto --limit 10 --max-tokens 80 --threads 8
    python profile_14b_vocab.py --status
    python profile_14b_vocab.py --reset
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.hardware import enable_all_cpu_cores
from core.tokenizer import get_tokenizer
from core.usage_tiers import UsageTierEngine, LEARNED_14B_FILE


QUESTIONS_100: List[Tuple[str, str]] = [
    # --- 1. Python & Data Structures (1-20) ---
    ("python", "Write a Python function to reverse a singly linked list in-place."),
    ("python", "Implement a thread-safe LRU cache in Python with O(1) get and put."),
    ("python", "Write a Python generator to flatten an arbitrarily nested list."),
    ("python", "Implement a trie (prefix tree) in Python supporting insert and starts_with."),
    ("python", "Write a Python decorator that retries a failing function with exponential backoff."),
    ("python", "Implement a min-heap priority queue in Python without using heapq."),
    ("python", "Write a Python context manager class to measure elapsed wall-clock time."),
    ("python", "Merge k sorted lists in Python and analyze its time complexity."),
    ("python", "Write a Python function to detect a cycle in a directed graph using DFS."),
    ("python", "Implement union-find with path compression and union by rank in Python."),
    ("python", "Write a Python function to validate balanced parentheses, brackets, and braces."),
    ("python", "Explain Python GIL and compare threading vs multiprocessing for CPU tasks."),
    ("python", "Write a Python function to serialize and deserialize a binary tree."),
    ("python", "Implement a sliding window maximum in Python in O(n) time."),
    ("python", "Write a Python dataclass with custom validation in __post_init__."),
    ("python", "Find the kth largest element in an unsorted list in Python using quickselect."),
    ("python", "Write an async Python coroutine that fetches multiple items with bounded concurrency."),
    ("python", "Implement topological sort (Kahn's algorithm) in Python for task scheduling."),
    ("python", "Write a Python function to transpose and rotate an NxN matrix 90 degrees in-place."),
    ("python", "Explain Python descriptors and how @property works under the hood."),

    # --- 2. Algorithms & Problem Solving (21-40) ---
    ("algorithms", "Write an in-place quicksort in Python with explanation."),
    ("algorithms", "Implement binary search variants: lower_bound and upper_bound."),
    ("algorithms", "Solve the 0/1 knapsack problem using space-optimized dynamic programming."),
    ("algorithms", "Implement Dijkstra's shortest path algorithm using a priority queue."),
    ("algorithms", "Compute the longest increasing subsequence in O(n log n) time."),
    ("algorithms", "Find all strongly connected components using Kosaraju's or Tarjan's algorithm."),
    ("algorithms", "Solve the coin change minimum coins problem with bottom-up DP."),
    ("algorithms", "Implement KMP substring search with prefix table construction."),
    ("algorithms", "Find the lowest common ancestor of two nodes in a binary tree."),
    ("algorithms", "Solve N-Queens using backtracking and explain pruning."),
    ("algorithms", "Compute Levenshtein edit distance between two strings with DP."),
    ("algorithms", "Implement merge sort on an array and explain why it is stable."),
    ("algorithms", "Find the maximum subarray sum using Kadane's algorithm."),
    ("algorithms", "Implement Floyd-Warshall all-pairs shortest path algorithm."),
    ("algorithms", "Check if a graph is bipartite using BFS coloring."),
    ("algorithms", "Implement a segment tree supporting range sum queries and point updates."),
    ("algorithms", "Find the median of two sorted arrays in O(log(min(m, n))) time."),
    ("algorithms", "Solve word break using memoization or tabulation."),
    ("algorithms", "Implement Boyer-Moore majority vote algorithm with proof sketch."),
    ("algorithms", "Compute modular exponentiation (a^b mod m) iteratively in O(log b)."),

    # --- 3. Systems, C++, Databases & Debugging (41-60) ---
    ("systems", "Explain CPU L1/L2/L3 cache locality and why row-major traversal is faster."),
    ("systems", "Write a C++ AVX2 loop that computes the dot product of two float arrays."),
    ("systems", "Explain memory-mapped files (mmap) and when page thrashing occurs."),
    ("systems", "Write an SQL query using window functions to rank top 3 salaries per department."),
    ("systems", "Compare B-Tree and LSM-Tree storage engines for write-heavy databases."),
    ("systems", "Explain mutex vs atomic compare-and-swap (CAS) in lock-free programming."),
    ("systems", "Write a Python script that parses a large log file in chunks without high RAM."),
    ("systems", "Explain virtual memory, page faults, and TLB misses."),
    ("systems", "Compare TCP congestion control vs UDP for real-time telemetry."),
    ("systems", "Diagnose and fix a Python memory leak caused by circular references or globals."),
    ("systems", "Explain HTTP/2 multiplexing vs HTTP/1.1 head-of-line blocking."),
    ("systems", "Write a thread-safe producer-consumer ring buffer in C++ or Python."),
    ("systems", "Explain database ACID properties and repeatable-read isolation anomalies."),
    ("systems", "Compare stack vs heap allocation overhead in C++ and Rust."),
    ("systems", "Write a bash/PowerShell one-liner strategy to profile high CPU threads."),
    ("systems", "Explain why OpenMP false sharing degrades multi-core speedup and how to pad."),
    ("systems", "Design a rate limiter using the token bucket algorithm."),
    ("systems", "Explain copy-on-write (CoW) semantics in OS fork() and persistent data structures."),
    ("systems", "Optimize an SQL query suffering from a full table scan on a composite key."),
    ("systems", "Explain SIMD vectorization alignment requirements and tail-loop handling."),

    # --- 4. Math, ML & Data Science (61-80) ---
    ("ml_math", "Explain int4/int2 block quantization scales and zero-points in LLMs."),
    ("ml_math", "Implement numerically stable softmax and cross-entropy loss in Python/NumPy."),
    ("ml_math", "Derive backpropagation through a linear layer y = xW^T + b."),
    ("ml_math", "Explain KV cache memory sizing for grouped-query attention (GQA)."),
    ("ml_math", "Implement speculative decoding verification math (draft vs target logits)."),
    ("ml_math", "Explain cosine similarity vs dot product for embedding retrieval."),
    ("ml_math", "Compute eigenvalues and PCA dimensionality reduction steps cleanly."),
    ("ml_math", "Explain RMSNorm vs LayerNorm in transformer blocks."),
    ("ml_math", "Implement SwiGLU activation and show tensor shapes for gate, up, down projections."),
    ("ml_math", "Explain RoPE (Rotary Position Embedding) intuition and relative position property."),
    ("ml_math", "Write a Python implementation of k-means clustering from scratch."),
    ("ml_math", "Explain gradient clipping by norm vs by value."),
    ("ml_math", "Compute Bayes' theorem on a medical false-positive test example."),
    ("ml_math", "Explain precision, recall, F1 score, and PR-AUC for imbalanced classes."),
    ("ml_math", "Implement gradient descent for ridge regression (L2 regularization)."),
    ("ml_math", "Explain attention complexity O(N^2 d) and FlashAttention tiling."),
    ("ml_math", "Write a Monte Carlo estimator for pi in Python."),
    ("ml_math", "Explain perplexity and how cross-entropy relates to token bits."),
    ("ml_math", "Implement BPE tokenization merge rules conceptually in Python."),
    ("ml_math", "Explain bias-variance tradeoff with polynomial regression examples."),

    # --- 5. Practical Q&A, Architecture & General Explanations (81-100) ---
    ("general", "Compare REST, gRPC, and GraphQL for microservices communication."),
    ("general", "Explain event-driven architecture and dead-letter queues concisely."),
    ("general", "List clean practices for designing idempotent payment APIs."),
    ("general", "Explain how consistent hashing minimizes key redistribution across nodes."),
    ("general", "Describe circuit breaker states (closed, open, half-open) with an example."),
    ("general", "Compare Docker containers vs virtual machines in resource overhead."),
    ("general", "Explain TLS 1.3 handshake steps in plain technical language."),
    ("general", "How does DNS resolution flow from browser cache to authoritative nameserver?"),
    ("general", "Explain zero-downtime blue-green vs canary deployments."),
    ("general", "Summarize how Git stores commits, trees, and blobs internally."),
    ("general", "Explain common XSS and CSRF vulnerabilities and how to prevent them."),
    ("general", "Compare SQLite WAL mode vs rollback journal mode for concurrent reads."),
    ("general", "Write a clean Python CLI argument parser using argparse with subcommands."),
    ("general", "Explain semantic versioning (MAJOR.MINOR.PATCH) rules clearly."),
    ("general", "How do bloom filters work and what causes false positives?"),
    ("general", "Explain CAP theorem tradeoffs between CP and AP distributed stores."),
    ("general", "Compare JSON, MessagePack, and Protocol Buffers for serialization size."),
    ("general", "Explain how write-ahead logging (WAL) guarantees crash recovery."),
    ("general", "Give a clear checklist for reviewing Python code for edge cases and readability."),
    ("general", "Summarize tradeoffs between monoliths and modular microservices."),
]


def print_status(usage_engine: UsageTierEngine, tokenizer) -> None:
    """Display current learned 14B vocabulary stats and top most frequent tokens."""
    meta = usage_engine.load_learned_14b_common()
    counts = usage_engine.learned_14b_counts
    completed = meta.get("completed_indices", [])
    per_q = meta.get("per_question_stats", [])
    total_obs = meta.get("total_tokens_observed", 0)

    print("=" * 84)
    print("  14B EMPIRICAL VOCABULARY PROFILE STATUS")
    print("=" * 84)
    print(f"• Profile File:          {LEARNED_14B_FILE}")
    print(f"• Completed Questions:   {len(completed)} / {len(QUESTIONS_100)}")
    print(f"• Total Tokens Observed: {total_obs:,}")
    print(f"• Unique 14B Tokens:     {len(counts):,}")
    print(f"• Tier 1 Promoted Size:  {len(usage_engine.t1_core):,} tokens")

    if per_q:
        recent = per_q[-5:]
        print("\nRecent Question Checkpoints:")
        for item in recent:
            print(
                f"  Q{item.get('index', 0) + 1:>3} [{item.get('category', ''):<10}] "
                f"prior-coverage={item.get('prior_coverage_pct', 0.0):5.1f}% | "
                f"+{item.get('new_tokens', 0):>3} new | "
                f"total_unique={item.get('cumulative_unique', 0):>5} | "
                f"{item.get('tok_per_sec', 0.0):.2f} tok/s"
            )

    if counts:
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
        print("\nTop 25 Most Frequent Empirical 14B Tokens:")
        for rank, (tid, cnt) in enumerate(top, 1):
            piece = tokenizer.decode([tid]) if hasattr(tokenizer, "decode") else str(tid)
            pct = (cnt / max(total_obs, 1)) * 100.0
            print(f"  {rank:>2}. id={tid:<6} count={cnt:>5} ({pct:4.1f}%) text={repr(piece)}")
    print("=" * 84)


def run_speculative_question(
    prompt: str,
    max_tokens: int,
    port: int,
    tokenizer,
) -> Tuple[List[int], float, float]:
    """Run one question against the independent native C++ speculative server."""
    chatml_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    payload = json.dumps({
        "prompt": chatml_prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "stop": ["<|im_end|>"],
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    elapsed = max(time.perf_counter() - t0, 1e-6)
    content = data.get("content", "")
    gen_ids = tokenizer.encode(content) if content else []
    tokens_predicted = int(data.get("tokens_predicted", len(gen_ids)))
    tok_s = max(len(gen_ids), tokens_predicted) / elapsed
    return gen_ids, elapsed, tok_s


def run_myai_question(
    engine,
    prompt: str,
    max_tokens: int,
    tokenizer,
) -> Tuple[List[int], float, float]:
    """Run one question directly through UnifiedForwardEngine (.myai)."""
    chatml_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    t0 = time.perf_counter()
    chunks: List[str] = []
    for chunk in engine.stream_tokens_text(
        chatml_prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        tokenizer=tokenizer,
    ):
        chunks.append(chunk)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    text = "".join(chunks)
    gen_ids = tokenizer.encode(text) if text else []
    return gen_ids, elapsed, len(gen_ids) / elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="100-Question 14B Empirical Vocabulary Profiler")
    parser.add_argument("--backend", choices=["auto", "speculative", "myai"], default="auto",
                        help="Inference backend ('auto' prefers fast C++ speculative llama-server).")
    parser.add_argument("--myai", type=str, default="model_14b_optimized.myai",
                        help="Path to unified .myai model when using 'myai' backend.")
    parser.add_argument("--limit", type=int, default=100,
                        help="Max uncompleted questions to run in this session (default: 100).")
    parser.add_argument("--max-tokens", type=int, default=120,
                        help="Tokens per question (default: 120).")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads (default: all physical cores).")
    parser.add_argument("--reset", action="store_true",
                        help="Reset learned_14b_common.json before starting.")
    parser.add_argument("--status", action="store_true",
                        help="Print current empirical 14B vocabulary coverage and exit.")
    args = parser.parse_args()

    active_cores = args.threads if args.threads else enable_all_cpu_cores()
    tokenizer = get_tokenizer()
    usage_engine = UsageTierEngine.get_instance()

    if args.reset:
        if os.path.exists(LEARNED_14B_FILE):
            os.remove(LEARNED_14B_FILE)
        usage_engine.load_learned_14b_common()
        print(f"[*] Cleared {LEARNED_14B_FILE}.")

    if args.status:
        print_status(usage_engine, tokenizer)
        return 0

    meta = usage_engine.load_learned_14b_common()
    completed_set = set(meta.get("completed_indices", []))
    pending = [(idx, cat, q) for idx, (cat, q) in enumerate(QUESTIONS_100) if idx not in completed_set]

    if not pending:
        print("[+] All 100 questions are already completed!")
        print_status(usage_engine, tokenizer)
        return 0

    batch = pending[: max(args.limit, 1)]
    print("=" * 84)
    print(f"  14B VOCABULARY PROFILER: Running {len(batch)} / {len(pending)} remaining questions")
    print(f"  Completed so far: {len(completed_set)} / {len(QUESTIONS_100)} | Threads: {active_cores} | Max tokens/Q: {args.max_tokens}")
    print("=" * 84)

    backend_mode = args.backend
    started_server = False
    engine = None
    port = 11435

    if backend_mode in ("auto", "speculative"):
        from core.native_backend import (
            INDEPENDENT_PORT,
            is_backend_healthy,
            start_independent_runner,
            stop_independent_runner,
        )
        from core.generator import HF_14B_Q2_MODEL

        port = INDEPENDENT_PORT
        if is_backend_healthy(port):
            backend_mode = "speculative"
            print(f"[*] Reusing healthy Speculative C++ engine on port {port}.")
        else:
            print(f"[*] Starting Speculative C++ engine ({HF_14B_Q2_MODEL} + qwen2.5-coder:0.5b)...")
            url = start_independent_runner(
                HF_14B_Q2_MODEL,
                port=port,
                ctx_size=512,
                threads=active_cores,
                draft_model="qwen2.5-coder:0.5b",
            )
            if url:
                backend_mode = "speculative"
                started_server = True
            elif backend_mode == "speculative":
                print("[Error] Failed to start speculative C++ runner.")
                return 1
            else:
                print("[!] Speculative runner unavailable; falling back to UnifiedForwardEngine (.myai).")
                backend_mode = "myai"

    if backend_mode == "myai":
        from core.unified_model import UnifiedForwardEngine

        engine = UnifiedForwardEngine(args.myai, max_context=512, threads=active_cores)

    try:
        for step_num, (q_idx, category, question) in enumerate(batch, 1):
            prior_vocab = set(usage_engine.learned_14b_set)
            if backend_mode == "speculative":
                gen_ids, elapsed, tok_s = run_speculative_question(
                    question, args.max_tokens, port, tokenizer
                )
            else:
                gen_ids, elapsed, tok_s = run_myai_question(
                    engine, question, args.max_tokens, tokenizer
                )

            covered_before = sum(1 for tid in gen_ids if tid in prior_vocab)
            new_toks = len({tid for tid in gen_ids if tid >= 0 and tid not in prior_vocab})
            cum_unique_est = len(prior_vocab) + new_toks
            total_gen = len(gen_ids)
            coverage_pct = (covered_before / max(total_gen, 1)) * 100.0

            q_meta = {
                "index": q_idx,
                "category": category,
                "prompt": question,
                "generated_tokens": total_gen,
                "covered_before": covered_before,
                "prior_coverage_pct": round(coverage_pct, 2),
                "new_tokens": new_toks,
                "cumulative_unique": cum_unique_est,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(tok_s, 2),
            }
            updated = usage_engine.record_14b_tokens(gen_ids, question_meta=q_meta)
            new_toks = updated.get("newly_discovered", new_toks)
            cum_unique = updated.get("unique_token_count", cum_unique_est)
            print(
                f"[{step_num:>2}/{len(batch)} | Q{q_idx + 1:>3} | {category:<10}] "
                f"tokens={total_gen:>3} | prior-14B-cov={coverage_pct:5.1f}% | "
                f"+{new_toks:>3} new -> unique={cum_unique:>5} | "
                f"{elapsed:5.1f}s ({tok_s:4.2f} tok/s)"
            )
    finally:
        if started_server:
            from core.native_backend import stop_independent_runner
            stop_independent_runner()
        if engine is not None:
            engine.close()

    print()
    print_status(usage_engine, tokenizer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

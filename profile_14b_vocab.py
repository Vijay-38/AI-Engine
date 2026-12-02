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
from core.eagle_head import CORPUS_14B_FILE


def append_corpus_record(q_idx: int, category: str, prompt: str, gen_ids: List[int]) -> None:
    """Append sequential (prompt, generated_token_ids) sample to corpus_14b.jsonl for EAGLE training."""
    if not gen_ids:
        return
    try:
        os.makedirs(os.path.dirname(CORPUS_14B_FILE), exist_ok=True)
        rec = {
            "index": int(q_idx),
            "category": category,
            "prompt": prompt,
            "token_ids": [int(t) for t in gen_ids],
        }
        with open(CORPUS_14B_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


QUESTIONS_BANK: List[Tuple[str, str]] = [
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

    # --- 6. Web Backend, APIs & Databases (101-140) ---
    ("web_api", "Write a FastAPI endpoint with Pydantic validation and proper HTTP error codes."),
    ("web_api", "Explain JWT access tokens vs refresh tokens and secure storage practices."),
    ("web_api", "Compare offset pagination vs cursor-based pagination in SQL APIs."),
    ("web_api", "Write a Python SQLite snippet using parameterized queries to prevent SQL injection."),
    ("web_api", "Explain how CORS preflight OPTIONS requests work in browsers."),
    ("web_api", "Implement a webhook signature verifier using HMAC-SHA256 in Python."),
    ("web_api", "Compare WebSockets, Server-Sent Events (SSE), and long polling."),
    ("web_api", "Design a database schema for a multi-tenant SaaS application with role-based access."),
    ("web_api", "Explain N+1 query problems in ORMs and how eager loading fixes them."),
    ("web_api", "Write an SQL CTE query to compute running totals and month-over-month growth."),
    ("web_api", "Explain optimistic vs pessimistic locking in PostgreSQL transactions."),
    ("web_api", "Implement exponential backoff with jitter for HTTP client retries in Python."),
    ("web_api", "Explain Redis cache-aside vs write-through caching strategies and cache stampede prevention."),
    ("web_api", "Write a GraphQL schema and resolver overview for a blog with comments."),
    ("web_api", "Explain idempotency keys in REST POST endpoints and how to store responses."),
    ("web_api", "Compare SQL LEFT JOIN, INNER JOIN, and CROSS JOIN with small table examples."),
    ("web_api", "Write a FastAPI middleware that logs request latency and adds a correlation ID header."),
    ("web_api", "Explain database indexing B-tree composite key order (leftmost prefix rule)."),
    ("web_api", "How do HTTP ETags and Cache-Control headers enable conditional GET 304 responses?"),
    ("web_api", "Explain connection pooling benefits and how max pool size relates to DB CPU cores."),
    ("web_api", "Write a Python async generator to stream large CSV download responses in chunks."),
    ("web_api", "Compare OAuth 2.0 Authorization Code flow with PKCE vs Client Credentials flow."),
    ("web_api", "Explain database sharding strategies (hash vs range vs directory-based)."),
    ("web_api", "How do deadlocks happen in concurrent SQL updates and how do you avoid them?"),
    ("web_api", "Write an SQL query to find duplicate email rows and keep only the lowest ID."),
    ("web_api", "Explain health check endpoints: liveness vs readiness probes in web services."),
    ("web_api", "Compare REST API versioning approaches: URI path, query param, and Accept header."),
    ("web_api", "Explain password hashing with Argon2id or bcrypt and why salts matter."),
    ("web_api", "Write a Python function to safely parse and sanitize uploaded filenames."),
    ("web_api", "Explain PostgreSQL EXPLAIN ANALYZE output: Seq Scan vs Index Only Scan."),
    ("web_api", "Implement token sliding-window rate limiting with Redis sorted sets conceptually."),
    ("web_api", "Compare SOAP, REST, and gRPC serialization and contract evolution."),
    ("web_api", "Explain schema migration best practices for zero-downtime column renames."),
    ("web_api", "Write a Django or SQLAlchemy transaction example handling integrity errors cleanly."),
    ("web_api", "How does CDN edge caching handle dynamic vs static assets with Vary headers?"),
    ("web_api", "Explain CSRF double-submit cookie vs SameSite cookie attribute protection."),
    ("web_api", "Write a Python Flask route that handles JSON POST requests and returns streamed status."),
    ("web_api", "Compare UUIDv4 vs UUIDv7 / ULID for database primary key index locality."),
    ("web_api", "Explain distributed tracing spans, trace IDs, and OpenTelemetry context propagation."),
    ("web_api", "How do graceful server shutdowns drain active HTTP requests without dropping clients?"),

    # --- 7. Frontend, JavaScript, TypeScript, HTML & CSS (141-180) ---
    ("web_js", "Implement debounce and throttle utility functions in modern TypeScript."),
    ("web_js", "Explain the JavaScript event loop: call stack, microtask queue, and macrotask queue."),
    ("web_js", "Write a React custom hook useFetch with loading, error state, and AbortController cleanup."),
    ("web_js", "Compare TypeScript interface vs type alias and union discrimination."),
    ("web_js", "Explain React useMemo and useCallback: when they help and when they hurt."),
    ("web_js", "Write a TypeScript generic function for deep cloning plain JSON-like objects safely."),
    ("web_js", "Compare CSS Flexbox vs CSS Grid with practical layout examples."),
    ("web_js", "Explain Promise.all, Promise.allSettled, Promise.race, and Promise.any differences."),
    ("web_js", "Write a vanilla JS infinite scroll listener using IntersectionObserver cleanly."),
    ("web_js", "Explain React key prop importance in lists and bugs caused by array index keys."),
    ("web_js", "Compare localStorage, sessionStorage, IndexedDB, and HttpOnly cookies."),
    ("web_js", "Write a CSS responsive card grid layout without media queries using auto-fit and minmax."),
    ("web_js", "Explain JavaScript closures and how they can accidentally capture stale state."),
    ("web_js", "Write a TypeScript Partial, Pick, Omit, and Record utility type examples."),
    ("web_js", "Compare Server-Side Rendering (SSR), Static Site Generation (SSG), and Client Rendering."),
    ("web_js", "Explain browser Critical Rendering Path: DOM, CSSOM, layout, paint, and composite."),
    ("web_js", "Write a clean accessible modal dialog in HTML/JS supporting Escape key and focus trap."),
    ("web_js", "Compare JavaScript Map vs plain Object and Set vs Array lookup behavior."),
    ("web_js", "Explain Core Web Vitals (LCP, INP, CLS) and how to improve each one."),
    ("web_js", "Write an async retry wrapper around fetch() in TypeScript with timeout via AbortSignal."),
    ("web_js", "Explain Shadow DOM encapsulation and Web Components lifecycle callbacks."),
    ("web_js", "Compare Redux, Zustand, and React Context for client state management."),
    ("web_js", "Write a pure JS function to format bytes (KB, MB, GB) cleanly with units."),
    ("web_js", "Explain Content Security Policy (CSP) headers and nonce-based inline scripts."),
    ("web_js", "Write a React controlled form component with field-level validation feedback."),
    ("web_js", "Compare ESM import/export vs CommonJS require() resolution semantics."),
    ("web_js", "Explain virtualized lists (windowing) for rendering 100,000 table rows smoothly."),
    ("web_js", "Write a CSS dark mode theme setup using custom properties and prefers-color-scheme."),
    ("web_js", "Explain TypeScript satisfies operator vs type annotations with an object config."),
    ("web_js", "Write a clean drag-and-drop file upload handler in browser JavaScript."),
    ("web_js", "Compare Web Workers vs Service Workers use cases in web applications."),
    ("web_js", "Explain event bubbling, capturing, and event delegation patterns in DOM."),
    ("web_js", "Write a JavaScript function to parse query parameters cleanly using URLSearchParams."),
    ("web_js", "Explain tree-shaking in Vite/Webpack and why side-effectful imports block it."),
    ("web_js", "Compare SVG vs HTML5 Canvas for interactive data charts."),
    ("web_js", "Write a TypeScript Result<T, E> discriminated union error-handling pattern."),
    ("web_js", "Explain CSS stacking contexts and why z-index sometimes stops working."),
    ("web_js", "Write an async queue concurrency limiter in JavaScript limiting to N parallel tasks."),
    ("web_js", "Explain browser Same-Origin Policy and iframe sandbox restrictions."),
    ("web_js", "Compare Playwright vs Cypress architectures for end-to-end browser testing."),

    # --- 8. DevOps, Linux, Cloud, Git & Shell (181-220) ---
    ("devops", "Write a clean multi-stage Dockerfile for a production Python FastAPI app."),
    ("devops", "Explain Linux file permissions: chmod octal digits, setuid, setgid, and sticky bit."),
    ("devops", "Compare git merge, git rebase, and git squash merges in team workflows."),
    ("devops", "Write a bash script that safely backs up a directory with timestamp and error exit."),
    ("devops", "Explain Kubernetes Pod, Deployment, Service, and Ingress roles clearly."),
    ("devops", "Configure an Nginx reverse proxy snippet for WebSocket and gzip support."),
    ("devops", "Compare systemd service Restart=always vs Restart=on-failure configurations."),
    ("devops", "Explain how SSH public-key authentication and ssh-agent forwarding work."),
    ("devops", "Write common awk and sed one-liners for extracting and transforming log columns."),
    ("devops", "Explain Linux signals: SIGTERM vs SIGKILL vs SIGHUP and graceful cleanup."),
    ("devops", "Compare Terraform state locking vs Pulumi state backends in IaC workflows."),
    ("devops", "Write a GitHub Actions CI workflow YAML for Python lint, pytest, and caching."),
    ("devops", "Explain L4 vs L7 load balancing and TLS termination tradeoffs."),
    ("devops", "Use git bisect conceptually to pinpoint the exact commit introducing a regression."),
    ("devops", "Explain Docker volumes vs bind mounts vs tmpfs mounts for container persistence."),
    ("devops", "Write PowerShell commands to inspect top memory-using processes and open TCP ports."),
    ("devops", "Explain Linux cgroups and namespaces as the building blocks of containers."),
    ("devops", "Compare Prometheus pull-based metrics scraping vs push-based log shipping."),
    ("devops", "Explain NAT, CIDR subnet masks, and private IPv4 ranges concisely."),
    ("devops", "Write a regular expression that validates IPv4 addresses or ISO dates cleanly."),
    ("devops", "Compare rolling updates vs immutable infrastructure deployments on cloud VMs."),
    ("devops", "Explain how Linux cron expressions work and common scheduling pitfalls."),
    ("devops", "Write a bash loop using find and xargs -0 to safely process filenames with spaces."),
    ("devops", "Explain DNS record types: A, AAAA, CNAME, MX, TXT, and NS."),
    ("devops", "Compare object storage (S3) vs block storage (EBS) vs shared filesystem (EFS)."),
    ("devops", "Explain how curl -v flags help diagnose TLS, DNS, and HTTP redirect issues."),
    ("devops", "Write a clean Makefile with phony targets for build, test, lint, and clean."),
    ("devops", "Explain git reflog and how to recover accidentally deleted branches or commits."),
    ("devops", "Compare secret management via environment variables vs Vault / KMS mounted secrets."),
    ("devops", "Explain Linux swap space, swappiness tuning, and OOM killer behavior."),
    ("devops", "Write a jq filter to extract filtered nested fields from an array of JSON logs."),
    ("devops", "Explain Terraform plan vs apply and handling configuration drift."),
    ("devops", "Compare Alpine vs Debian slim base images for Python/C++ binary compatibility."),
    ("devops", "Explain mTLS (mutual TLS) for service-to-service zero-trust authentication."),
    ("devops", "Write a bash trap handler to remove temporary files reliably on script exit."),
    ("devops", "Explain Kubernetes HorizontalPodAutoscaler metrics and readiness startup delays."),
    ("devops", "Compare rsync flags -avz --delete for incremental remote synchronization."),
    ("devops", "Explain Linux inodes, hard links vs symbolic links, and orphaned open files."),
    ("devops", "Write a PowerShell script block to measure execution time and format JSON output."),
    ("devops", "Explain CI/CD artifact signing, SBOMs, and supply-chain dependency pinning."),

    # --- 9. Multi-Language Systems: C++, Rust, Go & Concurrency (221-260) ---
    ("lang_sys", "Explain Go goroutines, channels, and select statements with a worker pool example."),
    ("lang_sys", "Explain Rust ownership, borrowing rules, and why the borrow checker prevents data races."),
    ("lang_sys", "Write a C++ RAII smart pointer wrapper using unique_ptr custom deleter."),
    ("lang_sys", "Compare C++ std::vector vs std::deque vs std::list cache and allocation behavior."),
    ("lang_sys", "Explain Go context.Context cancellation and timeout propagation across calls."),
    ("lang_sys", "Write a Rust enum + match state machine for parsing simple commands."),
    ("lang_sys", "Compare C++ move semantics (std::move, rvalue references) vs copy constructors."),
    ("lang_sys", "Explain Java/JVM garbage collection generational hypothesis (Young vs Old Gen)."),
    ("lang_sys", "Write a Go HTTP server with graceful Shutdown on SIGINT."),
    ("lang_sys", "Compare Rust Result<T, E> and Option<T> combinators (map, and_then, unwrap_or)."),
    ("lang_sys", "Explain C++ constexpr, consteval, and compile-time optimization benefits."),
    ("lang_sys", "Compare Go interfaces (implicit structural typing) vs Rust traits (explicit impl)."),
    ("lang_sys", "Write a C++ template function with SFINAE or C++20 concepts constraint."),
    ("lang_sys", "Explain memory ordering in atomics: relaxed, acquire-release, and seq_cst."),
    ("lang_sys", "Compare static linking vs dynamic shared library (.dll/.so) deployment tradeoffs."),
    ("lang_sys", "Write a Python ctypes wrapper calling a C shared library function taking a float pointer."),
    ("lang_sys", "Explain ABA problem in lock-free stacks and how tagged pointers solve it."),
    ("lang_sys", "Compare C++ virtual dispatch vtable overhead vs CRTP static polymorphism."),
    ("lang_sys", "Write a Go unit test using table-driven tests and subtests (t.Run)."),
    ("lang_sys", "Explain Rust lifetimes ('a) in structs holding string slices."),
    ("lang_sys", "Compare coroutines / async-await state machines vs OS threads for 10k connections."),
    ("lang_sys", "Write a C++ OpenMP parallel reduction loop summing a large array safely."),
    ("lang_sys", "Explain false dependencies and branch prediction misses in tight C++ loops."),
    ("lang_sys", "Compare Go sync.Mutex, sync.RWMutex, and sync.WaitGroup use cases."),
    ("lang_sys", "Explain endianness (little-endian vs big-endian) when parsing binary network headers."),
    ("lang_sys", "Write a C struct memory alignment example showing padding savings by reordering fields."),
    ("lang_sys", "Compare Python NumPy vectorized C loops vs pure Python list comprehensions."),
    ("lang_sys", "Explain Rust Send and Sync marker traits cleanly."),
    ("lang_sys", "Write a C++ mmap/MapViewOfFile wrapper overview handling errors safely."),
    ("lang_sys", "Compare Go defer semantics (LIFO, argument evaluation time) vs Python finally."),
    ("lang_sys", "Explain stack overflow causes in deep recursion and how tail-call optimization works."),
    ("lang_sys", "Write a clean C++ circular queue (ring buffer) template of fixed capacity."),
    ("lang_sys", "Compare JSON parsing performance strategies: DOM tree vs streaming SAX/pull parser."),
    ("lang_sys", "Explain IEEE 754 floating-point precision loss (why 0.1 + 0.2 != 0.3)."),
    ("lang_sys", "Write a Rust iterator pipeline filtering, mapping, and collecting cleanly."),
    ("lang_sys", "Explain undefined behavior (UB) in C/C++ with integer overflow and dangling pointers."),
    ("lang_sys", "Compare Go slices (len, cap, backing array append pitfalls) vs fixed arrays."),
    ("lang_sys", "Write a C++ std::condition_variable producer/consumer wait loop avoiding spurious wakeups."),
    ("lang_sys", "Explain UTF-8 variable-length encoding vs UTF-16 code units and byte indexing bugs."),
    ("lang_sys", "Compare WebAssembly (WASM) sandbox model vs native machine code execution."),

    # --- 10. Real-World Engineering, Testing, Debugging & Daily Q&A (261-300) ---
    ("practical", "Explain SOLID software design principles concisely with short code analogies."),
    ("practical", "Compare unit tests, integration tests, contract tests, and end-to-end tests."),
    ("practical", "Write pytest fixtures and parametrized tests for validating an edge-case parser."),
    ("practical", "Explain strategy, factory, observer, and adapter design patterns briefly."),
    ("practical", "How should you handle timezones cleanly in databases and backend APIs (UTC + IANA)?"),
    ("practical", "Explain structured JSON logging vs plain text logs for production debugging."),
    ("practical", "Write a Python script using pathlib and csv to clean and deduplicate rows safely."),
    ("practical", "How do you systematically debug a flaky test that passes locally but fails in CI?"),
    ("practical", "Explain dependency injection and why it makes code easier to unit test with mocks."),
    ("practical", "Compare semantic search (vector embeddings) vs BM25 keyword search (hybrid RAG)."),
    ("practical", "Explain feature flags and safe progressive rollout patterns for risky features."),
    ("practical", "Write a Python regex helper to mask emails and phone numbers in log strings."),
    ("practical", "How do you design idempotent batch ETL jobs that handle partial failures cleanly?"),
    ("practical", "Compare Parquet columnar storage vs CSV/JSON for analytics query speed and compression."),
    ("practical", "Explain memory profiling tools in Python (tracemalloc) and finding reference leaks."),
    ("practical", "Write a clean Python state-machine class for an order workflow (created -> paid -> shipped)."),
    ("practical", "Explain backpressure in streaming data pipelines and bounded queues."),
    ("practical", "Compare synchronous request-response vs async message queues (RabbitMQ/Kafka)."),
    ("practical", "How do you estimate cloud server capacity: QPS, p99 latency, and Little's Law?"),
    ("practical", "Explain SLIs, SLOs, SLAs, and error budgets cleanly for engineering teams."),
    ("practical", "Write a Python context manager / mock patch unit test for an external API client."),
    ("practical", "Compare immutable audit logs vs update-in-place database tables for compliance."),
    ("practical", "Explain how checksums (CRC32, SHA-256) detect corruption vs verify authenticity."),
    ("practical", "Give practical advice for refactoring a 1,000-line legacy function without breaking behavior."),
    ("practical", "Explain pagination drift when items are inserted/deleted mid-scroll and how keyset fixes it."),
    ("practical", "Write a Python script using multiprocessing.Pool safely with if __name__ == '__main__'."),
    ("practical", "Compare YAML vs TOML vs JSON for application configuration files."),
    ("practical", "Explain technical debt: deliberate vs accidental, and how to pay it down incrementally."),
    ("practical", "How do you choose between SQLite, PostgreSQL, DuckDB, and Redis for a new project?"),
    ("practical", "Explain graceful degradation and fallback responses when a downstream microservice fails."),
    ("practical", "Write a Python diff/comparison helper highlighting changed keys between two nested dicts."),
    ("practical", "Explain p50, p95, and p99 tail latency and why averages hide slow outliers."),
    ("practical", "Compare TDD (Test-Driven Development) vs write-tests-after pragmatically."),
    ("practical", "How do you diagnose sudden high CPU usage in a production Python web worker?"),
    ("practical", "Explain tokenization vs character-level splitting and why subwords handle rare words."),
    ("practical", "Write a clean Markdown table generator function in Python with dynamic column widths."),
    ("practical", "Compare local SSD NVMe sequential throughput vs random 4K IOPS for swap files."),
    ("practical", "Explain rubber-duck debugging, binary search narrowing, and minimal reproducible examples."),
    ("practical", "How do you write concise, high-signal pull request descriptions and code review comments?"),
    ("practical", "Summarize key security habits: least privilege, input validation, and secret rotation."),
]

# Backward-compatible slice alias for the original 100 prompts
QUESTIONS_100 = QUESTIONS_BANK[:100]

# Extend bank to 1,300 total unique questions (indices 300..1299)
from core.question_bank import get_extra_1000_questions
from core.question_bank_extra import get_extra_700_questions

_existing_q = {q for _, q in QUESTIONS_BANK}
for _cat, _q in get_extra_1000_questions():
    if _q not in _existing_q:
        _existing_q.add(_q)
        QUESTIONS_BANK.append((_cat, _q))
QUESTIONS_BANK = QUESTIONS_BANK[:1300]

# Further extend bank by 700 unique questions to 2,000 total (indices 1300..1999)
_existing_1300 = {q for _, q in QUESTIONS_BANK}
for _cat, _q in get_extra_700_questions(exclude_prompts=_existing_1300):
    if _q not in _existing_1300:
        _existing_1300.add(_q)
        QUESTIONS_BANK.append((_cat, _q))
QUESTIONS_BANK = QUESTIONS_BANK[:2000]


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
    print(f"• Completed Questions:   {len(completed)} / {len(QUESTIONS_BANK)}")
    print(f"• Total Tokens Observed: {total_obs:,}")
    print(f"• Unique 14B Tokens:     {len(counts):,}")
    print(f"• Tier 1 Promoted Size:  {len(usage_engine.t1_core):,} tokens")

    if per_q:
        cat_stats: Dict[str, List[float]] = {}
        for item in per_q:
            cat = str(item.get("category", "unknown"))
            cat_stats.setdefault(cat, []).append(float(item.get("prior_coverage_pct", 0.0)))
        if cat_stats:
            print("\nCoverage by Domain (Avg Prior-Learned %):")
            for cat, vals in cat_stats.items():
                avg_cov = sum(vals) / max(len(vals), 1)
                print(f"  {cat:<12}: {len(vals):>3} Qs | avg prior-coverage={avg_cov:5.1f}% | latest={vals[-1]:5.1f}%")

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
    parser = argparse.ArgumentParser(description="2000-Question 14B Empirical Vocabulary Profiler")
    parser.add_argument("--backend", choices=["auto", "speculative", "myai"], default="auto",
                        help="Inference backend ('auto' prefers fast C++ speculative llama-server).")
    parser.add_argument("--myai", type=str, default="model_14b_optimized.myai",
                        help="Path to unified .myai model when using 'myai' backend.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max uncompleted questions to run in this session (0 = all remaining up to 2000).")
    parser.add_argument("--max-tokens", type=int, default=120,
                        help="Tokens per question (default: 120).")
    parser.add_argument("--ctx-size", type=int, default=None,
                        help="Context window size (default: auto max(512, max_tokens + 128)).")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads (default: all physical cores).")
    parser.add_argument("--reset", action="store_true",
                        help="Reset learned_14b_common.json before starting.")
    parser.add_argument("--status", action="store_true",
                        help="Print current empirical 14B vocabulary coverage and exit.")
    args = parser.parse_args()

    active_cores = args.threads if args.threads else enable_all_cpu_cores()
    ctx_size = args.ctx_size if args.ctx_size else max(512, min(4096, args.max_tokens + 128))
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
    pending = [(idx, cat, q) for idx, (cat, q) in enumerate(QUESTIONS_BANK) if idx not in completed_set]

    if not pending:
        print(f"[+] All {len(QUESTIONS_BANK)} questions are already completed!")
        print_status(usage_engine, tokenizer)
        return 0

    batch = pending if args.limit <= 0 else pending[: args.limit]
    print("=" * 84)
    print(f"  14B VOCABULARY PROFILER: Running {len(batch)} / {len(pending)} remaining questions")
    print(f"  Completed so far: {len(completed_set)} / {len(QUESTIONS_BANK)} | Threads: {active_cores} | Max tokens/Q: {args.max_tokens} | Ctx: {ctx_size}")
    print("=" * 84, flush=True)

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
            print(f"[*] Reusing healthy Speculative C++ engine on port {port}.", flush=True)
        else:
            print(f"[*] Starting Speculative C++ engine ({HF_14B_Q2_MODEL} + qwen2.5-coder:0.5b)...", flush=True)
            url = start_independent_runner(
                HF_14B_Q2_MODEL,
                port=port,
                ctx_size=ctx_size,
                threads=active_cores,
                draft_model="qwen2.5-coder:0.5b",
                wait_ready_sec=180.0,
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

        engine = UnifiedForwardEngine(args.myai, max_context=ctx_size, threads=active_cores)

    try:
        session_start = time.perf_counter()
        for step_num, (q_idx, category, question) in enumerate(batch, 1):
            prior_vocab = set(usage_engine.learned_14b_set)
            if backend_mode == "speculative":
                try:
                    gen_ids, elapsed, tok_s = run_speculative_question(
                        question, args.max_tokens, port, tokenizer
                    )
                except Exception as exc:
                    print(f"[!] Transient speculative error on Q{q_idx + 1}: {exc}; recovering server...", flush=True)
                    from core.native_backend import (
                        is_backend_healthy,
                        start_independent_runner,
                        stop_independent_runner,
                    )
                    from core.generator import HF_14B_Q2_MODEL
                    stop_independent_runner()
                    if not is_backend_healthy(port):
                        url = start_independent_runner(
                            HF_14B_Q2_MODEL,
                            port=port,
                            ctx_size=ctx_size,
                            threads=active_cores,
                            draft_model="qwen2.5-coder:0.5b",
                            wait_ready_sec=180.0,
                        )
                        if url:
                            started_server = True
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
            append_corpus_record(q_idx, category, question, gen_ids)
            new_toks = updated.get("newly_discovered", new_toks)
            cum_unique = updated.get("unique_token_count", cum_unique_est)

            avg_sec_per_q = (time.perf_counter() - session_start) / step_num
            rem_sec = avg_sec_per_q * (len(batch) - step_num)
            eta_h = int(rem_sec // 3600)
            eta_m = int((rem_sec % 3600) // 60)
            eta_str = f"{eta_h}h{eta_m:02d}m" if eta_h > 0 else f"{eta_m}m{int(rem_sec % 60):02d}s"

            print(
                f"[{step_num:>4}/{len(batch)} | Q{q_idx + 1:>4} | {category:<12}] "
                f"tokens={total_gen:>3} | prior-cov={coverage_pct:5.1f}% | "
                f"+{new_toks:>3} new -> uniq={cum_unique:>5} | "
                f"{elapsed:5.1f}s ({tok_s:4.2f} tok/s) | ETA {eta_str}",
                flush=True,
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

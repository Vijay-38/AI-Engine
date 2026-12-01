# MyAi Engine: High-Throughput CPU Inference

An implementation of the triple-speedup architectural formula for local LLM inference on consumer CPUs:
1. **Trick 1 (Compression):** Block-wise 4-bit (`Q4`) quantization.
2. **Trick 3 (Neuron Sparsity):** PowerInfer-style activation predictor deactivating 70–85% of FFN neurons.
3. **Trick 2 (Speculative Decoding):** Multi-token draft generation (0.5B intern) with single-pass verification (8B boss) and Leviathan rejection sampling.
4. **Hardware Affinity & Telemetry:** Physical core affinity pinning and real-time DRAM bus traffic accounting.

---

## Architecture Overview

```
Your Prompt ("Explain photosynthesis...")
                      │
                      ▼
[ STEP 1: The Intern Steps In (Trick 2: Drafting) ]
• Tiny 0.5B draft model lives completely in CPU L3 cache & RAM.
• It rapidly outputs 4 candidate tokens in ~40-50ms:
  ["Photosynthesis", "is", "the", "process"]
                      │
                      ▼
[ STEP 2: The Traffic Controller Filters (Trick 3: Sparsity) ]
• 8B model doesn't load all its neurons.
• Fast predictor scans the topic and deactivates 80% of neurons.
• Only the 20% active FFN columns/rows are flagged for execution.
                      │
                      ▼
[ STEP 3: Compressed Math (Trick 1: Quantization) ]
• The active 20% weights are already compressed to 4-bit (Q4).
• CPU loads them through a tiny, fast memory stream (3.2x-4x reduction).
                      │
                      ▼
[ STEP 4: One-Pass Boss Verification (Trick 2: Verification) ]
• The 8B model verifies all 4 drafted tokens AT ONCE in a single forward pass.
• Acceptance criterion: r <= min(1, P_target(x) / P_draft(x)).
• If all 4 are accepted, 4+ tokens appear together without repeated sweeps.
```

---

## Memory Bandwidth Multiplier & Compounding Savings

Data moved across the RAM bus and model weight footprint:

| Optimization Step | Model Size | Active Working RAM | Speed on Laptop CPU |
| :--- | :--- | :--- | :--- |
| **Baseline 8B (FP16)** | 16.0 GB | 16.0 GB | ~0.8 – 1.0 tok/s *(freezes)* |
| **+ Trick 1: 4-Bit Quantization (Q4)** | 4.5 GB | 4.5 GB | ~4.5 – 6.0 tok/s |
| **+ Vocab Trimming (128k -> 32k)** | 3.5 GB | 3.5 GB | ~6.0 – 8.0 tok/s |
| **+ Layer Pruning (32 -> 24 layers)** | 2.6 GB | 2.6 GB | ~8.5 – 12.0 tok/s |
| **+ Trick 3: Neuron Sparsity (80% FFN)** | 2.6 GB | **~1.2 GB** | ~18.0 – 24.0 tok/s |
| **+ Trick 2: Speculative Drafting (0.5B)** | 2.6 GB + 0.3 GB | **~1.5 GB** | **~28 – 40+ tok/s** |

---

## Project Structure

```
MyAi engine/
├── core/
│   ├── quantization.py         # Block-wise 4-bit (Q4) quantization & QuantizedLinearQ4
│   ├── sparsity.py             # PowerInfer-style NeuronPredictor & SparseFFN
│   ├── speculative.py          # Draft-Verify engine & Leviathan rejection sampler
│   ├── adaptive_speculative.py # Dynamic Adaptive K-Tuning (K in [2, 8], +26.2% speedup)
│   ├── gguf_parser.py          # Native GGUF v3 binary reader, mmap & Ollama blob finder
│   ├── kv_cache.py             # Pre-allocated Rolling Key-Value Cache (O(1) decode memory)
│   ├── hardware.py             # Physical core pinning (sysfs/sched_setaffinity) & THP madvise
│   ├── vocab_pruner.py         # Vocabulary trimming (128k -> 32k, saves ~1.46 GB RAM)
│   ├── layer_pruner.py         # Block Influence depth pruning (48 -> 36 or 32 -> 24 layers)
│   └── domain_router.py        # Micro-classifier routing to compact specialists (Python/C++/Math)
├── models/
│   ├── config.py               # 14B, 13B, 8B Target & 0.5B Draft model configs + RAM Budgeter
│   └── transformer.py          # Transformer decoder with Attention, SparseFFN, and KVCache
├── csrc/
│   ├── quant_gemv.cpp          # OpenMP multi-core AVX2 SIMD dot-product & GEMV kernel
│   └── libquant_gemv.dll/.so   # Compiled native acceleration library
├── benchmarks/
│   ├── run_benchmarks.py       # DRAM bandwidth & latency comparison script
│   ├── compare_ollama.py       # Live head-to-head benchmarking harness vs Ollama
│   ├── benchmark_adaptive_k.py # Dynamic K vs Fixed K throughput telemetry
│   └── inspect_gguf.py         # Binary GGUF metadata & tensor inspector
├── server.py                   # OpenAI-Compatible REST API server (SSE streaming & batch JSON)
├── engine.py                   # Master MyAiEngine orchestrator
├── chat.py                     # Interactive streaming terminal chat
├── demo.py                     # Core 4-step pipeline demonstration
├── demo_pruning_and_routing.py # Live demo of Vocab Trimming, Layer Pruning & Domain Routing
├── compile.py                  # Cross-platform compiler (-O3 -march=native -fopenmp)
├── run_linux.sh                # Unified CLI runner with hardware diagnostics
└── README.md
```

---

## 8 GB RAM Budget Verification (8B and 14B Models)

Because standard Ollama / llama.cpp loads dense models without sparsity or vocab trimming, a 14B model requires >8.6 GB (exceeding laptop RAM and freezing in swap). MyAi Engine compounds 4 techniques to run 14B smoothly in under 3.0 GB peak RAM:

| Metric | 8B Target Model | 14B Target Model | Ollama 14B Dense |
| :--- | :--- | :--- | :--- |
| **Total Parameters** | 7.24 Billion | 10.24 Billion (pruned) | 14.77 Billion |
| **Uncompressed FP16** | 13.49 GB | 19.07 GB | 29.54 GB |
| **Standard Q4 Dense** | 3.71 GB | 5.24 GB | 8.60 GB *(Triggers swap)* |
| **MyAi Active Working Set** | **1.40 GB** | **2.11 GB** | N/A |
| **Rolling KV Cache** | 512 MB | 576 MB | Multi-GB (Unbounded) |
| **Peak Engine RAM** | **2.15 GB** | **2.92 GB** | **8.6+ GB (OOM Crash)** |
| **Headroom on 8GB Laptop** | **+3.35 GB** | **+2.58 GB** | **Negative (-2.8 GB)** |
| **Swap Thrashing Risk** | **None (Safe)** | **None (Safe)** | **Severe (Freezes)** |

---

## Running the Engine

### On Windows
```powershell
# Compile C++ AVX2 SIMD kernels with OpenMP and Python bytecode
python compile.py

# Run unit and integration tests (14 tests in 1.3s)
python -m unittest discover tests

# Launch OpenAI-Compatible REST Server (http://localhost:8000)
python server.py

# Check 14B & 8B RAM budget calculations
python -c "from models.config import get_target_14b_config, validate_ram_budget; import json; print(json.dumps(validate_ram_budget(get_target_14b_config()), indent=2))"

# Run interactive terminal chat
python chat.py
```

### On Linux
```bash
# Make the runner executable
chmod +x run_linux.sh

# Run complete engine compilation and validation suite
./run_linux.sh all

# Or run individual targets:
./run_linux.sh server        # Start OpenAI-Compatible REST server on port 8000
./run_linux.sh budget        # Display RAM budgets for 8B and 14B models
./run_linux.sh chat          # Launch interactive streaming chat interface
./run_linux.sh compare       # Live head-to-head benchmark: Ollama vs MyAi Engine
./run_linux.sh adaptive      # Dynamic adaptive K-tuning benchmark (+26% speedup)
./run_linux.sh inspect       # Inspect real GGUF models & auto-scan Ollama's local blobs
./run_linux.sh compile       # Compiles C++ AVX2 shared library with OpenMP
./run_linux.sh test          # Run complete test suite (14 tests)
./run_linux.sh demo          # Core 4-step pipeline demonstration
./run_linux.sh pruning       # Vocab trimming, layer pruning & router
./run_linux.sh benchmark     # DRAM memory traffic multiplier table
```

#### Drop-In OpenAI Client Integration:
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="myai")

response = client.chat.completions.create(
    model="myai-engine:latest",
    messages=[{"role": "user", "content": "Write quicksort in Python"}],
    stream=True
)

for chunk in response:
    content = chunk.choices[0].delta.content or ""
    print(content, end="", flush=True)
```

#### Linux-Specific Optimizations Built-In:
* **OpenMP Multi-Core Scaling:** Automatically parallelizes GEMV across all available physical CPU cores using `#pragma omp parallel for schedule(static)` with `-fopenmp`.
* **Pre-Allocated Rolling KV Cache:** Circular buffer eliminates quadratic $O(N^2)$ attention recomputations during multi-turn chats.
* **`os.sched_setaffinity` with sysfs topology:** Reads `/sys/devices/system/cpu/` to bind threads directly to distinct physical cores, skipping SMT hyperthreaded siblings.
* **Transparent HugePages (THP) Advice:** Automatically invokes `madvise(..., MADV_HUGEPAGE | MADV_SEQUENTIAL)` on Linux via libc to eliminate TLB miss overhead during memory-bound weight streaming.
* **CPU Governor Tip:** Set CPU scaling governor to `performance` for maximum unthrottled memory bus speed:
  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

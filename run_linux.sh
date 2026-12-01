#!/usr/bin/env bash
# ==============================================================================
# MyAi Engine: Linux Execution & Performance Runner
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================================================="
echo "               MyAi Engine: Linux Environment Diagnostics                 "
echo "=========================================================================="

# 1. CPU Architecture & Cache
if command -v lscpu &> /dev/null; then
    CPU_MODEL=$(lscpu | grep "Model name" | sed 's/Model name:[ \t]*//')
    CPU_CORES=$(lscpu | grep "Core(s) per socket" | sed 's/Core(s) per socket:[ \t]*//')
    CPU_SOCKETS=$(lscpu | grep "Socket(s)" | sed 's/Socket(s):[ \t]*//')
    L3_CACHE=$(lscpu | grep "L3 cache" | sed 's/L3 cache:[ \t]*//')
    echo "  [CPU] Model:          $CPU_MODEL"
    echo "  [CPU] Physical Cores: $CPU_CORES (Sockets: $CPU_SOCKETS)"
    echo "  [CPU] L3 Cache:       ${L3_CACHE:-Not reported}"
fi

# 2. Transparent HugePages (THP) Check
THP_FILE="/sys/kernel/mm/transparent_hugepage/enabled"
if [ -f "$THP_FILE" ]; then
    THP_STATUS=$(cat "$THP_FILE")
    echo "  [MEM] Transparent HugePages: $THP_STATUS"
fi

# 3. CPU Governor Check
GOV_FILE="/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
if [ -f "$GOV_FILE" ]; then
    CURRENT_GOV=$(cat "$GOV_FILE")
    echo "  [CPU] Scaling Governor:      $CURRENT_GOV"
    if [ "$CURRENT_GOV" != "performance" ]; then
        echo "        (Tip: For peak memory-bound throughput: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)"
    fi
fi

# 4. Python Interpreter Check
PYTHON_BIN="python3"
if ! command -v python3 &> /dev/null; then
    if command -v python &> /dev/null; then
        PYTHON_BIN="python"
    else
        echo "[-] Error: Python is not installed. Please install Python 3.9+."
        exit 1
    fi
fi
PY_VER=$($PYTHON_BIN -c "import platform; print(platform.python_version())")
echo "  [ENV] Python Version:        $PY_VER ($PYTHON_BIN)"
echo "=========================================================================="
echo ""

MODE="${1:-demo}"

case "$MODE" in
    demo)
        echo "[+] Running Core Real-Time Speculative Pipeline Demo..."
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite dram
        ;;
    pruning)
        echo "[+] Running Vocab Trimming, Layer Pruning & Low-Mem Validation..."
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite extreme-lowmem
        ;;
    benchmark)
        echo "[+] Running Memory Bandwidth Multiplier Benchmark..."
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite dram
        ;;
    test)
        echo "[+] Running Complete Test Suite..."
        $PYTHON_BIN -m unittest discover tests
        ;;
    compile)
        echo "[+] Compiling C++ AVX2 Kernels with OpenMP and Python Bytecode..."
        $PYTHON_BIN compile.py
        ;;
    server)
        echo "[+] Starting OpenAI-Compatible REST Server on http://0.0.0.0:8000..."
        $PYTHON_BIN -u server.py --host 0.0.0.0 --port 8000
        ;;
    budget)
        echo "[+] Calculating Dynamic RAM Budgets for 8B and 14B Models..."
        $PYTHON_BIN -c "from models.config import get_target_8b_config, get_target_14b_config, validate_ram_budget; import json; print('\n=== 8B Target Model RAM Budget ==='); print(json.dumps(validate_ram_budget(get_target_8b_config()), indent=2)); print('\n=== 14B Target Model RAM Budget ==='); print(json.dumps(validate_ram_budget(get_target_14b_config()), indent=2))"
        ;;
    all)
        echo "[+] Running Complete Engine Validation Suite..."
        echo "--------------------------------------------------"
        $PYTHON_BIN compile.py
        echo "--------------------------------------------------"
        $PYTHON_BIN -m unittest discover tests
        echo "--------------------------------------------------"
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite all
        ;;
    chat)
        echo "[+] Launching Interactive Real-Time Streaming Chat..."
        $PYTHON_BIN -u chat.py
        ;;
    compare)
        echo "[+] Running Head-to-Head Comparison: Ollama vs MyAi Engine..."
        $PYTHON_BIN -u run_14b.py --compare "$2"
        ;;
    adaptive)
        echo "[+] Running Dynamic Adaptive K-Tuning Benchmark..."
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite adaptive-k
        ;;
    gui)
        echo "[+] Starting MyAi Engine Web GUI at http://localhost:8000..."
        $PYTHON_BIN -u server.py --host 0.0.0.0 --port 8000 --open
        ;;
    3b)
        echo "[+] Running 3B Model (High-Speed Local CPU Inference • 100% in RAM)..."
        PROMPT="${2:-explain how airplanes fly in simple terms}"
        $PYTHON_BIN -u run_14b.py --model "qwen2.5-coder:3b" --under4gb --prompt "$PROMPT"
        ;;
    14b)
        echo "[+] Running 14B Model (< 4.0 GB Physical RAM Profile) via Independent Hybrid Engine..."
        PROMPT="${2:-write a python program for binary search tree}"
        $PYTHON_BIN -u run_14b.py --under4gb --prompt "$PROMPT"
        ;;
    streaming)
        echo "[+] Running 14B Native Double-Buffered Layer-Streaming Engine..."
        PROMPT="${2:-write a python program for binary search tree}"
        $PYTHON_BIN -u run_14b.py --streaming --prompt "$PROMPT"
        ;;
    slice)
        echo "[+] Slicing 14B Model into Discrete On-Disk Blocks (< 380 MB each)..."
        $PYTHON_BIN -u run_14b.py --slice
        ;;
    inspect)
        echo "[+] Inspecting Local GGUF Binary Models..."
        $PYTHON_BIN -u benchmarks/run_benchmarks.py --suite inspect-gguf ${2:+--file "$2"}
        ;;
    *)
        echo "Usage: $0 [3b | 14b | streaming | slice | gui | chat | server | budget | compare | adaptive | inspect | compile | demo | pruning | benchmark | test | all]"
        exit 1
        ;;
esac

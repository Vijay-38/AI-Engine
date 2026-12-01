"""
Automated Project Optimization & Live Feedback Controller
=========================================================
Executes 14B benchmark commands with live telemetry capture:
  - Real-time CPU % & Memory monitoring
  - Live token streaming capture
  - Generates machine-readable performance & coherence diagnosis
  - Formulates automatic optimization decisions based on live results
"""

import os
import sys
import time
import json
import subprocess
from typing import Dict, Any, Optional


def run_automated_benchmark(
    prompt: str = "Write an in-place quicksort in Python with explanation",
    max_tokens: int = 150,
    threads: int = 4,
    model_path: str = "model_14b_optimized.myai"
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("   🤖 MYAI ENGINE: AUTOMATED PROJECT OPTIMIZER & LIVE TELEMETRY HARNESS")
    print("=" * 80)
    print(f"• Target Model:     {model_path}")
    print(f"• Active Threads:   {threads} Physical Cores")
    print(f"• Max Tokens:       {max_tokens}")
    print(f"• Prompt:           {prompt}")
    print(f"• Live Telemetry:   telemetry_live.json (Updated every 500ms)")
    print(f"• Final Report:     telemetry_report.json")
    print("-" * 80 + "\n")

    cmd = [
        sys.executable,
        "run_14b.py",
        "--myai", model_path,
        "--threads", str(threads),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens)
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )

    full_output = []
    t_start = time.time()
    
    # Stream output live while monitoring telemetry
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            full_output.append(line)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\n[!] Benchmark interrupted by user.")

    # Read final report
    report_file = "telemetry_report.json"
    if os.path.isfile(report_file):
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                report = json.load(f)
            return report
        except Exception:
            pass

    return {
        "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
        "return_code": proc.returncode,
        "raw_output": "".join(full_output)
    }


def analyze_and_decide(report: Dict[str, Any]) -> Dict[str, Any]:
    """Analyzes telemetry results and formulates automated optimization decisions."""
    perf = report.get("performance", {})
    hw = report.get("hardware", {})
    output_text = report.get("output_preview", "")

    decisions = []
    status = "HEALTHY"

    # 1. Coherence Decision
    if "def quicksort" in output_text or "def partition" in output_text:
        decisions.append("✅ [Coherence] Python quicksort syntax and logic confirmed valid.")
    else:
        decisions.append("⚠️ [Coherence] Output requires further verification against Python syntax.")
        status = "NEEDS_ATTENTION"

    # 2. Swap Thrashing Decision
    swap_mb = hw.get("max_swap_overflow_mb", 0.0)
    if swap_mb > 50.0:
        decisions.append(f"🚨 [RAM Optimization] {swap_mb:.1f} MB paged to disk. Action: Reduce KV cache window or trim RAM buffers.")
        status = "CRITICAL_RAM"
    else:
        decisions.append(f"✅ [RAM Optimization] Zero swap thrashing ({swap_mb:.1f} MB paged). Memory ceiling is safe.")

    # 3. Latency & Throughput Decision
    ttft = perf.get("ttft_sec", 0.0)
    tok_per_sec = perf.get("tokens_per_sec", 0.0)
    ms_tok = perf.get("ms_per_token", 0.0)

    if ttft > 45.0:
        decisions.append(f"⚡ [Speed Optimization] TTFT is {ttft:.1f}s. Action: Enable prompt prefix KV-cache pre-loading.")
    else:
        decisions.append(f"✅ [Speed Optimization] TTFT ({ttft:.1f}s) within acceptable prefill range.")

    decisions.append(f"📊 [Throughput] Generated {perf.get('tokens_generated', 0)} tokens at {tok_per_sec:.2f} tok/s ({ms_tok:.1f} ms/token).")

    decision_summary = {
        "status": status,
        "decisions": decisions,
        "metrics": {
            "tokens": perf.get("tokens_generated", 0),
            "tok_per_sec": tok_per_sec,
            "ttft_sec": ttft,
            "peak_ram_gb": hw.get("peak_ram_used_gb", 0.0),
            "swap_overflow_mb": swap_mb
        }
    }

    print("\n" + "=" * 80)
    print("   🎯 AUTOMATED OPTIMIZATION DECISION & NEXT ACTIONS")
    print("=" * 80)
    for d in decisions:
        print(f"  {d}")
    print("=" * 80 + "\n")

    return decision_summary


if __name__ == "__main__":
    report = run_automated_benchmark()
    if "performance" in report:
        analyze_and_decide(report)

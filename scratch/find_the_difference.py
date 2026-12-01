import os
import sys
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine
from core.tokenizer import get_tokenizer

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)
tok = get_tokenizer()

prompt = "Write an in-place quicksort in Python with explanation"

# Time the first 3 tokens individually with high-precision timestamps
t_start = time.perf_counter()
timestamps = [t_start]
chunks = []

for chunk in engine.stream_tokens_text(prompt, max_tokens=3, tokenizer=tok):
    now = time.perf_counter()
    timestamps.append(now)
    chunks.append(chunk)

print(f"TTFT (Prefill): {timestamps[1] - timestamps[0]:.3f} s -> Token 1: {repr(chunks[0])}")
if len(timestamps) > 2:
    print(f"Token 2: {timestamps[2] - timestamps[1]:.3f} s -> Token 2: {repr(chunks[1])}")
if len(timestamps) > 3:
    print(f"Token 3: {timestamps[3] - timestamps[2]:.3f} s -> Token 3: {repr(chunks[2])}")

engine.close()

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

# Test generation of 20 tokens with telemetry
print("Starting generation test...")
t0 = time.perf_counter()
tokens_generated = []
for chunk in engine.stream_tokens_text(prompt, max_tokens=20, tokenizer=tok, temperature=0.2):
    tokens_generated.append(chunk)
    sys.stdout.write(chunk)
    sys.stdout.flush()
t1 = time.perf_counter()

total_dur = t1 - t0
print(f"\n\nTotal duration for 20 tokens: {total_dur:.2f} s ({len(tokens_generated) / total_dur:.2f} tok/s)")
if hasattr(engine, "last_early_exits"):
    print(f"Speculative matches: {engine.last_early_exits}")
engine.close()

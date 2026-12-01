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

print("--- PURE FORWARD STEP GENERATION (10 TOKENS) ---")
t0 = time.perf_counter()
tokens = []
# Disable draft_queue speculation by passing max_cand=0 or empty queue
for chunk in engine.stream_tokens_text(prompt, max_tokens=10, tokenizer=tok):
    tokens.append(chunk)
    sys.stdout.write(chunk)
    sys.stdout.flush()
t1 = time.perf_counter()

dur = t1 - t0
print(f"\n\nTotal time: {dur:.2f} s ({dur / len(tokens):.3f} s/tok, {len(tokens) / dur:.2f} tok/s)")
engine.close()

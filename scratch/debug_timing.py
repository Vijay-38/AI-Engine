import time, sys, os
sys.path.insert(0, os.path.abspath("."))
from core.unified_model import UnifiedForwardEngine

engine = UnifiedForwardEngine('model_14b_optimized.myai', max_context=512, threads=8)

t0 = time.time()
print("Starting stream...", flush=True)
gen = engine.stream_tokens_text("Hi", max_tokens=2)

t_prefill = time.time()
tok1 = next(gen)
print(f"Prefill (Tok 1): '{tok1}' in {time.time() - t_prefill:.3f} s", flush=True)

t_step = time.time()
tok2 = next(gen)
print(f"Generation (Tok 2): '{tok2}' in {time.time() - t_step:.3f} s", flush=True)

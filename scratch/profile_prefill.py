import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine
from core.tokenizer import get_tokenizer

prompt = "Write quicksort in Python"
t0 = time.perf_counter()
engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)
t1 = time.perf_counter()
print(f"Engine init: {t1 - t0:.2f} s")

tok = get_tokenizer()
chatml = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
tokens = tok.encode(chatml)
print(f"Prompt tokens: {len(tokens)} tokens -> {tokens}")

# Stream 2 tokens to measure prefill and first token time
t_start = time.perf_counter()
it = engine.stream_tokens_text(prompt, max_tokens=2, tokenizer=tok)
first_tok = next(it)
t_first = time.perf_counter()
print(f"TTFT: {t_first - t_start:.2f} s, First token: {repr(first_tok)}")

second_tok = next(it)
t_second = time.perf_counter()
print(f"Tok 2: {t_second - t_first:.2f} s, Token: {repr(second_tok)}")

engine.close()

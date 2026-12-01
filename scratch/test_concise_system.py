import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine
from core.tokenizer import get_tokenizer

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)
tok = get_tokenizer()

prompt = "Write an in-place quicksort in Python with explanation"

# Test 40 tokens with system prompt
chatml = (
    "<|im_start|>system\n"
    "You are a concise programming assistant. Provide clear in-place code and brief complexity analysis directly.<|im_end|>\n"
    f"<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

tokens = tok.encode(chatml)
print(f"Prompt tokens: {len(tokens)}")

t0 = time.perf_counter()
output = []
for chunk in engine.stream_tokens_text(prompt, max_tokens=30, tokenizer=tok):
    output.append(chunk)
    sys.stdout.write(chunk)
    sys.stdout.flush()
t1 = time.perf_counter()

print(f"\n\nTime: {t1 - t0:.2f} s")
engine.close()

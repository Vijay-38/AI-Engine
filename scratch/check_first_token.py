import os
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine
from core.tokenizer import get_tokenizer

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)
tok = get_tokenizer()

prompt = "Write an in-place quicksort in Python with explanation"
chatml_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
prompt_tokens = tok.encode(chatml_prompt)
print("Prompt tokens count:", len(prompt_tokens))
print("Prompt tokens text:", [tok.decode_token(t) for t in prompt_tokens])

# Run forward_prefill_batched
first_tok = engine.forward_prefill_batched(prompt_tokens) if hasattr(engine, "forward_prefill_batched") else None
print("First token:", first_tok, repr(tok.decode_token(first_tok) if first_tok else None))

engine.close()

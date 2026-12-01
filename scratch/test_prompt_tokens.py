import os
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.tokenizer import get_tokenizer

tok = get_tokenizer()
p = "<|im_start|>user\nWrite an in-place quicksort in Python with explanation<|im_end|>\n<|im_start|>assistant\n"
tokens = tok.encode(p)
print("Encoded length:", len(tokens))
print("First 10 tokens:", tokens[:10])
print("Decoded first 10:", [tok.decode_token(t) for t in tokens[:10]])

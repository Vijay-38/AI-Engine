import os
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedModel

u = UnifiedModel("model_14b_optimized.myai")
print("Vocab size:", u.vocab_size)
print("Has compact_vocab:", u.compact_vocab is not None)
if u.compact_vocab:
    # decode some token ids
    print("Tokens 0..5:", [u.compact_vocab.decode_token(i) for i in range(5)])
    print("Token 151643:", u.compact_vocab.decode_token(151643))
u.close()

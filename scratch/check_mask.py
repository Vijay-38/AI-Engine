import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.usage_tiers import UsageTierEngine

engine = UsageTierEngine.get_instance()
mask = engine.get_cold_skip_mask(vocab_size=151936)
print("Mask shape:", mask.shape)
print("Cold tokens (skipped = 1):", (mask == 1).sum().item())
print("Active tokens (computed = 0):", (mask == 0).sum().item())

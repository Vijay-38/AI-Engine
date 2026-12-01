"""
Master Engine Orchestrator for MyAi Engine.
Combines:
  - Trick 1: 4-bit Quantization (Compression)
  - Trick 3: PowerInfer-style Neuron Sparsity
  - Trick 2: Speculative Decoding (Draft-Verify)
  - Hardware: Core Pinning & Memory Bus Telemetry
"""

import time
import torch
from typing import List, Dict, Any, Optional

from core.hardware import pin_to_physical_cores, enable_all_cpu_cores, MemoryTracker
from core.speculative import SpeculativeEngine
from models.config import (
    ModelConfig,
    get_target_8b_config,
    get_target_14b_under4gb_config,
    get_target_30b_under8gb_config,
    get_draft_0_5b_config
)
from models.transformer import TransformerModel


class MyAiEngine:
    """
    State-of-the-art multi-tier LLM inference engine.
    """
    def __init__(
        self,
        target_config: Optional[ModelConfig] = None,
        draft_config: Optional[ModelConfig] = None,
        draft_k: int = 4,
        temperature: float = 0.7,
        num_physical_cores: Optional[int] = None
    ):
        print("[+] Initializing MyAi Engine...")
        
        # Hardware Setup: Saturate all available CPU cores
        if num_physical_cores is None:
            actual_cores = enable_all_cpu_cores()
            print(f"    -> CPU Affinity: Utilizing 100% of all available CPU cores ({actual_cores} cores active)")
        else:
            pinned, actual_cores = pin_to_physical_cores(num_cores=num_physical_cores)
            print(f"    -> CPU Affinity: Pinned to {actual_cores} cores ({'Success' if pinned else 'Default OS'})")

        self.target_config = target_config or get_target_8b_config(quantized=True, use_sparse_ffn=True)
        self.draft_config = draft_config or get_draft_0_5b_config()
        self.draft_k = draft_k
        self.temperature = temperature
        
        # Initialize models
        print("    -> Building Target Model (Quantized Q4 + Sparse FFN)...")
        self.target_model = TransformerModel(self.target_config)
        self.target_model.eval()

        print("    -> Building Draft Model (0.5B L3-Cache resident)...")
        self.draft_model = TransformerModel(self.draft_config)
        self.draft_model.eval()

        # Speculative Engine
        self.spec_engine = SpeculativeEngine(
            draft_model=self.draft_model,
            target_model=self.target_model,
            draft_len_k=self.draft_k,
            temperature=self.temperature
        )
        
        self.tracker = MemoryTracker()
        print("[+] MyAi Engine Ready.\n")

    @classmethod
    def for_14b_under_4gb(cls, **kwargs) -> "MyAiEngine":
        """Builds an engine configured specifically to run 14B models under 4 GB RAM."""
        cfg_14b = get_target_14b_under4gb_config()
        return cls(target_config=cfg_14b, **kwargs)

    @classmethod
    def for_30b_under_8gb(cls, **kwargs) -> "MyAiEngine":
        """Builds an engine configured specifically to run 30B/32B models under 8 GB RAM."""
        cfg_30b = get_target_30b_under8gb_config()
        return cls(target_config=cfg_30b, **kwargs)

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 16
    ) -> Dict[str, Any]:
        """
        Executes speculative decoding pipeline with live memory tracking.
        """
        self.tracker.start()
        self.spec_engine.reset_stats()
        
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        generated_ids = list(prompt_ids)
        
        tokens_emitted = 0
        rounds = 0
        
        # Calculate theoretical target forward pass memory cost
        target_step_bytes = self.target_model.calculate_single_token_memory_traffic()
        
        while tokens_emitted < max_new_tokens:
            rounds += 1
            curr_tensor = torch.tensor([generated_ids], dtype=torch.long)
            
            # Run one speculative draft & verify cycle
            accepted_tokens, stats = self.spec_engine.generate_step(curr_tensor)
            
            # Log memory traffic: 1 sweep of the Target model verifies all candidate tokens
            self.tracker.log_weight_read(target_step_bytes)
            
            # Append accepted tokens
            for tok in accepted_tokens:
                generated_ids.append(tok)
                tokens_emitted += 1
                self.tracker.log_tokens(1)
                if tokens_emitted >= max_new_tokens:
                    break
                    
        perf_metrics = self.tracker.stop()
        perf_metrics.update({
            "total_rounds": rounds,
            "total_drafted": self.spec_engine.total_drafted,
            "total_accepted": self.spec_engine.total_accepted,
            "acceptance_ratio": (self.spec_engine.total_accepted / max(self.spec_engine.total_drafted, 1)),
            "output_tokens": generated_ids[len(prompt_ids):]
        })
        return perf_metrics

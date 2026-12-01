"""
Core computational components for MyAi Engine:
- quantization: Block-wise 4-bit (INT4 / Q4) compression.
- sparsity: PowerInfer-style Neuron activation prediction & Sparse FFN.
- speculative: Speculative decoding draft-verification engine with rejection sampling.
- hardware: CPU affinity and DRAM memory movement tracker.
- pruning: Vocabulary trimming, depth pruning, and sequential layer streaming.
- domain_router: Task routing micro-classifier for specialized compact models.
"""

from core.quantization import QuantizedLinearQ4, quantize_to_q4, dequantize_q4
from core.sparsity import NeuronPredictor, SparseFFN, DynamicActivationSparsity
from core.speculative import SpeculativeEngine, verify_candidate_tokens, AdaptiveSpeculativeEngine, SpeculativeSlicedEngine
from core.hardware import pin_to_physical_cores, enable_all_cpu_cores, MemoryTracker
from core.pruning import VocabPruner, LayerPruner, LayerStreamingPipeline, BlockInfluencePruning14B
from core.domain_router import DomainRouter, Domain
from core.speculative import AdaptiveSpeculativeEngine
from core.gguf_parser import (
    GGUFReader,
    GGUFModel,
    GGMLType,
    find_ollama_gguf_blobs,
    resolve_ollama_model_blob,
    extract_gguf_vocabulary,
    list_available_models,
    get_ollama_base_dirs
)
from core.kv_cache import KVCache, PagedKVCache, ActivationScratchpad
from core.layer_streaming import GGUFLayerStreamer, LayerTensorManifest, LayerStreamingForwardEngine
from core.smooth_streamer import FluidTokenStreamer
from core.scout_router import ScoutRouter, ExecutionTier, ScoutDecision
from core.compact_vocab import (
    CompactVocabulary,
    pack_uint24,
    unpack_uint24,
    pack_token_sequence,
    unpack_token_sequence,
    get_or_create_compact_vocab,
)
from core.unified_model import (
    UnifiedModel,
    UnifiedModelWriter,
    UnifiedForwardEngine,
)

__all__ = [
    "QuantizedLinearQ4",
    "quantize_to_q4",
    "dequantize_q4",
    "NeuronPredictor",
    "SparseFFN",
    "DynamicActivationSparsity",
    "SpeculativeEngine",
    "verify_candidate_tokens",
    "pin_to_physical_cores",
    "enable_all_cpu_cores",
    "MemoryTracker",
    "VocabPruner",
    "LayerPruner",
    "LayerStreamingPipeline",
    "DomainRouter",
    "Domain",
    "AdaptiveSpeculativeEngine",
    "SpeculativeSlicedEngine",
    "GGUFReader",
    "GGUFModel",
    "GGMLType",
    "find_ollama_gguf_blobs",
    "resolve_ollama_model_blob",
    "extract_gguf_vocabulary",
    "list_available_models",
    "get_ollama_base_dirs",
    "KVCache",
    "PagedKVCache",
    "ActivationScratchpad",
    "GGUFLayerStreamer",
    "ScoutRouter",
    "ExecutionTier",
    "ScoutDecision",
    "LayerTensorManifest",
    "LayerStreamingForwardEngine",
    "FluidTokenStreamer",
    "CompactVocabulary",
    "pack_uint24",
    "unpack_uint24",
    "pack_token_sequence",
    "unpack_token_sequence",
    "get_or_create_compact_vocab",
    "UnifiedModel",
    "UnifiedModelWriter",
    "UnifiedForwardEngine"
]

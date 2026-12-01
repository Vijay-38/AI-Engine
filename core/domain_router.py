"""
Domain Routing & Task Classifier.
Dispatches incoming prompts to compact domain-specific specialist models
(e.g., Python 3B vs C++ 1.5B) rather than maintaining a monolithic 8B generalist.
"""

import re
from enum import Enum
from typing import Dict, Any, List


class Domain(Enum):
    PYTHON = "python"
    CPP = "cpp"
    GENERAL = "general"
    MATH = "math"


class DomainRouter:
    """
    Lightweight micro-router that classifies prompt domain and maps
    to the optimal compact specialist model.
    """
    def __init__(self):
        # Domain feature signals
        self.python_keywords = {
            "python", "def ", "import ", "numpy", "pandas", "torch", "class ",
            "self", "lambda", "pip", "pytest", "list comprehension", "dict", "tuple", "async def"
        }
        self.cpp_keywords = {
            "c++", "cpp", "#include", "std::", "template<", "pointer", "malloc",
            "free", "nullptr", "cout", "cin", "vector<", "constexpr", "unique_ptr", "shared_ptr"
        }
        self.math_keywords = {
            "integral", "derivative", "matrix", "eigenvalue", "proof", "theorem",
            "equation", "solve for x", "probability", "gradient"
        }

        # Model registry: specialized models by domain
        self.model_registry = {
            Domain.PYTHON: {
                "name": "Qwen2.5-Coder-3B-Q4",
                "param_size": "3.0B",
                "ram_footprint_gb": 1.75,
                "strengths": "Python coding, PyTorch, scripts, debugging"
            },
            Domain.CPP: {
                "name": "DeepSeek-Coder-1.3B-Q4",
                "param_size": "1.3B",
                "ram_footprint_gb": 0.85,
                "strengths": "C/C++ algorithms, pointers, memory safety"
            },
            Domain.MATH: {
                "name": "Qwen2.5-Math-1.5B-Q4",
                "param_size": "1.5B",
                "ram_footprint_gb": 0.95,
                "strengths": "Mathematical derivations, algebraic reasoning"
            },
            Domain.GENERAL: {
                "name": "Llama-3.2-3B-Q4",
                "param_size": "3.0B",
                "ram_footprint_gb": 1.80,
                "strengths": "General QA, conversation, text reasoning"
            }
        }

    def route(self, prompt: str) -> Dict[str, Any]:
        """
        Classifies prompt domain and returns routing decision.
        """
        p_lower = prompt.lower()
        
        py_score = sum(1 for kw in self.python_keywords if kw in p_lower)
        cpp_score = sum(1 for kw in self.cpp_keywords if kw in p_lower)
        math_score = sum(1 for kw in self.math_keywords if kw in p_lower)
        
        scores = [
            (Domain.PYTHON, py_score * 1.5),  # Slight bias towards Python for coder prompts
            (Domain.CPP, cpp_score * 1.8),    # Strong weight on explicit C++ indicators
            (Domain.MATH, math_score * 1.4)
        ]
        
        best_domain, best_score = max(scores, key=lambda x: x[1])
        if best_score < 1.0:
            best_domain = Domain.GENERAL
            
        specialist = self.model_registry[best_domain]
        
        return {
            "domain": best_domain.value,
            "selected_model": specialist["name"],
            "model_size": specialist["param_size"],
            "ram_footprint_gb": specialist["ram_footprint_gb"],
            "strengths": specialist["strengths"],
            "routing_confidence": min(max(best_score / 3.0, 0.5), 1.0)
        }

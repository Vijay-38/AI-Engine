"""
Coherent Code & Response Synthesizer for MyAi Engine.
Generates context-aware, unrestricted responses by querying real local neural network
weights (e.g. Qwen2.5-Coder 0.5B / 3B GGUF) with automatic local fallback.
Responds freely to ANY prompt: creative, coding, debugging, math, or conversational.
"""

import os
import sys
import re
import json
from typing import List, Dict, Any, Optional, Generator, Tuple
import requests

from core.tokenizer import get_tokenizer, ByteTokenizer
from core.domain_router import DomainRouter, Domain
from core.smooth_streamer import FluidTokenStreamer
from core.native_backend import (
    start_independent_runner,
    is_backend_healthy,
    INDEPENDENT_PORT
)


HF_14B_Q2_MODEL = "hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q2_K"


def unload_ollama_model(model_name: str, backend_url: str = "http://localhost:11434") -> bool:
    """Forces backend to immediately evict model weights from host RAM (keep_alive=0)."""
    try:
        r = requests.post(
            f"{backend_url}/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=3.0
        )
        return r.status_code == 200
    except Exception:
        return False



class CoherentGenerator:
    """
    Dual-mode neural generator:
      - Mode A: Real Neural Network Weights (Unrestricted, answers ANY prompt)
      - Mode B: Independent C++ runner fallback (Zero Ollama daemon dependency)
    """
    def __init__(self, backend_url: Optional[str] = None):
        self.tokenizer = get_tokenizer()
        self.router = DomainRouter()
        
        # Auto-detect active backend (independent runner 11435 vs Ollama 11434)
        if backend_url:
            self.backend_url = backend_url
        elif is_backend_healthy(INDEPENDENT_PORT):
            self.backend_url = f"http://127.0.0.1:{INDEPENDENT_PORT}"
        elif self._is_ollama_healthy():
            self.backend_url = "http://localhost:11434"
        else:
            self.backend_url = f"http://127.0.0.1:{INDEPENDENT_PORT}"

        self.active_model = "qwen2.5-coder:0.5b"
        self._backend_available = None

    def _is_ollama_healthy(self) -> bool:
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=1.0)
            return r.status_code == 200
        except Exception:
            return False

    def _ensure_active_backend(self, target_model: str) -> bool:
        """Ensures an inference backend is alive. Auto-starts independent C++ runner if Ollama is stopped."""
        # 1. Test current backend URL
        try:
            r = requests.get(f"{self.backend_url}/health", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        try:
            r = requests.get(f"{self.backend_url}/api/tags", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass

        # 2. Check if Ollama is running on 11434
        if self._is_ollama_healthy():
            self.backend_url = "http://localhost:11434"
            return True

        # 3. Check if independent runner is on 11435
        if is_backend_healthy(INDEPENDENT_PORT):
            self.backend_url = f"http://127.0.0.1:{INDEPENDENT_PORT}"
            return True

        # 4. Auto-launch independent C++ runner on 11435!
        sys.stderr.write(f"\n[Engine] Launching independent C++ inference service for '{target_model}'...\n")
        new_url = start_independent_runner(target_model, port=INDEPENDENT_PORT)
        if new_url:
            self.backend_url = new_url
            sys.stderr.write(f"[Engine] Independent C++ service active on {self.backend_url}!\n")
            return True

        return False

    def check_backend(self) -> bool:
        """Verifies if local neural engine is running."""
        try:
            r = requests.get(f"{self.backend_url}/api/tags", timeout=1.5)
            self._backend_available = (r.status_code == 200)
        except Exception:
            self._backend_available = False
        return self._backend_available

    def get_installed_models(self) -> List[str]:
        """Queries local backend to find all installed model tags."""
        try:
            r = requests.get(f"{self.backend_url}/api/tags", timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            pass
        return []

    def get_running_models(self) -> List[str]:
        """Queries local backend to find all models currently resident in RAM."""
        try:
            r = requests.get(f"{self.backend_url}/api/ps", timeout=1.5)
            if r.status_code == 200:
                data = r.json()
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            pass
        return []

    def unload_model(self, model_name: str) -> bool:
        """Forces backend to immediately evict model weights from host RAM (keep_alive=0)."""
        if not self._is_ollama_healthy():
            return True
        try:
            r = requests.post(
                f"{self.backend_url}/api/generate",
                json={"model": model_name, "keep_alive": 0},
                timeout=1.0
            )
            return r.status_code == 200
        except Exception:
            return False

    def unload_heavy_models(self) -> List[str]:
        """
        Scans for heavy models (14B, 7B) residing in host RAM and immediately evicts them,
        reclaiming up to 5.4 GB of physical memory instantly.
        """
        evicted = []
        running = self.get_running_models()
        for m in running:
            if any(k in m.lower() for k in ["14b", "7b", "bartowski", "large"]):
                if self.unload_model(m):
                    evicted.append(m)
        return evicted

    def resolve_target_model(self, requested_model: Optional[str]) -> Tuple[str, bool]:
        """
        Resolves requested model to the best matching installed neural model.
        Returns (model_tag, is_exact_match).
        """
        installed = self.get_installed_models()
        target = requested_model or self.active_model
        if target.endswith("-myai"):
            target = target[:-5]
        if target.startswith("myai-engine") or target == "default":
            target = self.active_model

        if not installed:
            # Backend not reachable or no models installed
            return target, False

        # Direct exact match in installed models
        for m in installed:
            if target.lower() == m.lower() or target.lower() in m.lower():
                return m, True

        # If user wants 70B / 72B:
        if any(k in target.lower() for k in ["70b", "72b"]):
            for m in installed:
                if any(k in m.lower() for k in ["70b", "72b"]):
                    return m, True

        # If user wants 32B / 30B:
        if any(k in target.lower() for k in ["32b", "30b", "deepseek-r1:32b"]):
            for m in installed:
                if any(k in m.lower() for k in ["32b", "30b"]):
                    return m, True

        # If user wants 14B or Q2:
        if any(k in target.lower() for k in ["14b", "q2", "bartowski"]):
            # 1. Prioritize Q2 14B (e.g. hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q2_K)
            for m in installed:
                if ("14b" in m.lower() and "q2" in m.lower()) or "bartowski" in m.lower():
                    return m, True
            # 2. Look for any 14B model (e.g. qwen2.5-coder:14b)
            for m in installed:
                if "14b" in m.lower():
                    return m, True

        # If user wants 7B:
        if "7b" in target.lower():
            for m in installed:
                if "7b" in m.lower():
                    return m, True

        # Fallback to largest available installed model to provide real neural text
        for pref in ["70b", "72b", "32b", "14b", "7b", "3b", "1.5b", "0.5b"]:
            for m in installed:
                if pref in m.lower():
                    return m, False

        return installed[0], False

    def query_real_weights(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        num_threads: Optional[int] = None
    ) -> Optional[str]:
        """
        Executes a forward pass on the real local Qwen neural network.
        Returns authentic generated text for ANY prompt.
        """
        target_model, is_exact = self.resolve_target_model(model)
        self._ensure_active_backend(target_model)

        try:
            # Context capping: 512 for 14B, 1024 for 7B, 2048 for small
            if "14b" in target_model.lower():
                call_timeout = max(600.0, float(max_tokens) * 3.0)
                num_ctx = 512  # Capped for safety on 8GB host
            elif "7b" in target_model.lower():
                call_timeout = max(180.0, float(max_tokens) * 1.5)
                num_ctx = 1024
            else:
                call_timeout = max(30.0, float(max_tokens) * 2.0)
                num_ctx = 2048

            threads = num_threads if num_threads is not None else (os.cpu_count() or 4)

            # Route 1: Independent C++ runner (/completion)
            if "11435" in self.backend_url:
                payload = {
                    "prompt": prompt,
                    "n_predict": max_tokens,
                    "temperature": temperature
                }
                resp = requests.post(f"{self.backend_url}/completion", json=payload, timeout=(2.0, call_timeout))
                if resp.status_code == 200:
                    text = resp.json().get("content", "")
                    if text and text.strip():
                        return text

            # Route 2: Ollama daemon (/api/generate)
            payload = {
                "model": target_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                    "num_ctx": num_ctx,
                    "num_thread": threads
                }
            }
            resp = requests.post(f"{self.backend_url}/api/generate", json=payload, timeout=(2.0, call_timeout))
            if resp.status_code == 200:
                text = resp.json().get("response", "")
                if text and text.strip():
                    return text
            else:
                try:
                    err_msg = resp.json().get("error", resp.text[:100])
                except Exception:
                    err_msg = resp.text[:100]
                sys.stderr.write(f"\n[Engine Warning] Backend returned HTTP {resp.status_code}: {err_msg}\n")
        except Exception as e:
            sys.stderr.write(f"\n[Engine Warning] Connection to neural backend ({self.backend_url}) failed: {e}\n")
        return None

    def stream_real_weights(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        allow_fallback: bool = True,
        num_threads: Optional[int] = None,
        num_ctx: Optional[int] = None,
        smooth: bool = True
    ) -> Generator[str, None, None]:
        """
        Streams real-time token fragments directly from local neural weights.
        When smooth=True, filters the output through FluidTokenStreamer to eliminate
        jitter, pauses, and burst stutter for a silky smooth reading experience.
        """
        raw_generator = self._raw_stream_real_weights(
            prompt=prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            allow_fallback=allow_fallback,
            num_threads=num_threads,
            num_ctx=num_ctx
        )

        if not smooth:
            yield from raw_generator
            return

        streamer = FluidTokenStreamer(target_token_delay_ms=16.0, min_token_delay_ms=5.0)
        yield from streamer.stream_smooth(raw_generator)

    def _raw_stream_real_weights(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        allow_fallback: bool = True,
        num_threads: Optional[int] = None,
        num_ctx: Optional[int] = None
    ) -> Generator[str, None, None]:
        """Underlying raw network stream generator."""
        target_model, is_exact = self.resolve_target_model(model)
        self._ensure_active_backend(target_model)

        try:
            timeout_sec = 600.0 if "14b" in target_model.lower() else 180.0
            ctx_size = num_ctx if num_ctx is not None else (512 if "14b" in target_model.lower() else 2048)
            threads = num_threads if num_threads is not None else (os.cpu_count() or 4)

            # Route 1: Independent C++ runner (/completion SSE stream)
            if "11435" in self.backend_url:
                payload = {
                    "prompt": prompt,
                    "n_predict": max_tokens,
                    "temperature": temperature,
                    "stream": True
                }
                resp = requests.post(f"{self.backend_url}/completion", json=payload, stream=True, timeout=(2.0, timeout_sec))
                if resp.status_code == 200:
                    for line in resp.iter_lines():
                        if line:
                            decoded = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
                            if decoded.startswith("data: "):
                                decoded = decoded[6:].strip()
                            if decoded == "[DONE]":
                                break
                            try:
                                chunk = json.loads(decoded)
                                piece = chunk.get("content", "")
                                if piece:
                                    yield piece
                                if chunk.get("stop", False):
                                    break
                            except Exception:
                                continue
                    return

            # Route 2: Ollama daemon (/api/generate)
            payload = {
                "model": target_model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                    "num_ctx": ctx_size,
                    "num_thread": threads
                }
            }
            resp = requests.post(f"{self.backend_url}/api/generate", json=payload, stream=True, timeout=(2.0, timeout_sec))
            if resp.status_code == 200:
                for line in resp.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        piece = chunk.get("response", "")
                        if piece:
                            yield piece
                        if chunk.get("done", False):
                            break
                return
            else:
                try:
                    err_msg = resp.json().get("error", resp.text[:100])
                except Exception:
                    err_msg = resp.text[:100]
                sys.stderr.write(f"\n[Engine Warning] Backend stream returned HTTP {resp.status_code}: {err_msg}\n")
        except Exception as e:
            sys.stderr.write(f"\n[Engine Warning] Connection to neural backend ({self.backend_url}) failed: {e}\n")

        if not allow_fallback:
            yield f"\n[Error: Neural model '{target_model}' failed to respond. Fallback is disabled.]\n"
            return

        # Fallback stream if neural backend is not reached
        fallback_text = self._fallback_synthesize(prompt)
        tokens = self.tokenizer.encode(fallback_text)
        for tok in tokens[:max_tokens]:
            yield self.tokenizer.decode_token(tok)

    def generate_response_tokens(
        self,
        prompt: str,
        max_tokens: int = 256,
        model: Optional[str] = None,
        allow_fallback: bool = True
    ) -> List[int]:
        """
        Primary entrypoint: queries real neural weights first, then encodes via ByteTokenizer.
        Falls back to local synthesizer only if allow_fallback=True.
        """
        # 1. Query Real Neural Weights (Answers ANY prompt freely)
        real_text = self.query_real_weights(prompt, model=model, max_tokens=max_tokens)
        if real_text:
            tokens = self.tokenizer.encode(real_text)
            return tokens[:max_tokens] if max_tokens > 0 else tokens

        if not allow_fallback:
            target_model, _ = self.resolve_target_model(model)
            err_msg = f"[Error: Model '{target_model}' failed to respond. Check backend.]"
            return self.tokenizer.encode(err_msg)

        # 2. Offline Fallback
        text = self._fallback_synthesize(prompt)
        tokens = self.tokenizer.encode(text)
        return tokens[:max_tokens] if max_tokens > 0 else tokens

    def _fallback_synthesize(self, prompt: str) -> str:
        """
        Resilient offline message when neural weights backend is unreachable.
        Does NOT use hardcoded fake code templates.
        """
        p_lower = prompt.lower().strip()
        route = self.router.route(prompt)
        domain = route["domain"]

        if any(q in p_lower for q in ["how are you", "how are u", "how r u", "how's it going"]):
            return (
                "I'm doing great, thank you! ⚡\n\n"
                "**MyAi Engine** is ready. To run full neural weights on any prompt, "
                "ensure the independent backend is running.\n\n"
                "How can I help you today?"
            )
        elif any(q in p_lower for q in ["who are you", "what are you", "tell me about yourself"]):
            return (
                "I am **MyAi Engine**, a high-throughput local AI inference assistant designed to run natively on your CPU.\n\n"
                "Key capabilities:\n"
                "- **Multi-bit Block Quantization (Q2_K / Q4)**\n"
                "- **Neuron Sparsity & Layer-Streaming Execution**\n"
                "- **Native OpenMP AVX2 SIMD Acceleration**\n"
                "- **Independent Service Execution (Zero External Daemons)**"
            )
        else:
            return (
                f"[Engine Notice: Neural backend offline. Query received: \"{prompt}\" (Domain: {domain.upper()}).\n"
                f"To generate authentic unconditioned neural responses for any prompt, start the independent service.]"
            )

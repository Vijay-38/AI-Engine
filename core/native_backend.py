"""
Independent Native C++ Inference Backend Manager for MyAi Engine (Option B).
Allows running any downloaded GGUF model directly on CPU with native AVX2 SIMD,
completely independent of Ollama service (zero external daemons).
"""

import os
import sys
import time
import glob
import subprocess
import requests
from typing import Optional, Dict, Any, List

from core.gguf_parser import resolve_ollama_model_blob, find_ollama_gguf_blobs


INDEPENDENT_PORT = 11435
_ACTIVE_BACKEND_PROCESS: Optional[subprocess.Popen] = None
_ACTIVE_BACKEND_MODEL: Optional[str] = None


def find_llama_server_binary() -> Optional[str]:
    """
    Finds the native C++ llama-server binary on Windows or Linux.
    """
    candidates = []

    # 1. Environment variable override
    env_bin = os.environ.get("LLAMA_SERVER_BIN")
    if env_bin and os.path.isfile(env_bin):
        return os.path.abspath(env_bin)

    # 2. Check PATH
    import shutil
    path_bin = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if path_bin:
        return os.path.abspath(path_bin)

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates.extend([
            os.path.join(local_app, "Programs", "Ollama", "lib", "ollama", "llama-server.exe"),
            os.path.join(os.path.dirname(__file__), "..", "csrc", "llama-server.exe"),
            r"C:\Users\viraj\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe",
        ])
    else:
        # Ubuntu Linux standard locations
        home = os.path.expanduser("~")
        candidates.extend([
            "/usr/lib/ollama/llama-server",
            "/usr/share/ollama/lib/ollama/llama-server",
            "/usr/local/lib/ollama/llama-server",
            "/usr/local/bin/llama-server",
            os.path.join(home, ".ollama", "lib", "ollama", "llama-server"),
        ])
        # Ollama CPU runner locations on Linux
        linux_runners = glob.glob("/usr/lib/ollama/runners/*/ollama_llama_server") + \
                        glob.glob("/usr/share/ollama/lib/ollama/runners/*/ollama_llama_server") + \
                        glob.glob(os.path.join(home, ".ollama", "runners", "*", "ollama_llama_server"))
        candidates.extend(linux_runners)

    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.abspath(p)

    return None


def is_backend_healthy(port: int = INDEPENDENT_PORT, timeout: float = 1.0) -> bool:
    """Checks if the independent C++ backend is responsive."""
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def start_independent_runner(
    model_tag_or_path: str,
    port: int = INDEPENDENT_PORT,
    ctx_size: int = 512,
    threads: Optional[int] = None,
    draft_model: Optional[str] = None,
    wait_ready_sec: float = 90.0
) -> Optional[str]:
    """
    Starts the native C++ inference server independently on the specified port.
    Supports native multi-token speculative draft decoding (-md <draft_model> --spec-draft-n-max 4).
    Returns the base URL (e.g. 'http://127.0.0.1:11435') on success, or None on failure.
    """
    global _ACTIVE_BACKEND_PROCESS, _ACTIVE_BACKEND_MODEL

    # If backend is already running with this model, return URL
    if is_backend_healthy(port) and _ACTIVE_BACKEND_MODEL == model_tag_or_path:
        return f"http://127.0.0.1:{port}"

    # Resolve physical GGUF binary path
    if os.path.isfile(model_tag_or_path):
        gguf_path = os.path.abspath(model_tag_or_path)
    else:
        gguf_path = resolve_ollama_model_blob(model_tag_or_path)

    if not gguf_path or not os.path.isfile(gguf_path):
        sys.stderr.write(f"[Engine] Could not locate GGUF binary for: {model_tag_or_path}\n")
        return None

    # Locate llama-server executable
    server_bin = find_llama_server_binary()
    if not server_bin:
        sys.stderr.write("[Engine] Native llama-server binary not found on system.\n")
        return None

    # Resolve speculative draft model if available
    draft_gguf = None
    if draft_model:
        draft_gguf = draft_model if os.path.isfile(draft_model) else resolve_ollama_model_blob(draft_model)
    elif "14b" in str(model_tag_or_path).lower() or "myai" in str(model_tag_or_path).lower():
        draft_gguf = resolve_ollama_model_blob("qwen2.5-coder:0.5b")

    num_threads = threads if threads is not None else (os.cpu_count() or 4)

    # If an old process was started by us, terminate it first
    if _ACTIVE_BACKEND_PROCESS is not None:
        try:
            _ACTIVE_BACKEND_PROCESS.terminate()
            _ACTIVE_BACKEND_PROCESS.wait(timeout=3.0)
        except Exception:
            pass
        _ACTIVE_BACKEND_PROCESS = None

    cmd = [
        server_bin,
        "-m", gguf_path,
        "-c", str(ctx_size),
        "-t", str(num_threads),
        "--port", str(port),
        "-lv", "0"  # Quiet log verbosity
    ]
    if draft_gguf and os.path.isfile(draft_gguf):
        cmd.extend(["-md", draft_gguf, "--spec-draft-n-max", "8"])

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=(sys.platform != "win32")
        )
        _ACTIVE_BACKEND_PROCESS = proc
        _ACTIVE_BACKEND_MODEL = model_tag_or_path

        # Poll until /health responds
        start_t = time.time()
        while time.time() - start_t < wait_ready_sec:
            if is_backend_healthy(port, timeout=0.5):
                return f"http://127.0.0.1:{port}"
            if proc.poll() is not None:
                sys.stderr.write(f"[Engine] Native C++ server exited prematurely with code {proc.returncode}\n")
                return None
            time.sleep(0.5)

        sys.stderr.write(f"[Engine] Native C++ server timed out after {wait_ready_sec}s.\n")
        stop_independent_runner()
        return None
    except Exception as e:
        sys.stderr.write(f"[Engine] Failed to launch independent C++ backend: {e}\n")
        return None


def stop_independent_runner():
    """Stops the active independent C++ server if running."""
    global _ACTIVE_BACKEND_PROCESS, _ACTIVE_BACKEND_MODEL
    if _ACTIVE_BACKEND_PROCESS is not None:
        try:
            _ACTIVE_BACKEND_PROCESS.terminate()
            _ACTIVE_BACKEND_PROCESS.wait(timeout=3.0)
        except Exception:
            pass
        _ACTIVE_BACKEND_PROCESS = None
        _ACTIVE_BACKEND_MODEL = None

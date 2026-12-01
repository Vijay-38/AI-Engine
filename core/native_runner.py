"""
Python Invoker & Orchestrator for the Dedicated Native C++ Runtime (Plan C: myai-runner).
Bypasses the Python GIL and ctypes marshalling overhead, running directly on physical DRAM.
"""

import os
import sys
import subprocess
import platform
from typing import Iterator, Optional


def get_native_runner_binary_path() -> Optional[str]:
    """Resolves path to the compiled myai-runner native executable."""
    is_windows = platform.system() == "Windows"
    bin_name = "myai-runner.exe" if is_windows else "myai-runner"
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    candidates = [
        os.path.join(root_dir, bin_name),
        os.path.join(root_dir, "csrc", bin_name)
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK if not is_windows else os.F_OK):
            return c

    # Attempt auto-compilation if binary is missing (e.g. fresh Linux clone)
    try:
        import compile
        compile.compile_native_runner()
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK if not is_windows else os.F_OK):
                return c
    except Exception:
        pass

    return None


def run_native_cpp_streaming(
    slices_dir: str,
    prompt: str,
    max_tokens: int = 150,
    max_ctx: int = 2048,
    num_threads: Optional[int] = None
) -> Iterator[str]:
    """
    Executes the standalone C++ runner in streaming mode.
    Streams stdout tokens chunk-by-chunk to the consumer.
    """
    bin_path = get_native_runner_binary_path()
    if not bin_path:
        # Attempt auto-compilation
        try:
            import compile
            compile.compile_native_runner()
            bin_path = get_native_runner_binary_path()
        except Exception:
            pass

    if not bin_path:
        raise FileNotFoundError(
            "Native runner executable (myai-runner) not found. Run 'python compile.py' first."
        )

    cmd = [
        bin_path,
        "--layers", os.path.abspath(slices_dir),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--ctx", str(max_ctx)
    ]
    if num_threads:
        cmd.extend(["--threads", str(num_threads)])

    try:
        from core.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
        chatml = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        tokens = tokenizer.encode(chatml)
        if not tokens:
            tokens = tokenizer.encode(prompt)
        if tokens:
            tokens_arg = ",".join(str(t) for t in tokens)
            cmd.extend(["--tokens", tokens_arg])
    except Exception:
        pass

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    streaming_started = False
    buffer = ""
    while True:
        char = process.stdout.read(1)
        if not char:
            break
        if not streaming_started:
            buffer += char
            if "Streaming Output >" in buffer:
                streaming_started = True
                buffer = ""
            continue
        buffer += char
        if "----------------------------------------------------------------------" in buffer:
            break
        if len(buffer) > 70:
            buffer = buffer[-70:]
        yield char

    process.stdout.close()
    process.wait()

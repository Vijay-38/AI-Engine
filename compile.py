"""
Unified compiler script for MyAi Engine:
1. Compiles native C++ AVX2 SIMD shared library (csrc/quant_gemv.cpp -> .dll / .so)
2. Compiles all Python modules to optimized bytecode (.pyc)
Works seamlessly on Windows (MinGW/GCC/MSVC) and Linux (GCC/Clang).
"""

import os
import sys
import subprocess
import platform
import compileall


def compile_cpp_kernels():
    print("[1/3] Compiling C++ AVX2 SIMD Shared Library...")
    csrc_dir = os.path.join(os.path.dirname(__file__), "csrc")
    src_file = os.path.join(csrc_dir, "quant_gemv.cpp")
    
    is_windows = platform.system() == "Windows"
    lib_name = "libquant_gemv.dll" if is_windows else "libquant_gemv.so"
    out_file = os.path.join(csrc_dir, lib_name)

    # Compiler search: g++, clang++
    import shutil
    compiler = shutil.which("g++") or shutil.which("clang++") or "g++"
    # -march=native automatically detects the host CPU's instruction set (AVX, AVX2, AVX-512, SSE4.2, etc.) safely
    # -fopenmp parallelizes matrix-vector multiplications across all physical CPU cores
    flags = ["-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17"]
    if is_windows:
        flags += ["-static-libgcc", "-static-libstdc++"]
    
    cmd = [compiler] + flags + [src_file, "-o", out_file]
    print(f"      Command: {' '.join(cmd)}")
    
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            print(f"      [OK] Compiled native kernel with OpenMP: {out_file} ({os.path.getsize(out_file):,} bytes)")
            return True
        else:
            print(f"      [!] Retrying without -fopenmp...")
            fallback_flags = ["-O3", "-march=native", "-shared", "-fPIC", "-std=c++17"]
            if is_windows:
                fallback_flags += ["-static-libgcc", "-static-libstdc++"]
            res2 = subprocess.run([compiler] + fallback_flags + [src_file, "-o", out_file],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res2.returncode == 0:
                print(f"      [OK] Compiled native kernel (single-threaded fallback): {out_file} ({os.path.getsize(out_file):,} bytes)")
                return True
            print(f"      [!] Warning: C++ compilation failed:\n{res2.stderr}")
            return False
    except Exception as e:
        print(f"      [!] Compiler '{compiler}' not found ({e}). Falling back to pure PyTorch kernels.")
        return False


def compile_native_runner():
    print("[2/3] Compiling Dedicated Native C++ Runtime (Plan C: myai-runner)...")
    csrc_dir = os.path.join(os.path.dirname(__file__), "csrc")
    runner_src = os.path.join(csrc_dir, "runner.cpp")
    if not os.path.isfile(runner_src):
        return True

    is_windows = platform.system() == "Windows"
    runner_name = "myai-runner.exe" if is_windows else "myai-runner"
    out_file = os.path.join(csrc_dir, runner_name)
    root_file = os.path.join(os.path.dirname(__file__), runner_name)

    import shutil
    compiler = shutil.which("g++") or shutil.which("clang++") or "g++"
    flags = ["-O3", "-march=native", "-fopenmp", "-std=c++17"]
    if is_windows:
        flags += ["-static", "-static-libgcc", "-static-libstdc++"]

    cmd = [compiler] + flags + [runner_src, "-o", out_file]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            print(f"      [OK] Compiled native standalone runner: {out_file} ({os.path.getsize(out_file):,} bytes)")
            # Copy to workspace root for convenient terminal execution
            try:
                shutil.copy2(out_file, root_file)
            except Exception:
                pass
            return True
        else:
            fallback_flags = ["-O3", "-march=native", "-std=c++17"]
            if is_windows:
                fallback_flags += ["-static", "-static-libgcc", "-static-libstdc++"]
            res2 = subprocess.run([compiler] + fallback_flags + [runner_src, "-o", out_file],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res2.returncode == 0:
                print(f"      [OK] Compiled native standalone runner (single-threaded fallback): {out_file}")
                try:
                    shutil.copy2(out_file, root_file)
                except Exception:
                    pass
                return True
            print(f"      [!] Warning: Native runner compilation failed:\n{res2.stderr}")
            return False
    except Exception as e:
        print(f"      [!] Compiler '{compiler}' not found ({e}).")
        return False


def compile_python_bytecode():
    print("[3/3] Compiling Python Modules to Bytecode (.pyc)...")
    base_dir = os.path.dirname(__file__) or "."
    
    success = compileall.compile_dir(
        base_dir,
        maxlevels=10,
        force=True,
        quiet=1,
        optimize=2  # Optimize bytecode (strips docstrings/asserts)
    )
    if success:
        print("      [OK] All Python modules compiled to optimized bytecode.")
    else:
        print("      [!] Some files had compilation warnings.")
    return success


def main():
    print("=" * 70)
    print("             MYAI ENGINE: FULL SYSTEM COMPILATION                    ")
    print("=" * 70)
    
    cpp_ok = compile_cpp_kernels()
    runner_ok = compile_native_runner()
    py_ok = compile_python_bytecode()
    
    print("=" * 70)
    if py_ok and cpp_ok and runner_ok:
        print(" [SUCCESS] All C++ and Python files compiled successfully!")
    else:
        print(" [PARTIAL] Compilation finished with notes.")
    print("=" * 70)


if __name__ == "__main__":
    main()

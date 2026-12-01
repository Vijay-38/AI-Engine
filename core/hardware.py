"""
Hardware management, CPU core pinning, and memory movement tracking.
First-class support for both Linux (sched_setaffinity, sysfs topology, madvise HugePages)
and Windows (SetProcessAffinityMask).
"""

import os
import ctypes
import platform
import time
import glob
from typing import Dict, Any, List, Set, Optional, Tuple


def get_linux_physical_cores() -> List[int]:
    """
    Parses Linux sysfs (/sys/devices/system/cpu/) to determine distinct physical
    core IDs, avoiding SMT/hyperthreaded siblings.
    """
    physical_cores = []
    seen_core_ids: Set[str] = set()

    cpu_dirs = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"))
    for cpu_dir in cpu_dirs:
        core_id_file = os.path.join(cpu_dir, "topology", "core_id")
        if os.path.isfile(core_id_file):
            try:
                with open(core_id_file, "r") as f:
                    core_id = f.read().strip()
                cpu_num = int(os.path.basename(cpu_dir).replace("cpu", ""))
                if core_id not in seen_core_ids:
                    seen_core_ids.add(core_id)
                    physical_cores.append(cpu_num)
            except Exception:
                continue

    if not physical_cores:
        # Fallback heuristic: alternate cores
        total_cpus = os.cpu_count() or 4
        physical_cores = list(range(0, total_cpus, 2))

    return physical_cores


def get_linux_cache_info() -> Dict[str, str]:
    """
    Reads Linux CPU cache hierarchy (L1i, L1d, L2, L3) from sysfs.
    """
    cache_info = {}
    cache_dirs = sorted(glob.glob("/sys/devices/system/cpu/cpu0/cache/index*"))
    for c_dir in cache_dirs:
        level_file = os.path.join(c_dir, "level")
        type_file = os.path.join(c_dir, "type")
        size_file = os.path.join(c_dir, "size")
        if os.path.isfile(level_file) and os.path.isfile(size_file):
            try:
                with open(level_file, "r") as f:
                    level = f.read().strip()
                with open(type_file, "r") as f:
                    ctype = f.read().strip()
                with open(size_file, "r") as f:
                    size = f.read().strip()
                cache_info[f"L{level}_{ctype}"] = size
            except Exception:
                continue
    return cache_info


def enable_linux_hugepages(data_ptr: int, size_in_bytes: int) -> bool:
    """
    Advises the Linux kernel to back a memory buffer with 2MB Transparent
    HugePages (MADV_HUGEPAGE = 14) and optimize for sequential streaming (MADV_SEQUENTIAL = 2).
    Eliminates TLB misses during weight matrix sweeps.
    """
    if platform.system() != "Linux":
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        MADV_HUGEPAGE = 14
        MADV_SEQUENTIAL = 2
        # Align to page boundary
        page_size = 4096
        aligned_ptr = data_ptr & ~(page_size - 1)
        aligned_size = size_in_bytes + (data_ptr - aligned_ptr)
        
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        
        res1 = libc.madvise(ctypes.c_void_p(aligned_ptr), ctypes.c_size_t(aligned_size), MADV_HUGEPAGE)
        res2 = libc.madvise(ctypes.c_void_p(aligned_ptr), ctypes.c_size_t(aligned_size), MADV_SEQUENTIAL)
        return (res1 == 0 or res2 == 0)
    except Exception:
        return False


def enable_all_cpu_cores() -> int:
    """
    Unlocks and binds the process to 100% of all available CPU cores (physical + logical).
    Configures OS process affinity, PyTorch thread pools, OpenMP, MKL, and BLAS
    to maximize compute saturation and throughput across all available cores.
    Returns the total active CPU cores utilized.
    """
    total_cpus = os.cpu_count() or 4
    system = platform.system()

    # 1. OS Process Affinity: Remove any core limits and grant full affinity to all cores
    if system == "Linux":
        try:
            all_cores = set(range(total_cpus))
            os.sched_setaffinity(0, all_cores)
        except Exception:
            pass
    elif system == "Windows":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            mask = (1 << total_cpus) - 1
            kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
        except Exception:
            pass

    # 2. Concurrency environment variables for native libraries (OpenMP, MKL, OpenBLAS)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = str(total_cpus)
    os.environ["MKL_NUM_THREADS"] = str(total_cpus)
    os.environ["OPENBLAS_NUM_THREADS"] = str(total_cpus)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(total_cpus)
    os.environ["NUMEXPR_NUM_THREADS"] = str(total_cpus)

    # 3. PyTorch thread scaling
    try:
        import torch
        torch.set_num_threads(total_cpus)
        torch.set_num_interop_threads(max(1, total_cpus // 2))
    except Exception:
        pass

    return total_cpus


def pin_to_physical_cores(num_cores: Optional[int] = None) -> Tuple[bool, int]:
    """
    Pins the current process to compute cores. If num_cores is None or exceeds physical count,
    uses all available physical cores.
    Returns (success_boolean, actual_number_of_cores_pinned).
    """
    system = platform.system()
    total_cpus = os.cpu_count() or 4
    target_num = num_cores if num_cores is not None else total_cpus

    if system == "Linux":
        try:
            # Query Linux sysfs for exact physical core indices
            phys_cores = get_linux_physical_cores()
            actual_count = min(target_num, len(phys_cores)) if phys_cores else min(target_num, max(1, total_cpus // 2))
            target_cores = set(phys_cores[:actual_count]) if phys_cores else {i * 2 for i in range(actual_count)}
            os.sched_setaffinity(0, target_cores)
            return True, len(target_cores)
        except Exception:
            return False, 0
    elif system == "Windows":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentProcess()
            # If target covers all available cores, grant full mask
            if target_num >= total_cpus:
                mask = (1 << total_cpus) - 1
                actual_count = total_cpus
            else:
                actual_count = min(target_num, total_cpus)
                # For partial cores on hybrid/SMT CPUs, prioritize real physical core count safely
                mask = 0
                if total_cpus >= 2 * actual_count:
                    # System likely has full 2-way SMT; alternate cores
                    for i in range(actual_count):
                        mask |= (1 << (i * 2))
                else:
                    # Hybrid (P+E cores) or SMT disabled; assign contiguous cores
                    mask = (1 << actual_count) - 1
            success = kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
            return bool(success), actual_count
        except Exception:
            return False, 0
    return False, 0


class MemoryTracker:
    """
    Tracks theoretical and observed DRAM memory bus traffic (GB)
    during token generation across FP16, Quantized, Sparse, and Speculative pipelines.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.bytes_read_dram = 0
        self.tokens_generated = 0
        self.start_time = None
        self.end_time = None

    def start(self):
        self.reset()
        self.start_time = time.perf_counter()

    def log_weight_read(self, nbytes: int):
        """Record weight bytes streamed from DRAM to CPU caches."""
        self.bytes_read_dram += nbytes

    def log_tokens(self, count: int):
        self.tokens_generated += count

    def stop(self) -> Dict[str, Any]:
        self.end_time = time.perf_counter()
        elapsed = max(self.end_time - self.start_time, 1e-9)
        gb_moved = self.bytes_read_dram / (1024 ** 3)
        tok_per_sec = self.tokens_generated / elapsed
        gb_per_sec = gb_moved / elapsed
        gb_per_token = gb_moved / max(self.tokens_generated, 1)

        return {
            "elapsed_sec": elapsed,
            "tokens_generated": self.tokens_generated,
            "tokens_per_sec": tok_per_sec,
            "dram_data_moved_gb": gb_moved,
            "dram_bandwidth_gb_s": gb_per_sec,
            "gb_moved_per_token": gb_per_token
        }


def get_system_ram_status() -> Dict[str, Any]:
    """
    Queries the host OS for exact physical RAM & swap/pagefile status in real time.
    Supports both Windows (GlobalMemoryStatusEx) and Linux (/proc/meminfo) without external dependencies.
    """
    system = platform.system()
    total_gb = 8.0
    avail_gb = 4.0
    percent_used = 50.0
    swap_total_gb = 0.0
    swap_free_gb = 0.0

    if system == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))

            total_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
            avail_gb = round(stat.ullAvailPhys / (1024 ** 3), 2)
            percent_used = float(stat.dwMemoryLoad)
            swap_total_gb = round(stat.ullTotalPageFile / (1024 ** 3), 2)
            swap_free_gb = round(stat.ullAvailPageFile / (1024 ** 3), 2)
        except Exception:
            pass
    elif system == "Linux":
        try:
            mem_info: Dict[str, float] = {}
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val_str = parts[1].strip().split()[0]
                        mem_info[key] = float(val_str)
            total_kb = mem_info.get("MemTotal", 8 * 1024 * 1024)
            avail_kb = mem_info.get("MemAvailable", mem_info.get("MemFree", 4 * 1024 * 1024))
            total_gb = round(total_kb / (1024 ** 2), 2)
            avail_gb = round(avail_kb / (1024 ** 2), 2)
            used_gb = total_gb - avail_gb
            percent_used = round((used_gb / max(total_gb, 0.1)) * 100.0, 1)

            swap_tot_kb = mem_info.get("SwapTotal", 0.0)
            swap_free_kb = mem_info.get("SwapFree", 0.0)
            swap_total_gb = round(swap_tot_kb / (1024 ** 2), 2)
            swap_free_gb = round(swap_free_kb / (1024 ** 2), 2)
        except Exception:
            pass

    used_gb = round(max(total_gb - avail_gb, 0.0), 2)
    
    # Assess safety status
    if avail_gb < 0.8:
        status_label = "CRITICAL"
    elif avail_gb < 1.5:
        status_label = "CAUTION"
    else:
        status_label = "NORMAL"

    return {
        "platform": system,
        "total_ram_gb": total_gb,
        "available_ram_gb": avail_gb,
        "used_ram_gb": used_gb,
        "percent_used": percent_used,
        "status": status_label,
        "swap_total_gb": swap_total_gb,
        "swap_free_gb": swap_free_gb
    }


class RAMGuard:
    """
    Active memory safety controller for MyAi Engine on consumer 8 GB hardware.
    Monitors live DRAM availability and directs the engine to adjust speculative draft
    budget (K) and trim KV cache to protect against OOM crashes and disk swap thrashing.
    """
    def __init__(self, critical_threshold_gb: float = 0.8, caution_threshold_gb: float = 1.5):
        self.critical_threshold_gb = critical_threshold_gb
        self.caution_threshold_gb = caution_threshold_gb

    def assess(self) -> Dict[str, Any]:
        metrics = get_system_ram_status()
        avail = metrics["available_ram_gb"]

        if avail < self.critical_threshold_gb:
            action = "THROTTLE"
            recommended_max_k = 2
            evict_cache_needed = True
            message = f"CRITICAL RAM ({avail:.2f} GB free): Throttling speculative K=2, evicting KV cache."
        elif avail < self.caution_threshold_gb:
            action = "CAUTION"
            recommended_max_k = 4
            evict_cache_needed = False
            message = f"LOW RAM ({avail:.2f} GB free): Limiting speculative K=4 to prevent swap thrashing."
        else:
            action = "OPTIMAL"
            recommended_max_k = 8
            evict_cache_needed = False
            message = f"HEALTHY RAM ({avail:.2f} GB free): Full speculative speed enabled."

        metrics.update({
            "action": action,
            "recommended_max_k": recommended_max_k,
            "evict_cache_needed": evict_cache_needed,
            "guard_message": message
        })
        return metrics


def trim_system_memory() -> bool:
    """
    Forces the OS and glibc/kernel to immediately release unmapped heap memory back to the system.
    Invokes malloc_trim(0) on Linux or EmptyWorkingSet on Windows.
    """
    import gc
    gc.collect()
    system = platform.system()
    if system == "Linux":
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
            return True
        except Exception:
            pass
    elif system == "Windows":
        try:
            ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
            return True
        except Exception:
            pass
    return False


def unload_ollama_model(model_name: str, backend_url: str = "http://127.0.0.1:11434") -> bool:
    """
    Explicitly forces the local Ollama daemon to immediately unload a model from RAM,
    releasing all model weights (e.g. 4.7 GB for 7B) back to host DRAM.
    """
    import json
    import urllib.request
    url = f"{backend_url}/api/generate"
    payload = json.dumps({
        "model": model_name,
        "keep_alive": 0
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            trim_system_memory()
            return resp.status == 200
    except Exception:
        return False




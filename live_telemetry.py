"""
Live System & Hardware Telemetry Monitor for MyAi Engine
=========================================================
Real-time tracking of:
  - CPU Utilization % (Windows GetSystemTimes / Linux /proc/stat)
  - Physical RAM Usage & Available Memory (GlobalMemoryStatusEx)
  - Pagefile / Swap Thrashing Delta
  - Token Streaming Speed, TTFT, Cadence, and Coherence
  - Continuous JSON State Emission for Automated Agent Analysis & Decisions
"""

import os
import sys
import time
import json
import ctypes
import platform
import threading
from typing import Dict, Any, Optional, List


class WindowsCPUTimes:
    """Zero-overhead native Windows kernel CPU time sampler via GetSystemTimes."""
    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint), ("dwHighDateTime", ctypes.c_uint)]

    @classmethod
    def get_times(cls):
        idle, kernel, user = cls.FILETIME(), cls.FILETIME(), cls.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        def to_u64(ft):
            return (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return to_u64(idle), to_u64(kernel), to_u64(user)


class WindowsProcessStats:
    """Zero-overhead Win32 process memory and CPU sampler for isolated program measurement."""
    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint), ("dwHighDateTime", ctypes.c_uint)]

    _handle = None

    @classmethod
    def get_handle(cls):
        if cls._handle is None:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            cls._handle = k32.GetCurrentProcess()
        return cls._handle

    @classmethod
    def get_process_memory(cls) -> Dict[str, float]:
        """Returns isolated physical DRAM working set & private committed memory in MB."""
        try:
            h = cls.get_handle()
            pmc = cls.PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(cls.PROCESS_MEMORY_COUNTERS_EX)
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(cls.PROCESS_MEMORY_COUNTERS_EX), ctypes.c_ulong]
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return {
                    "process_working_set_mb": round(pmc.WorkingSetSize / 1048576.0, 1),
                    "process_private_mb": round(pmc.PrivateUsage / 1048576.0, 1),
                    "process_peak_working_set_mb": round(pmc.PeakWorkingSetSize / 1048576.0, 1)
                }
        except Exception:
            pass
        return {"process_working_set_mb": 0.0, "process_private_mb": 0.0, "process_peak_working_set_mb": 0.0}

    @classmethod
    def get_process_cpu_times(cls):
        """Returns (kernel_ticks, user_ticks) in 100ns units."""
        try:
            h = cls.get_handle()
            k32 = ctypes.windll.kernel32
            k32.GetProcessTimes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            cr, ex, kr, ur = cls.FILETIME(), cls.FILETIME(), cls.FILETIME(), cls.FILETIME()
            if k32.GetProcessTimes(h, ctypes.byref(cr), ctypes.byref(ex), ctypes.byref(kr), ctypes.byref(ur)):
                to_u = lambda f: (f.dwHighDateTime << 32) | f.dwLowDateTime
                return to_u(kr), to_u(ur)
        except Exception:
            pass
        return 0, 0


class LiveTelemetryMonitor:
    """
    Background Daemon Thread that samples live system hardware and model inference metrics,
    emits live updates to 'telemetry_live.json', and writes 'telemetry_report.json' at completion.
    """
    def __init__(
        self,
        model_name: str = "model_14b_optimized.myai",
        prompt: str = "",
        sample_interval_sec: float = 0.5,
        output_live_file: str = "telemetry_live.json",
        output_report_file: str = "telemetry_report.json"
    ):
        self.model_name = model_name
        self.prompt = prompt
        self.interval = sample_interval_sec
        self.live_file = output_live_file
        self.report_file = output_report_file
        self.system = platform.system()

        self.is_running = False
        self._thread: Optional[threading.Thread] = None

        # Precision Timestamps
        self.t_start = time.perf_counter()
        self.t_first_token: Optional[float] = None
        self.t_end: Optional[float] = None

        # Tokens & Text Tracking
        self.tokens_count = 0
        self.generated_text = ""
        self.last_token_time = self.t_start

        # Hardware metrics history
        self.cpu_samples: List[float] = []
        self.ram_free_samples: List[float] = []
        self.ram_load_samples: List[float] = []
        self.initial_ram_status = self._get_ram_status()
        self.peak_ram_used_gb = 0.0
        self.max_swap_used_mb = 0.0

        # Process-Specific Isolated Metrics
        self.proc_ws_samples: List[float] = []
        self.proc_priv_samples: List[float] = []
        self.proc_cpu_samples: List[float] = []
        self.peak_proc_ws_mb = 0.0
        self.peak_proc_priv_mb = 0.0
        self.prev_proc_times = WindowsProcessStats.get_process_cpu_times() if self.system == "Windows" else (0, 0)
        self.prev_proc_perf = time.perf_counter()

        # CPU Baseline
        self.prev_cpu_times = self._get_cpu_times()

    def _get_cpu_times(self):
        if self.system == "Windows":
            try:
                return WindowsCPUTimes.get_times()
            except Exception:
                return (0, 0, 0)
        else:
            try:
                with open("/proc/stat", "r") as f:
                    fields = [float(x) for x in f.readline().strip().split()[1:5]]
                    idle = fields[3]
                    total = sum(fields)
                    return (idle, total)
            except Exception:
                return (0, 0)

    def _calculate_cpu_percent(self) -> float:
        curr_times = self._get_cpu_times()
        if self.system == "Windows":
            idle1, kern1, user1 = self.prev_cpu_times
            idle2, kern2, user2 = curr_times
            self.prev_cpu_times = curr_times

            d_idle = idle2 - idle1
            d_total = (kern2 - kern1) + (user2 - user1)
            if d_total <= 0:
                return 0.0
            pct = (1.0 - (d_idle / max(d_total, 1))) * 100.0
            return max(0.0, min(100.0, round(pct, 1)))
        else:
            idle1, total1 = self.prev_cpu_times
            idle2, total2 = curr_times
            self.prev_cpu_times = curr_times
            d_idle = idle2 - idle1
            d_total = total2 - total1
            if d_total <= 0:
                return 0.0
            pct = (1.0 - (d_idle / max(d_total, 1.0))) * 100.0
            return max(0.0, min(100.0, round(pct, 1)))

    def _calculate_process_cpu_percent(self) -> float:
        if self.system != "Windows":
            return 0.0
        now = time.perf_counter()
        dt_wall = now - self.prev_proc_perf
        self.prev_proc_perf = now
        if dt_wall <= 0:
            return 0.0
        curr_times = WindowsProcessStats.get_process_cpu_times()
        d_kernel = curr_times[0] - self.prev_proc_times[0]
        d_user = curr_times[1] - self.prev_proc_times[1]
        self.prev_proc_times = curr_times
        total_proc_sec = (d_kernel + d_user) / 10000000.0
        pct = (total_proc_sec / dt_wall) * 100.0
        return max(0.0, round(pct, 1))

    def _get_ram_status(self) -> Dict[str, float]:
        if self.system == "Windows":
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
                used_gb = round(total_gb - avail_gb, 2)
                pct = float(stat.dwMemoryLoad)
                swap_tot = round(stat.ullTotalPageFile / (1024 ** 3), 2)
                swap_free = round(stat.ullAvailPageFile / (1024 ** 3), 2)
                swap_used = round(swap_tot - swap_free, 2)

                return {
                    "total_ram_gb": total_gb,
                    "free_ram_gb": avail_gb,
                    "used_ram_gb": used_gb,
                    "ram_load_pct": pct,
                    "swap_total_gb": swap_tot,
                    "swap_free_gb": swap_free,
                    "swap_used_gb": swap_used
                }
            except Exception:
                pass
        return {
            "total_ram_gb": 16.0,
            "free_ram_gb": 8.0,
            "used_ram_gb": 8.0,
            "ram_load_pct": 50.0,
            "swap_total_gb": 20.0,
            "swap_free_gb": 15.0,
            "swap_used_gb": 5.0
        }

    def start(self):
        """Launches the background telemetry polling loop."""
        self.is_running = True
        self.t_start = time.perf_counter()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def record_token(self, token_chunk: str):
        """Call on every yielded token chunk to track generation cadence."""
        now = time.perf_counter()
        if self.t_first_token is None:
            self.t_first_token = now
        self.tokens_count += 1
        self.generated_text += token_chunk
        self.last_token_time = now

    def _monitor_loop(self):
        while self.is_running:
            try:
                cpu_pct = self._calculate_cpu_percent()
                proc_cpu_pct = self._calculate_process_cpu_percent()
                ram = self._get_ram_status()
                proc_ram = WindowsProcessStats.get_process_memory() if self.system == "Windows" else {}

                self.cpu_samples.append(cpu_pct)
                self.proc_cpu_samples.append(proc_cpu_pct)
                self.ram_free_samples.append(ram["free_ram_gb"])
                self.ram_load_samples.append(ram["ram_load_pct"])

                ws_mb = proc_ram.get("process_working_set_mb", 0.0)
                priv_mb = proc_ram.get("process_private_mb", 0.0)
                self.proc_ws_samples.append(ws_mb)
                self.proc_priv_samples.append(priv_mb)
                if ws_mb > self.peak_proc_ws_mb:
                    self.peak_proc_ws_mb = ws_mb
                if priv_mb > self.peak_proc_priv_mb:
                    self.peak_proc_priv_mb = priv_mb

                if ram["used_ram_gb"] > self.peak_ram_used_gb:
                    self.peak_ram_used_gb = ram["used_ram_gb"]

                swap_delta_mb = max((ram["swap_used_gb"] - self.initial_ram_status["swap_used_gb"]) * 1024, 0.0)
                if swap_delta_mb > self.max_swap_used_mb:
                    self.max_swap_used_mb = swap_delta_mb

                now = time.perf_counter()
                elapsed = now - self.t_start
                ttft = (self.t_first_token - self.t_start) if self.t_first_token else None
                gen_dur = (now - self.t_first_token) if self.t_first_token else 0.0
                tok_per_sec = (self.tokens_count / max(gen_dur, 1e-4)) if self.tokens_count > 0 else 0.0
                ms_per_tok = (1000.0 / tok_per_sec) if tok_per_sec > 0 else 0.0

                live_payload = {
                    "timestamp": time.time(),
                    "elapsed_sec": round(elapsed, 2),
                    "status": "GENERATING" if self.t_first_token else "PREFILLING",
                    "process": {
                        "working_set_mb": ws_mb,
                        "private_mb": priv_mb,
                        "peak_working_set_mb": self.peak_proc_ws_mb,
                        "cpu_percent": proc_cpu_pct
                    },
                    "hardware": {
                        "system_cpu_pct": cpu_pct,
                        "ram_total_gb": ram["total_ram_gb"],
                        "ram_free_gb": ram["free_ram_gb"],
                        "ram_used_gb": ram["used_ram_gb"],
                        "ram_load_pct": ram["ram_load_pct"],
                        "swap_thrashing_mb": round(swap_delta_mb, 1)
                    },
                    "generation": {
                        "tokens_generated": self.tokens_count,
                        "ttft_sec": round(ttft, 2) if ttft else None,
                        "tokens_per_sec": round(tok_per_sec, 2),
                        "ms_per_token": round(ms_per_tok, 1),
                        "latest_preview": self.generated_text[-120:] if self.generated_text else ""
                    }
                }

                # Atomic write to live file
                tmp_path = self.live_file + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(live_payload, f, indent=2)
                os.replace(tmp_path, self.live_file)

            except Exception:
                pass

            time.sleep(self.interval)

    def stop(self) -> Dict[str, Any]:
        """Stops monitoring and emits the final report."""
        self.is_running = False
        self.t_end = time.perf_counter()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        total_elapsed = self.t_end - self.t_start
        ttft = (self.t_first_token - self.t_start) if self.t_first_token else total_elapsed
        gen_duration = (self.t_end - self.t_first_token) if self.t_first_token else 0.0
        tok_per_sec = (self.tokens_count / max(gen_duration, 1e-4)) if self.tokens_count > 0 else 0.0
        ms_per_tok = (1000.0 / tok_per_sec) if tok_per_sec > 0 else 0.0

        avg_cpu = round(sum(self.cpu_samples) / max(len(self.cpu_samples), 1), 1)
        avg_proc_cpu = round(sum(self.proc_cpu_samples) / max(len(self.proc_cpu_samples), 1), 1)
        min_free_ram = min(self.ram_free_samples) if self.ram_free_samples else 0.0
        avg_ram_load = round(sum(self.ram_load_samples) / max(len(self.ram_load_samples), 1), 1)

        # Automated Bottleneck Diagnosis
        diagnostics = []
        if self.max_swap_used_mb > 100.0:
            diagnostics.append(f"WARNING: Host swapped {self.max_swap_used_mb:.1f} MB to disk. Trim background memory.")
        if ttft > 30.0:
            diagnostics.append(f"OPTIMIZATION NEEDED: TTFT is {ttft:.1f}s. Prefill batching can be tuned.")
        if ms_per_tok > 12000.0:
            diagnostics.append(f"SLOW CADENCE: {ms_per_tok:.1f} ms/token. Speculative candidate draft batching recommended.")
        if not diagnostics:
            diagnostics.append("OPTIMAL: System running smoothly within hardware boundaries.")

        report = {
            "model": self.model_name,
            "prompt": self.prompt,
            "timestamp": time.time(),
            "performance": {
                "total_wall_sec": round(total_elapsed, 2),
                "ttft_sec": round(ttft, 2),
                "gen_duration_sec": round(gen_duration, 2),
                "tokens_generated": self.tokens_count,
                "tokens_per_sec": round(tok_per_sec, 2),
                "ms_per_token": round(ms_per_tok, 1)
            },
            "process": {
                "peak_working_set_mb": self.peak_proc_ws_mb,
                "peak_private_mb": self.peak_proc_priv_mb,
                "avg_process_cpu_pct": avg_proc_cpu
            },
            "hardware": {
                "avg_system_cpu_pct": avg_cpu,
                "peak_system_ram_used_gb": round(self.peak_ram_used_gb, 2),
                "min_system_free_ram_gb": round(min_free_ram, 2),
                "avg_system_ram_load_pct": avg_ram_load,
                "max_swap_overflow_mb": round(self.max_swap_used_mb, 1)
            },
            "output_preview": self.generated_text,
            "diagnostics": diagnostics
        }

        with open(self.report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return report

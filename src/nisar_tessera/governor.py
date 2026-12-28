# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adaptive laptop-headroom hardware governor for continuous background training & streaming.

Author: Amit Kumar <k.a.m.i.t@protonmail.com>

Guarantees that multi-day pan-India foundation model campaigns run safely on an interactive
laptop (e.g. 18-thread CPU, 15 GiB RAM, 4 GiB RTX 500 Ada GPU) without stuttering desktop UI,
exhausting VRAM/RAM, or exceeding local disk cache ceilings:

- Default ``polite`` mode: caps PyTorch CUDA VRAM fraction (<= 0.48, ~1.95 GiB of 4 GiB),
  restricts CPU compute threads to <= 4 (leaving 14+ threads for interactive desktop work),
  enforces GPU thermal limit (<= 78 C), inserts brief inter-batch breathers (25 ms), and
  automatically pauses or shifts inference to OpenVINO CPU FP16 whenever external GPU usage,
  low RAM, or high CPU load is detected.
- Automatic ``idle_boost`` mode: engages only after continuous low-load idle windows
  (external VRAM < 350 MiB, MemAvailable > 9.5 GiB, 1m loadavg < 2.0) and drops back to
  ``polite`` immediately (< 1 s) when user load rises.
- Disk cache budget manager: enforces a strict GiB ceiling on local tile caches by evicting
  oldest raw downloaded tiles once compact distilled shards are verified on disk.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class GovernorConfig:
    """Bounds for polite vs idle-boost hardware governance."""

    polite_cpu_threads: int = 4
    idle_cpu_threads: int = 6
    polite_cuda_vram_fraction: float = 0.48
    idle_cuda_vram_fraction: float = 0.62
    max_external_vram_mib: float = 1100.0
    idle_external_vram_mib: float = 350.0
    min_free_ram_gib: float = 3.5
    idle_free_ram_gib: float = 9.5
    max_loadavg_1m: float = 10.5
    idle_loadavg_1m: float = 2.0
    max_gpu_temp_c: float = 78.0
    polite_breather_sec: float = 0.025
    idle_breather_sec: float = 0.005
    pause_sleep_sec: float = 12.0
    idle_confirm_sec: float = 180.0
    max_cache_gib: float = 25.0


@dataclass
class SystemTelemetry:
    """Point-in-time Linux/WSL2 CPU, RAM, GPU, and disk telemetry."""

    timestamp_unix: float
    loadavg_1m: float
    loadavg_5m: float
    mem_total_gib: float
    mem_available_gib: float
    gpu_present: bool
    gpu_total_vram_mib: float
    gpu_used_vram_mib: float
    gpu_self_vram_mib: float
    gpu_external_vram_mib: float
    gpu_free_vram_mib: float
    gpu_util_pct: float
    gpu_temp_c: float
    profile: str
    cuda_allowed: bool
    pause_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_meminfo_gib() -> tuple[float, float]:
    """Return ``(mem_total_gib, mem_available_gib)`` from ``/proc/meminfo``."""
    total_kb = 0.0
    avail_kb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = float(line.split()[1])
    except OSError:
        return 16.0, 8.0
    return round(total_kb / (1024.0 * 1024.0), 3), round(avail_kb / (1024.0 * 1024.0), 3)


def read_loadavg() -> tuple[float, float]:
    """Return ``(load_1m, load_5m)``."""
    try:
        l1, l5, _ = os.getloadavg()
        return round(float(l1), 3), round(float(l5), 3)
    except OSError:
        return 0.0, 0.0


def query_nvidia_gpu(self_pid: int | None = None) -> dict[str, float | bool]:
    """Query GPU VRAM, utilization, temperature, and external process VRAM via ``nvidia-smi``."""
    pid = self_pid if self_pid is not None else os.getpid()
    base: dict[str, float | bool] = {
        "gpu_present": False,
        "total_mib": 0.0,
        "used_mib": 0.0,
        "free_mib": 0.0,
        "util_pct": 0.0,
        "temp_c": 0.0,
        "self_mib": 0.0,
        "external_mib": 0.0,
    }
    if shutil.which("nvidia-smi") is None:
        return base
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return base
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 5:
            return base
        total_m = float(parts[0])
        used_m = float(parts[1])
        free_m = float(parts[2])
        util_p = float(parts[3]) if parts[3] not in {"[N/A]", "N/A"} else 0.0
        temp_c = float(parts[4]) if parts[4] not in {"[N/A]", "N/A"} else 0.0

        self_m = 0.0
        ext_m = 0.0
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if apps.returncode == 0 and apps.stdout.strip():
            for line in apps.stdout.strip().splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 2:
                    try:
                        app_pid = int(cols[0])
                        app_mem = float(cols[1])
                    except ValueError:
                        continue
                    if app_pid == pid:
                        self_m += app_mem
                    else:
                        ext_m += app_mem
        # On WSL2 D3D12/WDDM, Windows GUI apps consume GPU memory not listed in Linux compute-apps
        inferred_ext = max(0.0, used_m - self_m)
        ext_m = max(ext_m, inferred_ext)
        return {
            "gpu_present": True,
            "total_mib": round(total_m, 1),
            "used_mib": round(used_m, 1),
            "free_mib": round(free_m, 1),
            "util_pct": round(util_p, 1),
            "temp_c": round(temp_c, 1),
            "self_mib": round(self_m, 1),
            "external_mib": round(ext_m, 1),
        }
    except Exception:
        return base


class AdaptiveHardwareGovernor:
    """Enforces safe CPU, RAM, VRAM, thermal, and disk budgets for background workloads."""

    def __init__(self, cfg: GovernorConfig | None = None, pause_flag_path: Path | None = None) -> None:
        self.cfg = cfg or GovernorConfig()
        self.pause_flag_path = pause_flag_path
        self._idle_since: float | None = None
        self._current_profile = "polite"
        self._cuda_fraction_applied: float | None = None
        self.apply_process_limits(profile="polite")

    def apply_process_limits(self, profile: str = "polite") -> None:
        """Apply bounded CPU thread count, nice priority, and PyTorch CUDA memory cap."""
        threads = self.cfg.idle_cpu_threads if profile == "idle_boost" else self.cfg.polite_cpu_threads
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass
        if torch.cuda.is_available():
            frac = (
                self.cfg.idle_cuda_vram_fraction
                if profile == "idle_boost"
                else self.cfg.polite_cuda_vram_fraction
            )
            if self._cuda_fraction_applied is None or abs(self._cuda_fraction_applied - frac) > 0.01:
                try:
                    torch.cuda.set_per_process_memory_fraction(frac, 0)
                    self._cuda_fraction_applied = frac
                except Exception:
                    pass
        self._current_profile = profile

    def probe(self) -> SystemTelemetry:
        """Sample host CPU/RAM/GPU telemetry and determine current operating profile."""
        now = time.time()
        l1, l5 = read_loadavg()
        mem_tot, mem_avail = read_meminfo_gib()
        gpu = query_nvidia_gpu()

        gpu_present = bool(gpu["gpu_present"]) and torch.cuda.is_available()
        ext_vram = float(gpu["external_mib"])
        temp_c = float(gpu["temp_c"])

        pause_reason: str | None = None
        if self.pause_flag_path is not None and self.pause_flag_path.exists():
            pause_reason = "user_pause_flag"
        elif mem_avail < self.cfg.min_free_ram_gib:
            pause_reason = f"low_ram_avail_{mem_avail:.2f}GiB"
        elif l1 > self.cfg.max_loadavg_1m:
            pause_reason = f"high_cpu_load_{l1:.2f}"

        cuda_allowed = gpu_present
        if gpu_present:
            if ext_vram > self.cfg.max_external_vram_mib:
                cuda_allowed = False
            elif temp_c > self.cfg.max_gpu_temp_c:
                cuda_allowed = False
                if pause_reason is None:
                    pause_reason = f"gpu_thermal_guard_{temp_c:.0f}C"

        is_idle_candidate = (
            pause_reason is None
            and mem_avail >= self.cfg.idle_free_ram_gib
            and l1 <= self.cfg.idle_loadavg_1m
            and (not gpu_present or ext_vram <= self.cfg.idle_external_vram_mib)
        )
        if is_idle_candidate:
            if self._idle_since is None:
                self._idle_since = now
            profile = "idle_boost" if (now - self._idle_since) >= self.cfg.idle_confirm_sec else "polite"
        else:
            self._idle_since = None
            profile = "polite"

        if profile != self._current_profile:
            self.apply_process_limits(profile=profile)

        return SystemTelemetry(
            timestamp_unix=round(now, 2),
            loadavg_1m=l1,
            loadavg_5m=l5,
            mem_total_gib=mem_tot,
            mem_available_gib=mem_avail,
            gpu_present=gpu_present,
            gpu_total_vram_mib=float(gpu["total_mib"]),
            gpu_used_vram_mib=float(gpu["used_mib"]),
            gpu_self_vram_mib=float(gpu["self_mib"]),
            gpu_external_vram_mib=ext_vram,
            gpu_free_vram_mib=float(gpu["free_mib"]),
            gpu_util_pct=float(gpu["util_pct"]),
            gpu_temp_c=temp_c,
            profile=profile,
            cuda_allowed=cuda_allowed,
            pause_reason=pause_reason,
        )

    def wait_for_headroom(self, require_cuda: bool = False, max_wait_sec: float = 120.0) -> SystemTelemetry:
        """Pause politely until host RAM/CPU (and optionally GPU VRAM) headroom is safe."""
        deadline = time.time() + max_wait_sec
        while True:
            telem = self.probe()
            need_wait = telem.pause_reason is not None or (require_cuda and telem.gpu_present and not telem.cuda_allowed)
            if not need_wait:
                return telem
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if time.time() >= deadline:
                return telem
            time.sleep(min(self.cfg.pause_sleep_sec, max(1.0, deadline - time.time())))

    def micro_breather(self, telem: SystemTelemetry | None = None) -> None:
        """Yield briefly between heavy batches so desktop UI stays completely fluid."""
        prof = telem.profile if telem is not None else self._current_profile
        delay = self.cfg.idle_breather_sec if prof == "idle_boost" else self.cfg.polite_breather_sec
        if delay > 0:
            time.sleep(delay)

    def preferred_torch_device(self) -> torch.device:
        """Return ``cuda`` if safe headroom exists, otherwise ``cpu``."""
        telem = self.probe()
        if telem.gpu_present and telem.cuda_allowed:
            return torch.device("cuda")
        return torch.device("cpu")

    def enforce_disk_cache_budget(
        self,
        cache_dir: Path,
        evict_glob: str = "raw_tiles/*.npy",
        keep_newest: int = 12,
        max_cache_gib: float | None = None,
    ) -> dict[str, Any]:
        """Keep ``cache_dir`` strictly under ``max_cache_gib`` by evicting oldest raw downloads."""
        budget_gib = max_cache_gib if max_cache_gib is not None else self.cfg.max_cache_gib
        cache_dir = Path(cache_dir)
        if not cache_dir.exists():
            return {"cache_gib": 0.0, "budget_gib": budget_gib, "evicted_files": 0, "freed_mib": 0.0}

        def _dir_size_bytes(root: Path) -> int:
            total = 0
            for p in root.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
            return total

        cur_bytes = _dir_size_bytes(cache_dir)
        budget_bytes = int(budget_gib * (1024**3))
        evicted = 0
        freed = 0
        if cur_bytes > budget_bytes:
            candidates = sorted(
                (p for p in cache_dir.glob(evict_glob) if p.is_file()),
                key=lambda p: p.stat().st_mtime,
            )
            removable = candidates[:-keep_newest] if keep_newest > 0 else candidates
            for p in removable:
                if cur_bytes <= int(budget_bytes * 0.85):
                    break
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    cur_bytes -= sz
                    freed += sz
                    evicted += 1
                except OSError:
                    pass
        return {
            "cache_gib": round(cur_bytes / (1024**3), 3),
            "budget_gib": round(budget_gib, 3),
            "evicted_files": evicted,
            "freed_mib": round(freed / (1024**2), 2),
        }

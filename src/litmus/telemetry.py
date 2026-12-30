from __future__ import annotations

import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field


def get_peak_ram_mb() -> float:
    """Return process peak resident set size (RSS) in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 2)
    return round(usage / 1024.0, 2)


def get_gpu_vram_used_mb() -> float:
    """Return current GPU VRAM used in MiB via nvidia-smi, or 0.0 if unavailable."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=2.0,
        )
        if res.returncode != 0:
            return 0.0
        vals = [
            float(line.strip())
            for line in res.stdout.decode("utf-8", "replace").splitlines()
            if line.strip()
        ]
        return round(max(vals), 2) if vals else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


@dataclass
class MethodTimingStats:
    count: int = 0
    total_seconds: float = 0.0
    max_seconds: float = 0.0

    def record(self, elapsed: float) -> None:
        self.count += 1
        self.total_seconds += elapsed
        if elapsed > self.max_seconds:
            self.max_seconds = elapsed

    @property
    def mean_seconds(self) -> float:
        return round(self.total_seconds / self.count, 4) if self.count else 0.0

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "mean_seconds": self.mean_seconds,
            "max_seconds": round(self.max_seconds, 4),
        }


@dataclass
class TelemetryTracker:
    """Tracks per-method latencies, peak system RAM, and peak GPU VRAM."""

    timings: dict[str, MethodTimingStats] = field(default_factory=dict)
    peak_ram_mb: float = 0.0
    peak_vram_mb: float = 0.0

    def sample_memory(self) -> None:
        ram = get_peak_ram_mb()
        if ram > self.peak_ram_mb:
            self.peak_ram_mb = ram
        vram = get_gpu_vram_used_mb()
        if vram > self.peak_vram_mb:
            self.peak_vram_mb = vram

    def record_call(self, method: str, elapsed_seconds: float) -> None:
        if method not in self.timings:
            self.timings[method] = MethodTimingStats()
        self.timings[method].record(elapsed_seconds)
        self.sample_memory()

    def measure(self, method: str, fn, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            self.record_call(method, time.monotonic() - t0)

    def summary(self) -> dict:
        self.sample_memory()
        return {
            "methods": {k: v.to_dict() for k, v in sorted(self.timings.items())},
            "peak_ram_mb": self.peak_ram_mb,
            "peak_vram_mb": self.peak_vram_mb,
        }

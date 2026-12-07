"""Memory / device helpers for an 8 GB machine."""
from __future__ import annotations

import gc
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass

import psutil

from .config import SETTINGS


def macos_major() -> int:
    """Major macOS version (0 on other systems)."""
    import platform

    ver = platform.mac_ver()[0]
    return int(ver.split(".")[0]) if ver else 0


def pick_device(mps_needs_macos: int = 0) -> str:
    """Best available device: 'cuda' (NVIDIA, Windows/Linux), 'mps' (Apple Silicon) or 'cpu'."""
    import torch

    # mps_needs_macos: PyTorch's Metal backend aborts the process inside SAM2 on macOS 14,
    # which Python cannot catch, so CPU has to be chosen before running.
    cuda_ok = torch.cuda.is_available()
    mps_ok = torch.backends.mps.is_available() and not (mps_needs_macos and 0 < macos_major() < mps_needs_macos)
    forced = SETTINGS.torch_device
    if forced == "cpu":
        return "cpu"
    if forced == "cuda":
        return "cuda" if cuda_ok else "cpu"
    if forced == "mps":
        return "mps" if mps_ok else "cpu"
    if cuda_ok:
        return "cuda"
    return "mps" if mps_ok else "cpu"


def release() -> None:
    """Run the garbage collector and hand cached MPS (GPU) memory back to the OS."""
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def rss_mb() -> float:
    """Current resident memory of this process (MB)."""
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    """Peak resident memory of this process since start (MB), on macOS, Linux and Windows."""
    if sys.platform == "win32":
        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def system_memory() -> tuple[float, float]:
    """(available GB, total GB) for the whole machine."""
    vm = psutil.virtual_memory()
    return vm.available / 2**30, vm.total / 2**30


@dataclass
class Measurement:
    seconds: float = 0.0
    rss_before_mb: float = 0.0
    rss_after_mb: float = 0.0
    peak_mb: float = 0.0


@contextmanager
def measure():
    """Time a block and record memory before/after/peak (used for the results tables)."""
    m = Measurement(rss_before_mb=rss_mb())
    t0 = time.perf_counter()
    try:
        yield m
    finally:
        m.seconds = time.perf_counter() - t0
        m.rss_after_mb = rss_mb()
        m.peak_mb = peak_rss_mb()

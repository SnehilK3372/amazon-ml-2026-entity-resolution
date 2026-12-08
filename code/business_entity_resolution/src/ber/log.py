"""Timestamped logging with the step name and peak RSS."""
from __future__ import annotations

import sys
import time

T0 = time.time()
STEP = "ber"


def peak_mb() -> float:
    """Peak resident memory of this process in MB (Windows peak_wset, else ru_maxrss)."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024
    except ImportError:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20


def log(*a) -> None:
    print(f"[{STEP:>10} {time.time() - T0:7.1f}s {peak_mb():6.0f}MB]", *a, flush=True)

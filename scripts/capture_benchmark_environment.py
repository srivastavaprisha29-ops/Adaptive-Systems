"""Capture host conditions without collecting hostnames or account identifiers."""
import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
import psutil

def capture():
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "psutil"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    memory = psutil.virtual_memory()
    frequency = psutil.cpu_freq()
    process = psutil.Process()
    affinity = process.cpu_affinity() if hasattr(process, "cpu_affinity") else None
    return {
        "schema_version": 1,
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "cpu_affinity": affinity,
        "cpu_frequency_mhz": frequency._asdict() if frequency else None,
        "cpu_utilization_pct": psutil.cpu_percent(interval=1),
        "memory_total_bytes": memory.total,
        "memory_available_bytes": memory.available,
        "thread_environment": {k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "clock": vars(time.get_clock_info("perf_counter")),
        "packages": packages,
        "energy_measured": False,
        "promotion_authorized": False,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(capture(), f, indent=2, allow_nan=False)
        f.write("\n")

if __name__ == "__main__":
    main()

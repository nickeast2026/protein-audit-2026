"""Reproduce v0.22 while measuring its Windows process resources."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path


class ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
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


def memory_sample(process: subprocess.Popen[bytes]) -> tuple[int, int]:
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    success = ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(int(process._handle)),  # type: ignore[attr-defined]
        ctypes.byref(counters),
        counters.cb,
    )
    return (
        (int(counters.PeakWorkingSetSize), int(counters.PrivateUsage))
        if success else (0, 0)
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = root / "validation" / "major-upgrade-0.23" / "baseline"
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "scripts/train_structure_aware_mutation.py",
        "--dms-archive", "validation/large-evidence-0.20/source/DMS_ProteinGym_substitutions_v1.3.zip",
        "--metadata", "validation/expanded-evidence-0.21/source/DMS_substitutions.csv",
        "--structures", "validation/structure-aware-0.22/ProteinGym_AF2_structures.zip",
        "--output-model", "validation/major-upgrade-0.23/baseline/structure_mutation_fitness_v022_reproduced.json.gz",
        "--output-report", "validation/major-upgrade-0.23/baseline/training-report.json",
        "--output-predictions", "validation/major-upgrade-0.23/baseline/test-predictions.csv.gz",
        "--output-splits", "validation/major-upgrade-0.23/baseline/split-manifest.json",
        "--assay-cap", "5000",
    ]
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    with (output / "training.log").open("wb") as stdout, (output / "training.err.log").open("wb") as stderr:
        process = subprocess.Popen(command, cwd=root, stdout=stdout, stderr=stderr)
        peak_working = peak_private = 0
        while process.poll() is None:
            working, private = memory_sample(process)
            peak_working = max(peak_working, working)
            peak_private = max(peak_private, private)
            time.sleep(0.5)
        return_code = process.wait()
    finished_at = datetime.now(timezone.utc)
    metrics = {
        "schema_version": "protein-audit-process-resources/1.0",
        "command": command,
        "exit_code": return_code,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_working_set_bytes": peak_working,
        "peak_private_memory_bytes": peak_private,
        "polling_interval_seconds": 0.5,
    }
    (output / "resources.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())

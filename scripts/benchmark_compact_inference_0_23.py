"""Measure compact v0.22/v0.23 inference on the frozen held rows."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

from export_evolution_predictions_0_23 import _score


class Counters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _working_set() -> int:
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    function = ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    function.restype = wintypes.BOOL
    ok = function(handle, ctypes.byref(counters), counters.cb)
    return int(counters.WorkingSetSize) if ok else 0


class Sampler:
    def __init__(self) -> None:
        self.baseline = _working_set()
        self.peak = self.baseline
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, _working_set())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, _working_set())


def _model(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--v022-model", type=Path, required=True)
    parser.add_argument("--v023-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Sampler() as sampler:
        started = time.perf_counter()
        cache = np.load(args.cache, allow_pickle=False)
        sequence_structure = cache["combined_test"]
        evolution = cache["evolution_test"]
        load_seconds = time.perf_counter() - started
        methods = []
        for name, matrix, model_path in (
            ("v0.22_sequence_structure", sequence_structure, args.v022_model),
            ("v0.23_sequence_structure_evolution", np.concatenate((sequence_structure, evolution), axis=1), args.v023_model),
        ):
            model = _model(model_path)
            started = time.perf_counter()
            scores, _ = _score(matrix, model["heads"]["global"])
            seconds = time.perf_counter() - started
            methods.append({
                "method": name,
                "rows": int(len(scores)),
                "inference_seconds": round(seconds, 6),
                "candidates_per_second": round(len(scores) / max(seconds, 1e-12), 3),
                "model_bytes": model_path.stat().st_size,
            })
    payload = {
        "schema_version": "protein-audit-compact-inference-benchmark/1.0",
        "cache_load_seconds": round(load_seconds, 6),
        "peak_working_set_bytes": sampler.peak,
        "working_set_before_load_bytes": sampler.baseline,
        "methods": methods,
        "note": "vectorised compact-head inference on identical held rows; excludes feature generation and retrieval",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

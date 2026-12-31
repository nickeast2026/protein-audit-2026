"""Measure the raw-library -> cheap stage -> rich shortlist hierarchy."""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import threading
import time
from ctypes import wintypes
from pathlib import Path

from protein_audit.campaign import CampaignConfig
from protein_audit.models import AuditConfig
from protein_audit.prefilter import prefilter_fasta
from protein_audit.screening import screen_fasta


ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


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
    return int(counters.WorkingSetSize) if function(handle, ctypes.byref(counters), counters.cb) else 0


class PeakSampler:
    def __init__(self) -> None:
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, _working_set())

    def __enter__(self):
        self.peak = _working_set()
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, _working_set())


def _sequence(index: int, length: int = 60) -> str:
    value = index
    suffix: list[str] = []
    for _ in range(7):
        suffix.append(ALPHABET[value % len(ALPHABET)])
        value //= len(ALPHABET)
    body = (ALPHABET * 4)[: length - len(suffix)]
    return body + "".join(suffix)


def _bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def benchmark(count: int, shortlist: int, work: Path, run_rich: bool) -> dict:
    root = work / str(count)
    root.mkdir(parents=True)
    fasta = root / "library.fasta"
    with fasta.open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(count):
            source = f"source-{index % 8}"
            handle.write(f">{source}::candidate-{index:09d}\n{_sequence(index)}\n")
    generated_bytes = fasta.stat().st_size
    cheap_output = root / "shortlist.fasta"
    with PeakSampler() as sampler:
        started = time.perf_counter()
        cheap = prefilter_fasta(
            fasta, cheap_output, shortlist_size=shortlist,
            profile="general", progress_every=0,
        )
        cheap_seconds = time.perf_counter() - started
    peak = sampler.peak
    peak_storage = _bytes(root)
    rich = None
    rich_seconds = 0.0
    if run_rich:
        rich_root = root / "rich"
        with PeakSampler() as rich_sampler:
            started = time.perf_counter()
            outcome = screen_fasta(
                cheap_output, rich_root,
                config=AuditConfig(), results_format="none", progress_every=0, workers=4,
                campaign_config=CampaignConfig(
                    plate_size=96, maximum_high_findings=None,
                    diversity_identity=1.0, first_plate_planning="fixed",
                ),
            )
            rich_seconds = time.perf_counter() - started
        peak = max(peak, rich_sampler.peak)
        peak_storage = max(peak_storage, _bytes(root))
        rich = {
            "fully_analyzed_candidates": outcome["sequence_count"],
            "selected_candidates": outcome["selected_count"],
            "wall_seconds": round(rich_seconds, 3),
        }
    return {
        "raw_candidates": count,
        "raw_input_bytes": generated_bytes,
        "cheap_stage_candidates": count,
        "rich_shortlist_candidates": cheap["rich_shortlist_candidates"],
        "evolutionary_search_candidates": 0,
        "structure_analysis_candidates": 0,
        "cheap_stage_wall_seconds": round(cheap_seconds, 3),
        "total_wall_seconds": round(cheap_seconds + rich_seconds, 3),
        "peak_working_set_bytes": peak,
        "peak_temporary_storage_bytes": peak_storage,
        "prefilter_roles": cheap["role_counts"],
        "rich_stage": rich,
        "note": "evolution/structure stages remain zero because no local profiles or structures were configured",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-two-million", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    configurations = [(10_000, 1_000, True), (100_000, 2_000, True), (1_000_000, 5_000, True)]
    if args.include_two_million:
        configurations.append((2_000_000, 5_000, False))
    rows: list[dict] = []
    try:
        for count, shortlist, run_rich in configurations:
            row = benchmark(count, shortlist, work, run_rich)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        shutil.rmtree(work)
    payload = {
        "schema_version": "protein-audit-hierarchical-scaling/1.0",
        "runs": rows,
        "all_shortlists_bounded": all(row["rich_shortlist_candidates"] <= 5_000 for row in rows),
        "claim_limit": "software throughput on deterministic synthetic sequences; not a biological performance benchmark",
    }
    (args.output / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Protein Audit v0.23 hierarchical scaling", "",
        "| Raw candidates | Rich shortlist | Cheap stage (s) | Rich stage (s) | Peak RAM (MiB) | Temp storage (MiB) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['raw_candidates']:,} | {row['rich_shortlist_candidates']:,} | "
            f"{row['cheap_stage_wall_seconds']:.3f} | "
            f"{(row['rich_stage'] or {}).get('wall_seconds', 0):.3f} | "
            f"{row['peak_working_set_bytes'] / 1_048_576:.1f} | "
            f"{row['peak_temporary_storage_bytes'] / 1_048_576:.1f} |"
        )
    lines.extend(["", payload["claim_limit"]])
    (args.output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

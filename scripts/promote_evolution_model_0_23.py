"""Promote a release-gated validation model into package data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if not report.get("release_gates", {}).get("final_incremental_vs_v0.22"):
        raise SystemExit("refusing to promote a model that failed the paired release gate")
    compressed = args.model.read_bytes()
    model = json.loads(gzip.decompress(compressed).decode("utf-8"))
    if not model.get("release_gate_passed"):
        raise SystemExit("refusing to promote a model whose embedded gate is false")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(compressed)
    audit = {
        "source": str(args.model),
        "destination": str(args.destination),
        "bytes": len(compressed),
        "sha256": hashlib.sha256(compressed).hexdigest(),
        "release_gate_passed": True,
    }
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

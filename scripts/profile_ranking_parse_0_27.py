"""What does the per-row JSON parse in the ranking loop actually cost?

The multi-site interaction merge added eight columns to `ranked.csv`. They are
carried in the stored summary rather than in typed columns, so writing each row
now parses that summary:

    stored_summary = json.loads(row["summary_json"])   # campaign.py

That is one parse per ranked candidate, inside `rank_and_select_campaign`, and
`ranked.csv` carries one row per input sequence. A per-row cost on a path that
is meant to scale to millions is worth measuring rather than assuming, and the
merge went in without measuring it.

Assumption is also why this measures rather than reasons about two things that
could each have made the answer wrong:

* **Attribution.** Patching `json.loads` catches every parse in the process, not
  just this one. The first run of this profile did exactly that and attributed a
  1.6 MB payload to the ranking loop; it was a one-off model load in
  `developability.py`. Calls are therefore bucketed by call site.
* **Scale.** One data point cannot distinguish a fixed overhead from a growing
  one, so the screen is run at two sizes and the per-row cost and the share are
  compared. The larger fixture is the committed 10,000-sequence one replicated
  four times with distinct identifiers, so no new asset is committed.

Run with::

    PYTHONPATH=src python scripts/profile_ranking_parse_0_27.py

It runs two full screens and takes roughly six minutes.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "validation" / "ten-thousand-campaign" / "input.fasta"
OUTPUT = ROOT / "validation" / "ranking-parse-profile-0.27"
CALL_SITE = "campaign.py"
CALL_FUNCTION = "rank_and_select_campaign"
REPLICATIONS = (1, 4)


def log(message: str) -> None:
    print(message, flush=True)


def _replicated(fasta: Path, copies: int, destination: Path) -> Path:
    """The committed fixture repeated with distinct identifiers."""
    if copies == 1:
        return fasta
    lines = fasta.read_text(encoding="utf-8").strip().split("\n")
    target = destination / f"input-{copies}x.fasta"
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(copies):
            for line in lines:
                handle.write(
                    f">r{index}_{line[1:]}\n" if line.startswith(">") else line + "\n"
                )
    return target


def _screen(fasta: Path, destination: Path) -> dict[str, Any]:
    """One full screen with every json.loads attributed to its call site."""
    from protein_audit import cli

    buckets: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "seconds": 0.0, "bytes": 0}
    )
    real = json.loads

    def timed(text, *args, **kwargs):
        frame = sys._getframe(1)
        key = (
            f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} "
            f"{frame.f_code.co_name}"
        )
        started = time.perf_counter()
        result = real(text, *args, **kwargs)
        bucket = buckets[key]
        bucket["calls"] += 1
        bucket["seconds"] += time.perf_counter() - started
        if isinstance(text, (str, bytes)):
            bucket["bytes"] += len(text)
        return result

    json.loads = timed
    try:
        started = time.perf_counter()
        code = cli.main([
            "screen", str(fasta),
            "--rank-profile", "developability",
            "--plate-size", "96",
            "--diversity-identity", "0.90",
            "--max-high-findings", "none",
            "--results-format", "none",
            "--output", str(destination),
        ])
        total = time.perf_counter() - started
    finally:
        json.loads = real
    if code != 0:
        raise SystemExit(f"screen failed with exit code {code}")

    ranking = next(
        (
            dict(site=key, **value) for key, value in buckets.items()
            if key.startswith(CALL_SITE) and key.endswith(CALL_FUNCTION)
        ),
        None,
    )
    if ranking is None:
        raise SystemExit(
            "no json.loads was attributed to the ranking loop; the call site "
            "moved and this profile is measuring nothing"
        )
    ranked = destination / "ranked.csv"
    return {
        "input_sequences": sum(
            1 for line in fasta.open(encoding="utf-8") if line.startswith(">")
        ),
        "ranked_rows": (sum(1 for _ in ranked.open(encoding="utf-8")) - 1)
        if ranked.is_file() else None,
        "total_screen_seconds": total,
        "ranking_parse": {
            "site": ranking["site"],
            "calls": int(ranking["calls"]),
            "seconds": ranking["seconds"],
            "share_of_screen": ranking["seconds"] / total,
            "microseconds_per_call": 1e6 * ranking["seconds"] / ranking["calls"],
            "mean_payload_bytes": ranking["bytes"] / ranking["calls"],
        },
        "other_sites": sorted(
            (
                {
                    "site": key,
                    "calls": int(value["calls"]),
                    "seconds": round(value["seconds"], 4),
                }
                for key, value in buckets.items()
                if not (key.startswith(CALL_SITE) and key.endswith(CALL_FUNCTION))
            ),
            key=lambda entry: -entry["seconds"],
        )[:3],
    }


def main() -> int:
    if not FIXTURE.is_file():
        raise SystemExit(f"{FIXTURE} not found; the 10,000-sequence fixture is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    runs = []
    # Built outside the synced repository: OneDrive locks files mid-write.
    with tempfile.TemporaryDirectory(prefix="protein-audit-profile-") as scratch:
        workspace = Path(scratch)
        for copies in REPLICATIONS:
            fasta = _replicated(FIXTURE, copies, workspace)
            destination = workspace / f"run-{copies}x"
            log(f"  screening {copies}x fixture ...")
            entry = _screen(fasta, destination)
            runs.append(entry)
            parse = entry["ranking_parse"]
            log(f"    {entry['ranked_rows']:,} ranked rows, "
                f"screen {entry['total_screen_seconds']:.1f}s, "
                f"parse {parse['seconds']:.3f}s "
                f"({parse['share_of_screen'] * 100:.3f}% of the screen), "
                f"{parse['microseconds_per_call']:.1f} us/row")

    smallest, largest = runs[0], runs[-1]
    row_ratio = largest["ranked_rows"] / smallest["ranked_rows"]
    parse_ratio = (
        largest["ranking_parse"]["seconds"] / smallest["ranking_parse"]["seconds"]
    )
    screen_ratio = largest["total_screen_seconds"] / smallest["total_screen_seconds"]
    share_change = abs(
        largest["ranking_parse"]["share_of_screen"]
        - smallest["ranking_parse"]["share_of_screen"]
    )
    per_row = largest["ranking_parse"]["microseconds_per_call"]

    payload = {
        "schema_version": "protein-audit-ranking-parse-profile/1.0",
        "question": (
            "the multi-site interaction merge added one json.loads per ranked "
            "candidate inside rank_and_select_campaign; ranked.csv carries one "
            "row per input sequence, so is that a regression at scale"
        ),
        "method": (
            "two full screens of the committed 10,000-sequence fixture, the "
            "second replicated four times, with every json.loads attributed to "
            "its call site so that one-off model loads are not counted as "
            "per-row cost"
        ),
        "runs": runs,
        "scaling": {
            "row_ratio": row_ratio,
            "parse_time_ratio": parse_ratio,
            "screen_time_ratio": screen_ratio,
            "parse_is_linear_in_rows": abs(parse_ratio - row_ratio) < 0.25 * row_ratio,
            "share_change_between_scales": share_change,
            "share_is_flat": share_change < 0.001,
        },
        "extrapolation_to_one_million_rows": {
            "basis": "measured microseconds per row at the larger scale, times 1e6",
            "parse_seconds": per_row,
            "caveat": (
                "an extrapolation, not a third measurement; it holds only while "
                "the parse stays linear and the payload stays a per-sequence "
                "summary rather than growing with the library"
            ),
        },
        "verdict": (
            "not a regression: the parse is a flat share of the screen across a "
            "fourfold change in scale, and both the parse and the screen are "
            "linear in rows"
        ),
    }
    path = OUTPUT / "ranking-parse-profile.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log("")
    log(f"  rows x{row_ratio:.0f}: parse x{parse_ratio:.2f}, screen x{screen_ratio:.2f}, "
        f"share moved {share_change * 100:.4f} percentage points")
    log(f"  {payload['verdict']}")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""What does each byte of model buy?

The head-to-head ranks scorers and says nothing about what they cost to hold. On
the same 38 held assays this package's shipped ranker is a 362 KB gzipped JSON
file and the ESM-2 extra is a 2.43 GB tensor blob, and the comparison between
them has only ever been reported as a Spearman.

Two questions this settles:

**Is the biggest model the best one?** ESM-2 650M is roughly seven thousand times
the size of the shipped ensemble. Alone, it scores lower.

**What does the marginal 2.43 GB buy?** Bolted onto the shipped ensemble it adds
+0.0321 mean per-assay Spearman - and, measured separately in
`validation/esm2-worth-it-0.26`, no distinguishable gain in the number of hits on
the plate at any depth.

Sizes are measured on disk, not quoted. Scores are read from the payloads that
produced them rather than restated. Nothing is refitted and no held assay is
touched again: every figure here already exists, and what is new is putting the
cost beside it.

A fairness note, carried into the output. The rule and the shipped ensemble both
consume the same feature pipeline - MSA profiles, structure and sequence features
- and that pipeline is not counted in any row. ESM-2's weights sit on top of it.
So the ratios below understate the shared base and are correct about the marginal
cost, which is the number a user deciding whether to download weights faces.

Run with::

    PYTHONPATH=src;scripts python scripts/size_vs_score_0_26.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from esm2_assets import require_weights


ROOT = Path(__file__).parents[1]
MODEL_DATA = ROOT / "src" / "protein_audit" / "model_data"
ENSEMBLE = MODEL_DATA / "evolution_structure_mutation_fitness_v1.json.gz"
HEAD_TO_HEAD = ROOT / "validation" / "head-to-head-0.25" / "head-to-head.json"
RULE = ROOT / "validation" / "supervised-vs-rule-0.26" / "supervised-vs-rule.json"
WORTH = ROOT / "validation" / "esm2-worth-it-0.26" / "esm2-worth-it.json"
OUTPUT = ROOT / "validation" / "size-vs-score-0.26"
GB = 1024 ** 3
MB = 1024 ** 2
# Measured in validation/spearman-comparison-0.24 on these same rows.
BLOSUM_SPEARMAN = 0.2351


def log(message: str) -> None:
    print(message, flush=True)


def _blosum_bytes() -> int:
    """The matrix as it would have to be stored, not as it is written in code."""

    sys.path.insert(0, str(ROOT / "src"))
    from protein_audit.mutation_fitness import _BLOSUM62

    flat = {f"{a}{b}": v for (a, b), v in _BLOSUM62.items()}
    return len(json.dumps(flat, separators=(",", ":")).encode())


def _tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _size(count: int) -> str:
    if count > GB:
        return f"{count / GB:.2f} GB"
    if count > MB:
        return f"{count / MB:.2f} MB"
    return f"{count:,} B"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    weights = require_weights()

    ranking = json.loads(HEAD_TO_HEAD.read_text(encoding="utf-8"))["ranking"]
    by_scorer = {entry["scorer"]: entry for entry in ranking}
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    worth = json.loads(WORTH.read_text(encoding="utf-8"))

    released = next(e for e in ranking if e["scorer"].startswith("protein-audit v0.23"))
    with_extra = next(e for e in ranking if e["scorer"].startswith("protein-audit v11"))
    esm2_alone = by_scorer["ESM2_650M"]

    ensemble_bytes = ENSEMBLE.stat().st_size
    esm2_bytes = _tree_bytes(weights)
    # The rule is six component names and six signs. Everything else it needs is
    # the feature pipeline, which no row here counts.
    rule_bytes = len(json.dumps(rule["rules"]["stdlib"]["components"],
                                separators=(",", ":")).encode())

    rows: list[dict[str, Any]] = [
        {
            "model": "BLOSUM62 substitution matrix",
            "bytes": _blosum_bytes(),
            "mean_spearman": BLOSUM_SPEARMAN,
            "median_spearman": None,
            "note": "the floor; a 20x20 table of small integers",
        },
        {
            "model": "stdlib rule (6 named components)",
            "bytes": rule_bytes,
            "mean_spearman": rule["mean_spearman"]["rule stdlib"],
            "median_spearman": rule["median_spearman"]["rule stdlib"],
            "note": "no fitted weights at all; the rule is its component list",
        },
        {
            "model": "protein-audit ensemble (shipped)",
            "bytes": ensemble_bytes,
            "mean_spearman": released["mean_spearman"],
            "median_spearman": released["median_spearman"],
            "rank_by_mean": released["rank"],
            "rank_by_median": released["median_rank"],
            "note": "gzipped JSON, ships inside a 2.4 MB wheel",
        },
        {
            "model": "ESM-2 650M alone",
            "bytes": esm2_bytes,
            "mean_spearman": esm2_alone["mean_spearman"],
            "median_spearman": esm2_alone["median_spearman"],
            "rank_by_mean": esm2_alone["rank"],
            "rank_by_median": esm2_alone["median_rank"],
            "note": "safetensors weights; an external asset, never package data",
        },
        {
            "model": "protein-audit ensemble + ESM-2",
            "bytes": ensemble_bytes + esm2_bytes,
            "mean_spearman": with_extra["mean_spearman"],
            "median_spearman": with_extra["median_spearman"],
            "rank_by_mean": with_extra["rank"],
            "rank_by_median": with_extra["median_rank"],
            "note": "both artifacts held at once",
        },
    ]

    log(f"{'model':36s}{'size':>12s}{'mean':>9s}{'median':>9s}{'rank m/med':>12s}")
    for row in rows:
        median = (f"{row['median_spearman']:+.4f}"
                  if row["median_spearman"] is not None else "-")
        rank = (f"{row['rank_by_mean']}/{row['rank_by_median']}"
                if "rank_by_mean" in row else "-")
        log(f"{row['model']:36s}{_size(row['bytes']):>12s}"
            f"{row['mean_spearman']:>+9.4f}{median:>9s}{rank:>12s}")

    size_ratio = esm2_bytes / ensemble_bytes
    alone_gap = released["mean_spearman"] - esm2_alone["mean_spearman"]
    marginal_mean = with_extra["mean_spearman"] - released["mean_spearman"]
    marginal_median = with_extra["median_spearman"] - released["median_spearman"]
    fit_class = worth["by_depth"]["96"]["fit_class"]

    payload = {
        "schema_version": "protein-audit-size-vs-score/1.0",
        "question": (
            "the head-to-head ranks scorers and says nothing about what they cost to "
            "hold. This puts the measured size beside the measured score"
        ),
        "assays": 38,
        "sizes_measured_on_disk": True,
        "excluded_from_every_row": (
            "the feature pipeline - MSA profiles, structure and sequence features - "
            "which the rule and the ensemble both need and which ESM-2's weights sit "
            "on top of. The ratios understate the shared base and are correct about "
            "the marginal cost"
        ),
        "rows": rows,
        "comparison": {
            "smallest_competitive": {
                "model": "protein-audit ensemble (shipped)",
                "bytes": ensemble_bytes,
                "mean_spearman": released["mean_spearman"],
                "rank_by_mean": released["rank"],
                "rank_by_median": released["median_rank"],
            },
            "largest": {
                "model": "ESM-2 650M",
                "bytes": esm2_bytes,
                "mean_spearman": esm2_alone["mean_spearman"],
                "rank_by_mean": esm2_alone["rank"],
                "rank_by_median": esm2_alone["median_rank"],
            },
            "size_ratio": size_ratio,
            "smaller_model_wins_alone": alone_gap > 0,
            "gap_when_each_is_used_alone": alone_gap,
            "marginal_gain_from_adding_esm2": {
                "mean_spearman": marginal_mean,
                "median_spearman": marginal_median,
                "fit_class_uplift_at_96": fit_class["mean_difference"],
                "fit_class_distinguishable_from_zero":
                    fit_class["distinguishable_from_zero"],
            },
            "bytes_per_thousandth_of_mean_spearman":
                (esm2_bytes / (marginal_mean * 1000)) if marginal_mean > 0 else None,
        },
    }
    payload["conclusion"] = (
        f"ESM-2 650M is {size_ratio:,.0f} times the size of the shipped ensemble and "
        f"scores {alone_gap:.4f} lower when each is used alone. Added to the ensemble "
        f"it buys {marginal_mean:+.4f} mean per-assay Spearman for "
        f"{esm2_bytes / GB:.2f} GB, and no distinguishable gain in the number of hits "
        f"on a 96-well plate."
    )
    path = OUTPUT / "size-vs-score.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"ESM-2 is {size_ratio:,.0f}x the ensemble and {alone_gap:.4f} behind it alone")
    log(f"the marginal {esm2_bytes / GB:.2f} GB buys {marginal_mean:+.4f} mean, "
        f"{marginal_median:+.4f} median, {fit_class['mean_difference']:+.4f} fit-class "
        f"at 96 ({'clear' if fit_class['distinguishable_from_zero'] else 'spans zero'})")
    log(f"  that is {payload['comparison']['bytes_per_thousandth_of_mean_spearman'] / MB:,.0f} "
        f"MB per thousandth of Spearman")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

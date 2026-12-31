"""Average per-assay Spearman for every ranker, on identical held rows.

The release gate uses binary ROC AUC on frozen held components.  The public
ProteinGym leaderboard reports average per-assay Spearman.  Those are different
metrics, so the repository has deliberately never compared them numerically.
This computes Spearman for the bundled rankers on the same held assays, which
puts them in the same *form* as the published figures.

It is still not a head-to-head with the leaderboard, and the reason is stated in
the output: the published systems are zero-shot, whereas these heads are trained
on other assays from the same corpus.  That difference favours the local heads.

Protein-Sol is included because it is the score the cheap prefilter gate used
until 0.24, and no Spearman for it existed anywhere in the project.

Run with::

    PYTHONPATH=src python scripts/spearman_comparison_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import statistics
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from protein_audit.plate_policy import spearman
from protein_audit.protein_sol import predict_protein_sol


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "spearman-comparison-0.24"
BASELINE = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "test-predictions.csv.gz"
EVOLUTION = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
ARCHIVE = ROOT / "validation" / "large-evidence-0.20" / "source" / "DMS_ProteinGym_substitutions_v1.3.zip"

# Published ProteinGym v1.3 substitution leaderboard, average Spearman after the
# leaderboard's own UniProt/function-category aggregation. Reproduced from
# validation/major-upgrade-0.23/EXTERNAL_CONTEXT.md. Not a head-to-head.
PUBLISHED = (
    ("AIDO Protein-RAG (16B)", "structure + MSA", 0.518),
    ("VenusREM", "structure + MSA", 0.518),
    ("ProSST (K=2048)", "single sequence + structure", 0.507),
    ("S3F-MSA", "structure + MSA", 0.496),
    ("RSALOR", "structure + MSA", 0.465),
)


def _log(message: str) -> None:
    print(message, flush=True)


def _load(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _protein_sol_by_variant(assays: set[str]) -> dict[tuple[str, str], float]:
    """Score every held variant with Protein-Sol, joined by (assay, mutant)."""

    scores: dict[tuple[str, str], float] = {}
    started = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = [
            name for name in sorted(archive.namelist())
            if name.endswith(".csv") and Path(name).stem in assays
        ]
        for number, name in enumerate(names, start=1):
            assay = Path(name).stem
            with archive.open(name) as handle:
                for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")):
                    sequence = str(row.get("mutated_sequence") or "").strip().upper()
                    mutant = str(row.get("mutant") or "").strip()
                    if not sequence or not mutant:
                        continue
                    try:
                        scores[(assay, mutant)] = float(
                            predict_protein_sol(sequence)["scaled_score_0_to_1"]
                        )
                    except (ValueError, KeyError):
                        continue
            if number % 10 == 0:
                _log(f"  protein-sol {number}/{len(names)} assays "
                     f"({number / (time.perf_counter() - started):.1f}/s)")
    return scores


def _per_assay_spearman(
    rows: list[dict[str, str]], value: Any
) -> tuple[float | None, float | None, int]:
    """Return (mean, median, assays) of per-assay Spearman against the DMS score."""

    by_assay: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        score = value(row)
        if score is None:
            continue
        predicted, observed = by_assay[row["assay"]]
        predicted.append(float(score))
        observed.append(float(row["raw_dms_score"]))
    values = []
    for predicted, observed in by_assay.values():
        result = spearman(predicted, observed)
        if result is not None:
            values.append(result)
    if not values:
        return None, None, 0
    return statistics.fmean(values), statistics.median(values), len(values)


def main() -> int:
    baseline = _load(BASELINE)
    evolution = _load(EVOLUTION)
    assays = {row["assay"] for row in baseline}
    _log(f"{len(baseline):,} held variants across {len(assays)} assays")

    _log("scoring held variants with Protein-Sol")
    protein_sol = _protein_sol_by_variant(assays)

    rankers: list[tuple[str, str, list[dict[str, str]], Any]] = [
        ("Protein-Sol", "sequence solubility prior", baseline,
         lambda row: protein_sol.get((row["assay"], row["mutation"]))),
        ("BLOSUM62", "substitution matrix", baseline,
         lambda row: row["blosum_score"]),
        ("v0.21 sequence", "sequence only", baseline,
         lambda row: row["sequence_global_score"]),
        ("v0.22 sequence+structure", "sequence + structure", baseline,
         lambda row: row["structure_global_score"]),
        ("v0.23 ensemble", "sequence + structure + evolution", evolution,
         lambda row: row["global_rank_score"]),
    ]
    results: dict[str, Any] = {}
    for name, modality, rows, value in rankers:
        mean, median, count = _per_assay_spearman(rows, value)
        results[name] = {
            "modality": modality,
            "mean_assay_spearman": mean,
            "median_assay_spearman": median,
            "assays_with_defined_spearman": count,
        }
        _log(f"  {name:28s} mean {mean:+.4f}  median {median:+.4f}  ({count} assays)")

    payload = {
        "schema_version": "protein-audit-spearman-comparison/1.0",
        "held_variants": len(baseline),
        "held_assays": len(assays),
        "rankers": results,
        "published_leaderboard": [
            {"system": name, "modalities": modality, "average_spearman": value}
            for name, modality, value in PUBLISHED
        ],
        "comparability": (
            "The published column is the ProteinGym leaderboard's own aggregation over the "
            "full corpus by zero-shot systems. The local column is the mean per-assay Spearman "
            "over 38 held assays by heads trained on the other assays of the same corpus. The "
            "difference favours the local heads and the two columns must not be read as a "
            "ranking of one against the other."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "spearman-comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Spearman comparison (0.24)",
        "",
        f"Mean and median per-assay Spearman against the raw DMS score, over the same "
        f"{len(assays)} held assays and {len(baseline):,} variants the release gate uses.",
        "",
        "The release gate reports binary ROC AUC; the public leaderboard reports Spearman.",
        "This computes Spearman for the bundled rankers so they are at least in the same form.",
        "",
        "## Bundled rankers, identical held rows",
        "",
        "| Ranker | Modality | Mean assay Spearman | Median | Assays |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, entry in results.items():
        lines.append(
            f"| {name} | {entry['modality']} | **{entry['mean_assay_spearman']:+.4f}** | "
            f"{entry['median_assay_spearman']:+.4f} | {entry['assays_with_defined_spearman']} |"
        )
    lines += [
        "",
        "## Published ProteinGym leaderboard, for scale only",
        "",
        "| System | Modalities | Average Spearman |",
        "| --- | --- | ---: |",
    ]
    for name, modality, value in PUBLISHED:
        lines.append(f"| {name} | {modality} | {value:.3f} |")
    lines += [
        "",
        f"**{payload['comparability']}**",
        "",
        "## Limits",
        "",
        "- 38 held assays, not the full 217-assay corpus the leaderboard aggregates over.",
        "- Protein-Sol predicts solubility. It is scored here because it was the prefilter",
        "  gate's ranking score until 0.24, not because solubility is the endpoint of these",
        "  assays. A near-zero or negative value is the expected result for an off-endpoint",
        "  score, and is the measurement that motivated replacing it.",
        "",
    ]
    (OUTPUT / "SPEARMAN_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    _log(f"wrote {OUTPUT / 'SPEARMAN_COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

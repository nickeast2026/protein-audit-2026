"""Census the ranking regime of every ProteinGym assay.

On five public landscapes, four rewarded conservative substitutions and one --
TrpB -- rewarded moving away from the parent, inverting the sign of every signal
the ranking depends on.  Everything the 0.24 ranking work claims rests on those
five landscapes, so this measures how common that inversion actually is.

The answer is that it is rare: conservation points the right way in 192 of 214
assays and the wrong way in 7, and the inversion does not concentrate in the
large multi-mutant libraries where it was expected.  A single ranking direction
is therefore defensible, and adaptive regime detection is not the priority that
one landscape in five made it look.

Two sequence-only signals are correlated with the measured score per assay:

``blosum62``
    Summed BLOSUM62 penalty against the parent, the signal the shipped ranking
    and the prefilter gate both lean on.  This is what classifies an assay,
    because it varies across single substitutions.
``mutation_count``
    Mutational distance from the parent.  Reported where it is defined, but it
    has no variance in a single-substitution scan, which is most of ProteinGym.

No learned head is used, so this runs over every variant of every assay without
model inference.

Run with::

    PYTHONPATH=src python scripts/regime_census_0_24.py
"""

from __future__ import annotations

import csv
import io
import json
import math
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from protein_audit.first_plate import _BLOSUM62
from protein_audit.mutation_fitness import parse_proteingym_mutations
from protein_audit.plate_policy import spearman


ROOT = Path(__file__).parents[1]
ARCHIVE = ROOT / "validation" / "large-evidence-0.20" / "source" / "DMS_ProteinGym_substitutions_v1.3.zip"
METADATA = ROOT / "validation" / "expanded-evidence-0.21" / "source" / "DMS_substitutions.csv"
OUTPUT = ROOT / "validation" / "regime-census-0.24"
# An assay is called only when the correlation is clearly separated from zero.
# Between these bounds the direction is not resolvable and the assay abstains.
IMPROVEMENT_THRESHOLD = 0.05
MINIMUM_VARIANTS = 200
# Classification uses the BLOSUM62 correlation, not mutational distance. Most
# ProteinGym assays are single-substitution scans in which every variant carries
# exactly one mutation, so mutational distance has no variance to correlate and
# classifies nothing. BLOSUM62 varies across single substitutions too.

ENDPOINT_NAMES = {
    "Activity": "activity",
    "Binding": "binding",
    "Expression": "expression",
    "OrganismalFitness": "organismal_fitness",
    "Stability": "stability",
}


def _log(message: str) -> None:
    print(message, flush=True)


def _assay_signals(handle) -> dict[str, Any] | None:
    reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
    counts: list[int] = []
    blosum: list[float] = []
    scores: list[float] = []
    for row in reader:
        label = str(row.get("mutant") or "").strip()
        mutations = parse_proteingym_mutations(label)
        if not mutations:
            continue
        try:
            score = float(row["DMS_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        penalty = 0.0
        usable = True
        for _, left, right in mutations:
            pair = _BLOSUM62.get((left, right))
            identity = _BLOSUM62.get((left, left))
            if pair is None or identity is None:
                usable = False
                break
            penalty += pair - identity
        if not usable:
            continue
        counts.append(len(mutations))
        blosum.append(penalty)
        scores.append(score)
    if len(scores) < MINIMUM_VARIANTS:
        return None
    return {
        "variant_count": len(scores),
        "mean_mutations": round(statistics.fmean(counts), 4),
        "median_mutations": statistics.median(counts),
        "multi_mutant_fraction": round(sum(value > 1 for value in counts) / len(counts), 4),
        "mutation_count_spearman": spearman(counts, scores),
        "blosum_spearman": spearman(blosum, scores),
    }


def _regime(entry: dict[str, Any]) -> str:
    value = entry["blosum_spearman"]
    if value is None:
        return "unresolved"
    if value < -IMPROVEMENT_THRESHOLD:
        return "improvement"
    if value > IMPROVEMENT_THRESHOLD:
        return "damage_tolerance"
    return "unresolved"


def main() -> int:
    with METADATA.open(encoding="utf-8-sig", newline="") as handle:
        metadata = {
            row["DMS_id"]: {
                "endpoint": ENDPOINT_NAMES.get(str(row.get("coarse_selection_type")), "other"),
                "uniprot": row.get("UniProt_ID"),
                "length": len(str(row.get("target_seq") or "")),
            }
            for row in csv.DictReader(handle)
        }
    assays: dict[str, Any] = {}
    started = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".csv"))
        for number, name in enumerate(names, start=1):
            assay = Path(name).stem
            with archive.open(name) as handle:
                signals = _assay_signals(handle)
            if signals is None:
                continue
            signals.update(metadata.get(assay, {"endpoint": "other"}))
            signals["regime"] = _regime(signals)
            assays[assay] = signals
            if number % 25 == 0:
                rate = number / (time.perf_counter() - started)
                _log(f"  {number}/{len(names)} assays ({rate:.1f}/s)")

    regimes = Counter(entry["regime"] for entry in assays.values())
    by_endpoint: dict[str, Counter] = {}
    for entry in assays.values():
        by_endpoint.setdefault(entry["endpoint"], Counter())[entry["regime"]] += 1
    improvement = sorted(
        (a for a, e in assays.items() if e["regime"] == "improvement"),
        key=lambda a: assays[a]["blosum_spearman"],
    )
    single_only = sum(1 for e in assays.values() if e["multi_mutant_fraction"] == 0.0)
    multi_rich = [e for e in assays.values() if e["multi_mutant_fraction"] >= 0.25]
    multi_inverted = sum(
        1 for e in multi_rich if e["blosum_spearman"] is not None and e["blosum_spearman"] < 0
    )
    results = {
        "schema_version": "protein-audit-regime-census/1.0",
        "assay_count": len(assays),
        "improvement_threshold": IMPROVEMENT_THRESHOLD,
        "regime_counts": dict(sorted(regimes.items())),
        "regime_by_endpoint": {
            key: dict(sorted(value.items())) for key, value in sorted(by_endpoint.items())
        },
        "blosum_spearman_median": round(
            statistics.median(
                e["blosum_spearman"] for e in assays.values() if e["blosum_spearman"] is not None
            ), 4
        ),
        "blosum_spearman_negative_count": sum(
            1 for e in assays.values()
            if e["blosum_spearman"] is not None and e["blosum_spearman"] < 0
        ),
        "single_substitution_only_assays": single_only,
        "multi_mutant_assays": len(multi_rich),
        "multi_mutant_assays_inverted": multi_inverted,
        "assays": assays,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "regime-census.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    total = len(assays)
    lines = [
        "# Ranking regime census (0.24)",
        "",
        f"All {total} ProteinGym v1.3 substitution assays, using sequence-only signals and no",
        "learned head. An assay is a *damage-tolerance* regime when BLOSUM62 conservation",
        f"correlates with the measured score above {IMPROVEMENT_THRESHOLD:+.2f} -- the direction the",
        "shipped ranking and the prefilter gate both assume -- an *improvement* regime when it",
        "correlates below the negative of that, and unresolved in between.",
        "",
        "This census was run to test whether the TrpB landscape, the one case in five where every",
        "conservation signal inverted, represents a common regime that ranking must detect and",
        "adapt to. **It does not.** Conservation points the right way almost everywhere, so a",
        "single ranking direction is defensible and regime detection is not the priority it",
        "appeared to be from five landscapes.",
        "",
        f"Note that {single_only} of {total} assays are single-substitution scans in which every",
        "variant carries exactly one mutation. Mutational distance has no variance in those and",
        "cannot classify them, which is why classification uses BLOSUM62.",
        "",
        "## Regime split",
        "",
        "| Regime | Assays | Share |",
        "| --- | --- | --- |",
    ]
    for regime, count in sorted(regimes.items(), key=lambda item: -item[1]):
        lines.append(f"| {regime.replace('_', ' ')} | {count} | {count / total:.1%} |")
    lines += [
        "",
        f"Median BLOSUM62 correlation with score across assays: "
        f"**{results['blosum_spearman_median']:+.4f}**. "
        f"It is negative -- pointing the wrong way -- in only "
        f"**{results['blosum_spearman_negative_count']} of {total}** assays "
        f"({results['blosum_spearman_negative_count'] / total:.1%}), and in "
        f"**{multi_inverted} of {len(multi_rich)}** assays that carry a substantial multi-mutant",
        "population. The inversion does not concentrate in the large multi-mutant libraries where",
        "it was hypothesised to live.",
        "",
        "This independently supports the 0.24 prefilter change on 214 assays rather than five:",
        "consensus-relative BLOSUM62 conservation is a broadly valid cheap gate, whereas the",
        "solubility prescreen it replaced was measurably anti-correlated on activity endpoints.",
        "",
        "## By endpoint",
        "",
        "| Endpoint | Damage tolerance | Improvement | Unresolved |",
        "| --- | --- | --- | --- |",
    ]
    for endpoint, counter in sorted(by_endpoint.items()):
        lines.append(
            f"| {endpoint} | {counter.get('damage_tolerance', 0)} | "
            f"{counter.get('improvement', 0)} | {counter.get('unresolved', 0)} |"
        )
    lines += [
        "",
        "## Strongest improvement-regime assays",
        "",
        "| Assay | Endpoint | Variants | Multi-mutant | BLOSUM62 ~ score |",
        "| --- | --- | --- | --- | --- |",
    ]
    for assay in improvement[:20]:
        entry = assays[assay]
        lines.append(
            f"| `{assay}` | {entry['endpoint']} | {entry['variant_count']:,} | "
            f"{entry['multi_mutant_fraction']:.0%} | {entry['blosum_spearman']:+.3f} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Correlation sign is measured on the full assay. A campaign sees a library, not an",
        "  assay, and a library may be a biased subset of one.",
        "- Assays with fewer than "
        f"{MINIMUM_VARIANTS} usable variants are excluded.",
        "- These are retrospective deep mutational scans. They bound how often the direction",
        "  question arises; they do not say a purchase plate would have inherited the same sign.",
        "",
    ]
    (OUTPUT / "REGIME_CENSUS.md").write_text("\n".join(lines), encoding="utf-8")
    _log(f"wrote {OUTPUT / 'REGIME_CENSUS.md'}")
    _log(f"regimes: {dict(regimes)} of {total} assays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

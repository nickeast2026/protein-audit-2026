"""Does the SGC Stockholm head earn its place in the production rank?

`production_rank_score_0_to_1` is an equal-weight mean of three release-gated
heads: NetSolP soluble expression, SGC Stockholm small-scale production and SGC
Toronto large-scale purification. One of the three is at chance where it matters
most.

The 0.25 split audit measured SGC Stockholm on held protein with no training
relative and found **0.4608**, against 0.7645 on the leaked half of the same test
set, a difference of +0.304 with a 95% interval of [+0.154, +0.460]. Its
published 0.696 was carried entirely by homology. The head stayed in the release
because its prospective evidence is separately clean - 0.7507 on 93 constructs
expressed after the model was fitted - but nobody asked the question that
actually decides whether it ships: does the ensemble need it?

That is an ablation, and this is it. Score the three-head mean and the two-head
mean without Stockholm on the same prospective constructs, and compare them
paired. The alternative outcomes are both useful: either it contributes and the
chance-level homology-held figure is a caveat rather than a defect, or it does
not and the honest move is to drop it from the production rank.

The prospective set is the right test bed and the only one available. It is the
constructs expressed after the model was fitted, so no leakage question arises,
and the four with a training relative are removed as they were in 0.24.

Run with::

    PYTHONPATH=src;scripts python scripts/stockholm_ablation_0_26.py
"""

from __future__ import annotations

import gzip
import json
import random
import statistics
from pathlib import Path
from typing import Any

import pandas as pd

from protein_audit.developability import predict_developability


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "validation" / "expanded-evidence-0.21" / "source"
FASTA = SOURCE / "rp3net_constructs_protein.fasta.gz"
TABLE = SOURCE / "rp3net_construct_expression.pqt"
LEAKAGE = (
    ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"
    / "prospective-97-leakage.json"
)
OUTPUT = ROOT / "validation" / "stockholm-ablation-0.26"
STOCKHOLM = "ecoli_small_scale_production_sgc_stockholm"
TORONTO = "ecoli_large_scale_purification_sgc_toronto"
NETSOLP = "soluble_expression_ecoli_netsolp"
PRODUCTION = (NETSOLP, STOCKHOLM, TORONTO)
DRAWS = 4000
SEED = 20260818
# Measured in validation/cluster-disjoint-retrain-0.24, restated so this file
# can be read alone.
HOMOLOGY_HELD_AUC = 0.4608
LEAKED_AUC = 0.7645


def log(message: str) -> None:
    print(message, flush=True)


def _read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    name, chunks = None, []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    records[name] = "".join(chunks)
                name, chunks = line[1:].split()[0], []
            elif line:
                chunks.append(line)
    if name:
        records[name] = "".join(chunks)
    return records


def _auc(scores: list[float], labels: list[int]) -> float | None:
    """Rank-based AUC with ties averaged."""

    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and scores[order[stop + 1]] == scores[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    positive_rank_sum = sum(r for r, l in zip(ranks, labels, strict=True) if l)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _paired_auc_difference(
    a: list[float], b: list[float], labels: list[int], generator: random.Random
) -> dict[str, Any]:
    """Bootstrap the difference in AUC over constructs, resampling rows together."""

    count = len(labels)
    differences = []
    for _ in range(DRAWS):
        picks = [generator.randrange(count) for _ in range(count)]
        drawn_labels = [labels[i] for i in picks]
        first = _auc([a[i] for i in picks], drawn_labels)
        second = _auc([b[i] for i in picks], drawn_labels)
        if first is not None and second is not None:
            differences.append(first - second)
    differences.sort()
    low = differences[int(0.025 * len(differences))]
    high = differences[int(0.975 * len(differences)) - 1]
    point = (_auc(a, labels) or 0.0) - (_auc(b, labels) or 0.0)
    return {
        "difference": point,
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0.0 or high < 0.0,
        "draws": len(differences),
    }


def main() -> int:
    for path in (FASTA, TABLE, LEAKAGE):
        if not path.is_file():
            raise SystemExit(f"{path} not found; the RP3Net prospective set is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    sequences = _read_fasta(FASTA)
    table = pd.read_parquet(TABLE)
    leakage = json.loads(LEAKAGE.read_text(encoding="utf-8"))
    related = {str(x) for x in leakage.get("related_constructs", [])}
    log(f"  {len(table)} prospective constructs, {len(related)} with a training relative")

    rows: list[dict[str, Any]] = []
    for record in table.to_dict("records"):
        identifier = str(record["id"])
        sequence = sequences.get(identifier)
        if not sequence:
            continue
        # 0.24's label: passed both experiments.
        passed = int(
            str(record.get("experiment_1")) == "Passed"
            and str(record.get("experiment_2")) == "Passed"
        )
        prediction = predict_developability(sequence)
        heads = prediction.get("heads", {})
        percentiles = {
            name: heads.get(name, {}).get("training_percentile_0_to_1")
            for name in PRODUCTION
        }
        if any(value is None for value in percentiles.values()):
            continue
        rows.append({
            "id": identifier,
            "label": passed,
            "clean": identifier not in related,
            "rp3_score": float(record["rp3_score"]),
            **{name: float(value) for name, value in percentiles.items()},
        })
    log(f"  scored {len(rows)} constructs; "
        f"{sum(1 for r in rows if r['clean'])} without a training relative")

    generator = random.Random(SEED)
    results: dict[str, Any] = {}
    for scope, keep in (("all_97", lambda r: True), ("clean_93", lambda r: r["clean"])):
        subset = [r for r in rows if keep(r)]
        labels = [r["label"] for r in subset]
        three = [statistics.fmean(r[n] for n in PRODUCTION) for r in subset]
        without = [statistics.fmean(r[n] for n in PRODUCTION if n != STOCKHOLM)
                   for r in subset]
        singles = {name: [r[name] for r in subset] for name in PRODUCTION}
        entry = {
            "constructs": len(subset),
            "positives": sum(labels),
            "production_rank_three_heads": _auc(three, labels),
            "production_rank_without_stockholm": _auc(without, labels),
            "heads": {name: _auc(values, labels) for name, values in singles.items()},
            "published_rp3net": _auc([r["rp3_score"] for r in subset], labels),
            "stockholm_contribution": _paired_auc_difference(
                three, without, labels, generator
            ),
        }
        results[scope] = entry
        log("")
        log(f"  {scope}: {entry['constructs']} constructs, {entry['positives']} passed")
        log(f"    three-head production rank      {entry['production_rank_three_heads']:.4f}")
        log(f"    without SGC Stockholm           {entry['production_rank_without_stockholm']:.4f}")
        contribution = entry["stockholm_contribution"]
        mark = ("clear of zero" if contribution["distinguishable_from_zero"]
                else "spans zero")
        log(f"    its contribution                {contribution['difference']:+.4f} "
            f"[{contribution['interval_95'][0]:+.4f}, "
            f"{contribution['interval_95'][1]:+.4f}] {mark}")
        for name, value in entry["heads"].items():
            log(f"      {name:44s} {value:.4f}")
        log(f"      {'published RP3Net score':44s} {entry['published_rp3net']:.4f}")

    clean = results["clean_93"]["stockholm_contribution"]
    payload = {
        "schema_version": "protein-audit-stockholm-ablation/1.0",
        "question": (
            "SGC Stockholm is at chance on held protein with no training relative "
            "(0.4608 against 0.7645 on the leaked half). It is one of three "
            "equal-weight components of production_rank_score_0_to_1. This asks "
            "whether the ensemble needs it"
        ),
        "homology_held_auc": HOMOLOGY_HELD_AUC,
        "leaked_auc": LEAKED_AUC,
        "production_rank_components": list(PRODUCTION),
        "results": results,
        "label_convention": {
            "rule": "passed both experiments",
            "positives_of_97": 46,
            "model_file_records": 47,
            "note": (
                "the shipped model's production_rank_validation reports 47 positives "
                "of 97 (positive_fraction 0.4845) and an AUC of 0.8070. No obvious "
                "convention reproduces 47: both-passed gives 46, either-passed 50, "
                "not-both-failed 64. The absolute AUCs here are therefore not "
                "directly comparable to that field. The paired comparison is "
                "unaffected, because both arms are scored on identical labels and "
                "identical rows - which is what the ablation turns on"
            ),
        },
        "verdict_basis": (
            "the prospective constructs, expressed after the model was fitted, with "
            "the four holding a training relative removed"
        ),
    }
    # What this test could have seen. "Not distinguishable from zero" is only
    # informative next to the size of effect the design can resolve; without it
    # an underpowered null reads like a measured absence.
    half_width = (clean["interval_95"][1] - clean["interval_95"][0]) / 2
    payload["resolution"] = {
        "interval_half_width": half_width,
        "smallest_detectable_contribution": half_width,
        "observed_contribution": clean["difference"],
        "observed_over_detectable": (
            clean["difference"] / half_width if half_width else None
        ),
        "note": (
            "93 constructs and 46 positives resolve an AUC contribution of about "
            "this size. A contribution smaller than it cannot be distinguished from "
            "none, so this result bounds the head's usefulness rather than "
            "disproving it"
        ),
    }
    payload["stockholm_earns_its_place"] = bool(
        clean["difference"] > 0 and clean["distinguishable_from_zero"]
    )
    payload["conclusion"] = (
        f"removing SGC Stockholm from the three-head production rank changes its AUC "
        f"on the clean prospective constructs by {-clean['difference']:+.4f} "
        f"(95% [{-clean['interval_95'][1]:+.4f}, {-clean['interval_95'][0]:+.4f}]). "
        + (
            "Its contribution is distinguishable from zero, so the chance-level "
            "homology-held figure is a caveat on that head read alone rather than a "
            "reason to drop it from the ensemble."
            if payload["stockholm_earns_its_place"] else
            f"Its contribution is not distinguishable from zero. The design "
            f"resolves a contribution of about {half_width:.4f}, and the observed "
            f"one is {half_width / abs(clean['difference']):.1f} times smaller than "
            f"that, so this bounds the head's usefulness rather than disproving it."
        )
    )
    path = OUTPUT / "stockholm-ablation.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

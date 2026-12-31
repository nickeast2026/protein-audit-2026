"""Is the RP3Net gap real, and can the package close it or should it defer?

Two records now report that the published RP3Net score reaches 0.8150 on the 93
clean prospective constructs where this package's three-head production rank
reaches 0.8050, and both leave it there. A difference between two point
estimates on 93 rows is not a finding, and calling it one - as this project's own
summaries have - was premature.

Three questions, in the order that decides what to do:

**Is the gap distinguishable from zero?** Paired over constructs, resampling both
scores on the same rows. If it is not, there is nothing to act on and the
comparison should stop being described as a deficit.

**Does combining beat either alone?** An equal-weight rank average of the two.
If the blend wins, the honest response is to use RP3Net alongside rather than to
chase it.

**Where does any advantage sit?** Uniform across the score range, or concentrated
at the top where a plate is actually drawn from. A method that is better on
average but not among the candidates you would buy is a different proposition
from one that is better where it counts.

The label convention is this project's own - a construct passed when it passed
both experiments, 46 of 97 - and differs from the 47 the shipped model file
records. The absolute AUCs are therefore not comparable to that field, and the
paired comparisons here are unaffected because both arms use identical labels on
identical rows. See validation/stockholm-ablation-0.26.

Run with::

    PYTHONPATH=src;scripts python scripts/rp3net_gap_0_27.py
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
OUTPUT = ROOT / "validation" / "rp3net-gap-0.27"
PRODUCTION = (
    "soluble_expression_ecoli_netsolp",
    "ecoli_small_scale_production_sgc_stockholm",
    "ecoli_large_scale_purification_sgc_toronto",
)
DRAWS = 4000
SEED = 20260824
TOP_FRACTIONS = (0.25, 0.5)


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


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def _auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = _ranks(scores)
    positive_rank_sum = sum(r for r, l in zip(ranks, labels, strict=True) if l)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _paired_auc(
    a: list[float], b: list[float], labels: list[int], generator: random.Random
) -> dict[str, Any]:
    count = len(labels)
    differences = []
    for _ in range(DRAWS):
        picks = [generator.randrange(count) for _ in range(count)]
        drawn = [labels[i] for i in picks]
        first = _auc([a[i] for i in picks], drawn)
        second = _auc([b[i] for i in picks], drawn)
        if first is not None and second is not None:
            differences.append(first - second)
    differences.sort()
    low = differences[int(0.025 * len(differences))]
    high = differences[int(0.975 * len(differences)) - 1]
    return {
        "difference": (_auc(a, labels) or 0.0) - (_auc(b, labels) or 0.0),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0.0 or high < 0.0,
        "draws": len(differences),
    }


def _normalised_ranks(values: list[float]) -> list[float]:
    ranks = _ranks(values)
    span = max(len(values) - 1, 1)
    return [(r - 1.0) / span for r in ranks]


def _precision_at(scores: list[float], labels: list[int], fraction: float) -> float:
    depth = max(1, round(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda i: -scores[i])[:depth]
    return sum(labels[i] for i in order) / depth


def main() -> int:
    for path in (FASTA, TABLE, LEAKAGE):
        if not path.is_file():
            raise SystemExit(f"{path} not found; the prospective set is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    sequences = _read_fasta(FASTA)
    table = pd.read_parquet(TABLE)
    related = {
        str(x) for x in
        json.loads(LEAKAGE.read_text(encoding="utf-8")).get("related_constructs", [])
    }

    rows: list[dict[str, Any]] = []
    for record in table.to_dict("records"):
        identifier = str(record["id"])
        sequence = sequences.get(identifier)
        if not sequence:
            continue
        prediction = predict_developability(sequence)
        heads = prediction.get("heads", {})
        percentiles = [
            heads.get(name, {}).get("training_percentile_0_to_1") for name in PRODUCTION
        ]
        if any(value is None for value in percentiles):
            continue
        rows.append({
            "id": identifier,
            "label": int(
                str(record.get("experiment_1")) == "Passed"
                and str(record.get("experiment_2")) == "Passed"
            ),
            "clean": identifier not in related,
            "package": statistics.fmean(float(v) for v in percentiles),
            "rp3net": float(record["rp3_score"]),
        })
    log(f"  {len(rows)} constructs scored, "
        f"{sum(1 for r in rows if r['clean'])} without a training relative")

    generator = random.Random(SEED)
    results: dict[str, Any] = {}
    for scope, keep in (("all_97", lambda r: True), ("clean_93", lambda r: r["clean"])):
        subset = [r for r in rows if keep(r)]
        labels = [r["label"] for r in subset]
        package = [r["package"] for r in subset]
        rp3net = [r["rp3net"] for r in subset]
        blend = [
            (a + b) / 2.0
            for a, b in zip(_normalised_ranks(package), _normalised_ranks(rp3net))
        ]
        entry = {
            "constructs": len(subset),
            "positives": sum(labels),
            "auc": {
                "package_production_rank": _auc(package, labels),
                "rp3net": _auc(rp3net, labels),
                "equal_weight_rank_blend": _auc(blend, labels),
            },
            "rp3net_minus_package": _paired_auc(rp3net, package, labels, generator),
            "blend_minus_rp3net": _paired_auc(blend, rp3net, labels, generator),
            "blend_minus_package": _paired_auc(blend, package, labels, generator),
            "agreement_of_the_two_scores": None,
            "precision_at_top": {
                f"{int(f * 100)}pct": {
                    "package": _precision_at(package, labels, f),
                    "rp3net": _precision_at(rp3net, labels, f),
                    "blend": _precision_at(blend, labels, f),
                }
                for f in TOP_FRACTIONS
            },
        }
        pr = _normalised_ranks(package)
        rr = _normalised_ranks(rp3net)
        mean_p, mean_r = statistics.fmean(pr), statistics.fmean(rr)
        dp = [v - mean_p for v in pr]
        dr = [v - mean_r for v in rr]
        denominator = (sum(v * v for v in dp) ** 0.5) * (sum(v * v for v in dr) ** 0.5)
        entry["agreement_of_the_two_scores"] = (
            sum(a * b for a, b in zip(dp, dr)) / denominator if denominator else None
        )
        results[scope] = entry

        log("")
        log(f"  {scope}: {entry['constructs']} constructs, {entry['positives']} passed")
        for name, value in entry["auc"].items():
            log(f"    {name:28s} {value:.4f}")
        gap = entry["rp3net_minus_package"]
        mark = "clear of zero" if gap["distinguishable_from_zero"] else "spans zero"
        log(f"    RP3Net - package  {gap['difference']:+.4f} "
            f"[{gap['interval_95'][0]:+.4f}, {gap['interval_95'][1]:+.4f}] {mark}")
        blend_gap = entry["blend_minus_rp3net"]
        mark = "clear of zero" if blend_gap["distinguishable_from_zero"] else "spans zero"
        log(f"    blend  - RP3Net   {blend_gap['difference']:+.4f} "
            f"[{blend_gap['interval_95'][0]:+.4f}, "
            f"{blend_gap['interval_95'][1]:+.4f}] {mark}")
        log(f"    the two scores agree at Spearman "
            f"{entry['agreement_of_the_two_scores']:+.4f}")
        for depth, values in entry["precision_at_top"].items():
            log(f"    precision in the top {depth:>5s}: "
                + ", ".join(f"{k} {v:.3f}" for k, v in values.items()))

    clean = results["clean_93"]
    payload = {
        "schema_version": "protein-audit-rp3net-gap/1.0",
        "question": (
            "two records report RP3Net ahead of this package's production rank on "
            "the prospective constructs and leave it there. This asks whether the "
            "gap is distinguishable, whether combining beats either, and where any "
            "advantage sits"
        ),
        "label_convention": {
            "rule": "passed both experiments",
            "positives_of_97": sum(r["label"] for r in rows),
            "model_file_records": 47,
            "note": (
                "this project's own convention; the shipped model file records 47 "
                "and no obvious rule reproduces it, so absolute AUCs here are not "
                "comparable to that field. Paired comparisons are unaffected"
            ),
        },
        "results": results,
    }
    gap = clean["rp3net_minus_package"]
    blend_gap = clean["blend_minus_rp3net"]
    payload["gap_is_real"] = gap["distinguishable_from_zero"]
    payload["blend_beats_rp3net"] = blend_gap["distinguishable_from_zero"] and (
        blend_gap["difference"] > 0
    )
    payload["conclusion"] = (
        f"on the 93 clean constructs RP3Net reaches "
        f"{clean['auc']['rp3net']:.4f} against this package's "
        f"{clean['auc']['package_production_rank']:.4f}, a difference of "
        f"{gap['difference']:+.4f} (95% [{gap['interval_95'][0]:+.4f}, "
        f"{gap['interval_95'][1]:+.4f}]). "
        + (
            "The gap is distinguishable from zero."
            if payload["gap_is_real"] else
            "The gap is not distinguishable from zero, so describing it as a "
            "deficit was premature: 93 constructs cannot separate these two "
            "methods."
        )
    )
    path = OUTPUT / "rp3net-gap.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

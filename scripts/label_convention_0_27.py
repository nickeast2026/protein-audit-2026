"""Which label convention, and does any conclusion depend on the answer?

The shipped model file reports 47 positives of 97 prospective constructs. Two
0.26 analyses counted 46 and recorded the difference as unexplained, which left
two AUC figures in this project quietly incomparable.

The difference is now identified: the shipped figure counts a construct as
passing when **experiment_1 alone** reads "Passed". The analyses counted a
construct as passing when **both experiments** read "Passed".

Neither is obviously right, and the raw column values are why. `experiment_1`
holds Passed, Not Passed, Ambigous, "Ambigous (passed)", "Ambigous/Passed" and
"Passed (ambigous)"; `experiment_2` adds "Not Pased" - a typo - along with "Not
passed (size)" and "Failed in run". Any rule is an interpretation of free text
entered by hand, and a rule that reads one column ignores half the evidence
while a rule that demands both discards the constructs where the two disagree.

So rather than declare a winner, this measures whether it matters. Every
conclusion the two 0.26 analyses drew is recomputed under both conventions. A
finding that survives both is robust to a choice nobody documented; one that
does not was resting on it.

Run with::

    PYTHONPATH=src;scripts python scripts/label_convention_0_27.py
"""

from __future__ import annotations

import gzip
import json
import random
import statistics
from collections import Counter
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
OUTPUT = ROOT / "validation" / "label-convention-0.27"
STOCKHOLM = "ecoli_small_scale_production_sgc_stockholm"
PRODUCTION = (
    "soluble_expression_ecoli_netsolp",
    STOCKHOLM,
    "ecoli_large_scale_purification_sgc_toronto",
)
DRAWS = 4000
SEED = 20260824
CONVENTIONS = {
    "first_experiment_only": lambda r: int(str(r.get("experiment_1")) == "Passed"),
    "both_experiments": lambda r: int(
        str(r.get("experiment_1")) == "Passed"
        and str(r.get("experiment_2")) == "Passed"
    ),
}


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
    total = sum(r for r, l in zip(ranks, labels, strict=True) if l)
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def _paired_auc(
    a: list[float], b: list[float], labels: list[int], generator: random.Random
) -> dict[str, Any]:
    count = len(labels)
    differences = []
    for _ in range(DRAWS):
        picks = [generator.randrange(count) for _ in range(count)]
        drawn = [labels[i] for i in picks]
        first, second = _auc([a[i] for i in picks], drawn), _auc([b[i] for i in picks], drawn)
        if first is not None and second is not None:
            differences.append(first - second)
    differences.sort()
    return {
        "difference": (_auc(a, labels) or 0.0) - (_auc(b, labels) or 0.0),
        "interval_95": [
            differences[int(0.025 * len(differences))],
            differences[int(0.975 * len(differences)) - 1],
        ],
        "distinguishable_from_zero": (
            differences[int(0.025 * len(differences))] > 0
            or differences[int(0.975 * len(differences)) - 1] < 0
        ),
    }


def _normalised(values: list[float]) -> list[float]:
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
    raw_values = {
        column: dict(Counter(str(v) for v in table[column]))
        for column in ("experiment_1", "experiment_2")
    }
    log("  raw label values, entered by hand:")
    for column, counts in raw_values.items():
        log(f"    {column}: {counts}")

    records = []
    for record in table.to_dict("records"):
        identifier = str(record["id"])
        sequence = sequences.get(identifier)
        if not sequence:
            continue
        heads = predict_developability(sequence).get("heads", {})
        percentiles = {
            name: heads.get(name, {}).get("training_percentile_0_to_1")
            for name in PRODUCTION
        }
        if any(v is None for v in percentiles.values()):
            continue
        records.append({
            "clean": identifier not in related,
            "rp3net": float(record["rp3_score"]),
            "raw": record,
            **{k: float(v) for k, v in percentiles.items()},
        })

    generator = random.Random(SEED)
    results: dict[str, Any] = {}
    for name, rule in CONVENTIONS.items():
        subset = [r for r in records if r["clean"]]
        labels = [rule(r["raw"]) for r in subset]
        three = [statistics.fmean(r[n] for n in PRODUCTION) for r in subset]
        without = [
            statistics.fmean(r[n] for n in PRODUCTION if n != STOCKHOLM) for r in subset
        ]
        rp3net = [r["rp3net"] for r in subset]
        blend = [
            (a + b) / 2.0 for a, b in zip(_normalised(three), _normalised(rp3net))
        ]
        entry = {
            "positives_of_97": sum(rule(r["raw"]) for r in records),
            "positives_in_clean_93": sum(labels),
            "auc": {
                "package": _auc(three, labels),
                "without_stockholm": _auc(without, labels),
                "rp3net": _auc(rp3net, labels),
                "blend": _auc(blend, labels),
            },
            "stockholm_contribution": _paired_auc(three, without, labels, generator),
            "rp3net_minus_package": _paired_auc(rp3net, three, labels, generator),
            "blend_minus_rp3net": _paired_auc(blend, rp3net, labels, generator),
            "precision_top_25pct": {
                "package": _precision_at(three, labels, 0.25),
                "rp3net": _precision_at(rp3net, labels, 0.25),
            },
        }
        results[name] = entry
        log("")
        log(f"  {name}: {entry['positives_of_97']} positives of 97, "
            f"{entry['positives_in_clean_93']} in the clean 93")
        for key, value in entry["auc"].items():
            log(f"    {key:20s} {value:.4f}")
        for key in ("stockholm_contribution", "rp3net_minus_package", "blend_minus_rp3net"):
            c = entry[key]
            mark = "clear" if c["distinguishable_from_zero"] else "spans zero"
            log(f"    {key:24s} {c['difference']:+.4f} "
                f"[{c['interval_95'][0]:+.4f}, {c['interval_95'][1]:+.4f}] {mark}")
        p = entry["precision_top_25pct"]
        log(f"    precision top 25%: package {p['package']:.3f} | rp3net {p['rp3net']:.3f}")

    a, b = results["first_experiment_only"], results["both_experiments"]
    agreements = {
        "stockholm_contribution_indistinguishable": (
            not a["stockholm_contribution"]["distinguishable_from_zero"]
            and not b["stockholm_contribution"]["distinguishable_from_zero"]
        ),
        "rp3net_gap_indistinguishable": (
            not a["rp3net_minus_package"]["distinguishable_from_zero"]
            and not b["rp3net_minus_package"]["distinguishable_from_zero"]
        ),
        "blend_advantage_not_established": (
            not a["blend_minus_rp3net"]["distinguishable_from_zero"]
            and not b["blend_minus_rp3net"]["distinguishable_from_zero"]
        ),
        "package_leads_in_the_top_quartile": (
            a["precision_top_25pct"]["package"] > a["precision_top_25pct"]["rp3net"]
            and b["precision_top_25pct"]["package"] > b["precision_top_25pct"]["rp3net"]
        ),
    }
    payload = {
        "schema_version": "protein-audit-label-convention/1.0",
        "resolved": (
            "the shipped model file's 47 positives of 97 count experiment_1 alone "
            "reading 'Passed'; the 0.26 analyses counted 46 by requiring both "
            "experiments. The discrepancy recorded as unexplained is explained"
        ),
        "raw_label_values": raw_values,
        "why_no_winner_is_declared": (
            "both columns are free text entered by hand, including a misspelling "
            "and several qualified passes. Reading one column ignores half the "
            "evidence; demanding both discards the constructs where they disagree. "
            "The useful question is whether any conclusion depends on the choice"
        ),
        "conventions": results,
        "conclusions_agree_under_both": agreements,
        "every_conclusion_survives": all(agreements.values()),
    }
    payload["conclusion"] = (
        "every conclusion the 0.26 analyses drew holds under both conventions"
        if payload["every_conclusion_survives"] else
        "at least one conclusion depends on the label convention and must be "
        "restated with it"
    )
    path = OUTPUT / "label-convention.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    for key, value in agreements.items():
        log(f"  {key:44s} {value}")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

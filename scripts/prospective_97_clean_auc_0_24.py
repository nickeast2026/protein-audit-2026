"""The SGC heads re-scored on the prospective set with its related constructs removed.

The decomposition in ``leaked_head_impact_0_24.py`` found that the SGC Stockholm
head's published test AUC of 0.696 is carried entirely by the leaked half of its
test set: 0.764 on test proteins with a training relative, 0.461 on those without,
a gap of +0.304 whose interval is clear of zero. On the clean half the head is
indistinguishable from chance.

That is not the whole case for the head, because its release gate has a second
leg. Both SGC heads also require ROC AUC of at least 0.60 on an untouched
prospective set of 97 constructs, and that set was measured at 4.1% related to
the training corpus, which is clean by every standard used in this audit.

So the question that decides whether these heads keep shipping is narrow: does
the prospective evidence survive removing the four related constructs? If it
does, the heads have one leaked evaluation and one clean one, and the clean one
is the forward test. If it does not, they have neither.

Run with::

    PYTHONPATH=src;scripts python scripts/prospective_97_clean_auc_0_24.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_remaining_heads_0_24 import CANONICAL, EXPANDED, _read_fasta_gzip  # noqa: E402
from leaked_head_impact_0_24 import OUTPUT, _shipped_scores  # noqa: E402


HEADS = (
    ("ecoli_small_scale_production_sgc_stockholm", "SGC Stockholm small-scale production"),
    ("ecoli_large_scale_purification_sgc_toronto", "SGC Toronto large-scale purification"),
    ("soluble_expression_ecoli_netsolp", "NetSolP soluble expression (baseline on the same rows)"),
)


def log(message: str) -> None:
    print(message, flush=True)


def _interval(labels: list[int], scores: list[float], *, draws: int = 4000):
    generator = random.Random(20260812)
    size = len(labels)
    values: list[float] = []
    for _ in range(draws):
        picks = [generator.randrange(size) for _ in range(size)]
        sampled = [labels[i] for i in picks]
        if len(set(sampled)) < 2:
            continue
        values.append(roc_auc_score(sampled, [scores[i] for i in picks]))
    if not values:
        return None
    values.sort()
    return {
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
        "draws": len(values),
    }


def main() -> int:
    import pandas as pd

    OUTPUT.mkdir(parents=True, exist_ok=True)
    related = set(
        json.loads((OUTPUT / "prospective-97-leakage.json").read_text(encoding="utf-8"))[
            "related_constructs"
        ]
    )
    fasta = _read_fasta_gzip(EXPANDED / "rp3net_constructs_protein.fasta.gz")
    table = pd.read_parquet(EXPANDED / "rp3net_construct_expression.pqt")
    rows: list[dict[str, Any]] = []
    for row in table.itertuples():
        sequence = fasta.get(str(row.id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        rows.append({
            "id": str(row.id),
            "sequence": sequence,
            # The trainer's conservative definition: ambiguous outcomes are negative.
            "label": int(str(row.experiment_1).strip().lower() == "passed"),
            "published_rp3_score": float(row.rp3_score),
            "related": str(row.id) in related,
        })
    clean = [row for row in rows if not row["related"]]
    log(f"{len(rows)} prospective constructs, {len(rows) - len(clean)} with a training "
        f"relative removed, {len(clean)} clean")
    log(f"positives: {sum(r['label'] for r in rows)} of {len(rows)} overall, "
        f"{sum(r['label'] for r in clean)} of {len(clean)} clean")

    results: dict[str, Any] = {
        "schema_version": "protein-audit-prospective-97-clean/1.0",
        "question": (
            "Both SGC release gates require ROC AUC of at least 0.60 on the "
            "prospective 97. This re-scores that gate with the four related "
            "constructs removed, so it rests on genuinely unseen protein."
        ),
        "constructs": len(rows),
        "related_removed": len(rows) - len(clean),
        "clean_constructs": len(clean),
        "gate_threshold": 0.60,
        "heads": {},
    }
    for head_name, label in HEADS:
        scores_all = _shipped_scores(head_name, [row["sequence"] for row in rows])
        scores_clean = [
            score for score, row in zip(scores_all, rows, strict=True) if not row["related"]
        ]
        truth_all = [row["label"] for row in rows]
        truth_clean = [row["label"] for row in clean]
        auc_all = roc_auc_score(truth_all, scores_all)
        auc_clean = roc_auc_score(truth_clean, scores_clean)
        interval = _interval(truth_clean, scores_clean)
        passes = auc_clean >= 0.60
        log(f"== {label}")
        log(f"   all 97      AUC {auc_all:.4f}")
        log(f"   clean {len(clean):<3d}   AUC {auc_clean:.4f}"
            + (f"  95% [{interval['p2_5']:.4f}, {interval['p97_5']:.4f}]" if interval else "")
            + f"   gate at 0.60: {'passes' if passes else 'FAILS'}")
        results["heads"][head_name] = {
            "label": label,
            "auc_all_97": auc_all,
            "auc_clean": auc_clean,
            "clean_interval": interval,
            "gate_passes_on_clean_rows": passes,
            "interval_clears_the_gate": bool(interval and interval["p2_5"] >= 0.60),
        }
    published = [row["published_rp3_score"] for row in clean]
    baseline = roc_auc_score([row["label"] for row in clean], published)
    results["published_rp3net_score_on_clean_rows"] = baseline
    log(f"== published RP3Net score on the same clean rows: AUC {baseline:.4f}")
    path = OUTPUT / "prospective-97-clean-auc.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

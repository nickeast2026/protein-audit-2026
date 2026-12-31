"""Compare the released split against a cluster-disjoint retrain.

The 0.24 split audit found that 16 of 38 held ProteinGym assays had a >=30%
identity, >=80% coverage neighbour in training.  Re-scoring the stored
predictions answered only the test-side question -- whether those assays were
scored anomalously well -- and they were not.  The remaining question is whether
having their homologues in *training* helped, and that needs a retrain.

Two comparisons are reported, because only one of them is clean:

headline
    The released model on its own held split against the retrained model on the
    cluster-disjoint held split.  This is what "reported accuracy" becomes under
    a strict split, but the two test sets differ, so it is not a controlled
    comparison of training sets.

controlled
    Both models on the assays held out under *both* schemes.  Same evaluation
    rows, different training sets, so the difference isolates what training on
    homologues was worth.  This set is small, and its size is reported with it.

Run with::

    PYTHONPATH=src python scripts/compare_split_retrain_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24"
OLD_MANIFEST = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "split-manifest.json"
NEW_MANIFEST = ROOT / "validation" / "split-audit-0.24" / "proteingym-cluster-split-manifest.json"
OLD_PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "test-predictions.csv.gz"
NEW_PREDICTIONS = OUTPUT / "test-predictions.csv.gz"
PLATE_SIZE = 96


def _auc(labels: list[int], scores: list[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranked = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(ranked):
        stop = position
        while stop + 1 < len(ranked) and scores[ranked[stop + 1]] == scores[ranked[position]]:
            stop += 1
        average = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[ranked[index]] = average
        position = stop + 1
    positive_rank_sum = sum(ranks[index] for index in range(len(labels)) if labels[index])
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _first_plate_uplift(labels: list[int], scores: list[float]) -> float | None:
    if len(labels) < PLATE_SIZE:
        return None
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:PLATE_SIZE]
    return statistics.fmean(labels[index] for index in order) - statistics.fmean(labels)


def _load(path: Path, column: str) -> dict[str, tuple[list[int], list[float]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if column not in (rows[0] if rows else {}):
        available = sorted(rows[0]) if rows else []
        raise SystemExit(f"{path.name} has no column {column!r}; available: {available}")
    by_assay: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        labels, scores = by_assay[row["assay"]]
        labels.append(int(row["label"]))
        scores.append(float(row[column]))
    return dict(by_assay)


def _metrics(
    by_assay: dict[str, tuple[list[int], list[float]]], assays: list[str]
) -> dict[str, Any]:
    all_labels: list[int] = []
    all_scores: list[float] = []
    assay_auc: list[float] = []
    uplift: list[float] = []
    for assay in assays:
        labels, scores = by_assay[assay]
        all_labels.extend(labels)
        all_scores.extend(scores)
        value = _auc(labels, scores)
        if value is not None:
            assay_auc.append(value)
        lift = _first_plate_uplift(labels, scores)
        if lift is not None:
            uplift.append(lift)
    return {
        "assay_count": len(assays),
        "row_count": len(all_labels),
        "global_auc": _auc(all_labels, all_scores),
        "median_assay_auc": statistics.median(assay_auc) if assay_auc else None,
        "median_first_96_uplift": statistics.median(uplift) if uplift else None,
    }


def _cell(value: float | None, digits: int = 6) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def main() -> int:
    if not NEW_PREDICTIONS.exists():
        raise SystemExit(
            f"{NEW_PREDICTIONS} not found. Run train_structure_aware_mutation.py with "
            "--splits-manifest first."
        )
    old_splits = {
        item["assay"]: item["split"]
        for item in json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))["assignments"]
    }
    new_splits = {
        item["sequence_id"]: item["split"]
        for item in json.loads(NEW_MANIFEST.read_text(encoding="utf-8"))["assignments"]
    }
    old = _load(OLD_PREDICTIONS, "structure_global_score")
    new = _load(NEW_PREDICTIONS, "structure_global_score")
    old_test = sorted(a for a in old if old_splits.get(a) == "test")
    new_test = sorted(a for a in new if new_splits.get(a) == "test")
    common = sorted(set(old) & set(new) & {a for a in new_test if old_splits.get(a) == "test"})

    results = {
        "schema_version": "protein-audit-split-retrain-comparison/1.0",
        "headline": {
            "released_family_disjoint": _metrics(old, old_test),
            "retrained_cluster_disjoint": _metrics(new, new_test),
            "caveat": (
                "different held assays, so this shows what reported accuracy becomes under a "
                "strict split, not a controlled comparison of training sets"
            ),
        },
        "controlled": {
            "evaluation_assays": common,
            "released_family_disjoint": _metrics(old, common) if common else None,
            "retrained_cluster_disjoint": _metrics(new, common) if common else None,
            "caveat": (
                "identical evaluation rows and different training sets, so the difference is "
                "attributable to training-set composition; the assay count is small"
            ),
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Cluster-disjoint retrain (0.24)",
        "",
        "Does training on homologues of the held assays inflate reported accuracy?",
        "The split audit answered the test side (it does not). This answers the training side",
        "by retraining the sequence+structure mutation model on cluster-disjoint splits at 30%",
        "identity and 80% coverage.",
        "",
        "## Headline: reported accuracy under each split rule",
        "",
        "| Split rule | Held assays | Rows | Global AUC | Median assay AUC | Median first-96 uplift |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, key in (
        ("released, family/sketch-component", "released_family_disjoint"),
        ("retrained, cluster-disjoint 30%", "retrained_cluster_disjoint"),
    ):
        block = results["headline"][key]
        lines.append(
            f"| {label} | {block['assay_count']} | {block['row_count']:,} | "
            f"{_cell(block['global_auc'])} | {_cell(block['median_assay_auc'])} | "
            f"{_cell(block['median_first_96_uplift'])} |"
        )
    lines += [
        "",
        f"_{results['headline']['caveat']}._",
        "",
        "## Controlled: same evaluation rows, different training sets",
        "",
    ]
    if common:
        lines += [
            "| Training split | Assays | Rows | Global AUC | Median assay AUC | Median first-96 uplift |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for label, key in (
            ("trained with homologues present", "released_family_disjoint"),
            ("trained cluster-disjoint", "retrained_cluster_disjoint"),
        ):
            block = results["controlled"][key]
            lines.append(
                f"| {label} | {block['assay_count']} | {block['row_count']:,} | "
                f"{_cell(block['global_auc'])} | {_cell(block['median_assay_auc'])} | "
                f"{_cell(block['median_first_96_uplift'])} |"
            )
        lines += ["", f"_{results['controlled']['caveat']}._", "", "Evaluation assays:", ""]
        lines += [f"- `{assay}`" for assay in common]
    else:
        lines.append("No assay is held out under both schemes, so no controlled comparison exists.")
    lines += [
        "",
        "## Limits",
        "",
        "- One model family (sequence+structure mutation fitness). The stability, solubility",
        "  and evolution heads are not retrained here.",
        "- Cluster-disjoint splits were built by the pure-Python fallback backend, which can",
        "  miss a remote pair MMseqs2 would find, so residual leakage is possible.",
        "- The retrained model is a measurement, not a release candidate. It has not been",
        "  through the release gates the shipped heads passed.",
        "",
    ]
    (OUTPUT / "RETRAIN_COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT / 'RETRAIN_COMPARISON.md'}")
    for scope in ("headline", "controlled"):
        for key in ("released_family_disjoint", "retrained_cluster_disjoint"):
            block = results[scope][key]
            if block:
                print(
                    f"{scope:11s} {key:32s} assays={block['assay_count']:3d} "
                    f"global_auc={_cell(block['global_auc'])} "
                    f"median_assay_auc={_cell(block['median_assay_auc'])}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Does the leakage in the SGC and NetSolP heads inflate their reported accuracy?

Three of the five newly measured universes leak badly: 71.7% of SGC Toronto test
sequences have a training relative at 30% identity, 47.6% for SGC Stockholm and
13.5% of the NESG proteins the NetSolP head reports as its untouched test. Those
counts say the splits are not homology-disjoint. They do not say the published
numbers are wrong.

Retraining answers that, but slowly and with a confound: a new split rule changes
both what is held out and how much training data remains. There is a faster and
cleaner question available here, because the shipped head already exists. Split
its own reported test set into the rows that have a training relative and the
rows that do not, and score the shipped head on each. If leakage is doing work,
the leaked rows are where the head looks good.

That decomposition needs no retraining, carries no training-volume confound, and
is a statement about the published number rather than about a substitute for it.
The cluster-disjoint refit follows for the heads where the decomposition says
there is something to correct.

Run with::

    PYTHONPATH=src;scripts python scripts/leaked_head_impact_0_24.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from protein_audit.developability import _head_prediction, _load_model
from protein_audit.stability import stability_features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_remaining_heads_0_24 import (  # noqa: E402
    CANONICAL,
    EXPANDED,
    LARGE,
    OUTPUT as MANIFEST_DIR,
    _key,
    _read_fasta_gzip,
)
from train_expanded_evidence_0_21 import (  # noqa: E402
    _apply_calibration,
    _fit_calibration,
    _fit_classifier,
    _raw_logits,
)


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"


def log(message: str) -> None:
    print(message, flush=True)


def _manifest(name: str) -> dict[str, Any]:
    path = MANIFEST_DIR / f"{name}-cluster-split-manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _leaked_keys(name: str, held: str) -> tuple[set[str], dict[str, str]]:
    """Held sequences sharing a cluster with a sequence the head was fitted on."""

    payload = _manifest(name)
    cluster_of = {
        str(item["sequence_id"]): str(item["cluster_representative"])
        for item in payload["assignments"]
    }
    previous = {
        str(item["sequence_id"]): str(item["previous_split"])
        for item in payload["assignments"]
    }
    members: dict[str, list[str]] = {}
    for key, representative in cluster_of.items():
        members.setdefault(representative, []).append(key)
    fitted = {"train", "valid"}
    leaked: set[str] = set()
    for group in members.values():
        kinds = {previous[m] for m in group}
        if held in kinds and kinds & fitted:
            leaked.update(m for m in group if previous[m] == held)
    return leaked, {
        key: str(item["split"])
        for key, item in zip(
            (str(a["sequence_id"]) for a in payload["assignments"]),
            payload["assignments"],
            strict=True,
        )
    }


def _bootstrap_auc(labels: list[int], scores: list[float], *, draws: int = 2000):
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


def _bootstrap_difference(
    left: tuple[list[int], list[float]], right: tuple[list[int], list[float]],
    *, draws: int = 2000,
):
    """Interval on leaked AUC minus clean AUC, resampling the two groups apart.

    The groups are different sequences, so this is unpaired. Both are resampled
    on every draw, which is what makes the interval reflect the small clean
    group rather than only the large leaked one.
    """

    generator = random.Random(20260812)
    values: list[float] = []
    for _ in range(draws):
        pair = []
        for labels, scores in (left, right):
            size = len(labels)
            picks = [generator.randrange(size) for _ in range(size)]
            sampled = [labels[i] for i in picks]
            if len(set(sampled)) < 2:
                pair = []
                break
            pair.append(roc_auc_score(sampled, [scores[i] for i in picks]))
        if len(pair) == 2:
            values.append(pair[0] - pair[1])
    if not values:
        return None
    values.sort()
    return {
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
        "draws": len(values),
    }


def _bootstrap_paired_delta(
    labels: list[int], left: list[float], right: list[float], *, draws: int = 2000,
):
    """Interval on right AUC minus left AUC, resampling rows once for both."""

    generator = random.Random(20260812)
    size = len(labels)
    values: list[float] = []
    for _ in range(draws):
        picks = [generator.randrange(size) for _ in range(size)]
        sampled = [labels[i] for i in picks]
        if len(set(sampled)) < 2:
            continue
        values.append(
            roc_auc_score(sampled, [right[i] for i in picks])
            - roc_auc_score(sampled, [left[i] for i in picks])
        )
    if not values:
        return None
    values.sort()
    return {
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
        "draws": len(values),
    }


def _shipped_scores(head_name: str, sequences: list[str]) -> list[float]:
    model = _load_model()
    head = model["heads"][head_name]
    scores = []
    for sequence in sequences:
        features = [float(value) for value in stability_features(sequence)]
        scores.append(float(_head_prediction(features, len(sequence), head)["prediction"]))
    return scores


def _decompose(
    label: str, head_name: str, rows: list[dict[str, Any]], leaked: set[str],
) -> dict[str, Any]:
    """The shipped head's own test AUC, split by whether a row has a relative."""

    held = [row for row in rows if row["split"] == "test"]
    scores = _shipped_scores(head_name, [row["sequence"] for row in held])
    groups: dict[str, dict[str, list]] = {"leaked": {"y": [], "p": []}, "clean": {"y": [], "p": []}}
    for row, score in zip(held, scores, strict=True):
        bucket = "leaked" if row["key"] in leaked else "clean"
        groups[bucket]["y"].append(row["label"])
        groups[bucket]["p"].append(score)
    result: dict[str, Any] = {"head": head_name, "held_rows": len(held)}
    everything = roc_auc_score([r["label"] for r in held], scores) if len(
        set(r["label"] for r in held)
    ) == 2 else None
    result["reported_style_auc_on_all_held_rows"] = everything
    log(f"== {label} ({head_name})")
    log(f"   all held rows      n={len(held):,}  AUC "
        + (f"{everything:.4f}" if everything is not None else "n/a"))
    for bucket in ("leaked", "clean"):
        y, p = groups[bucket]["y"], groups[bucket]["p"]
        auc = roc_auc_score(y, p) if len(set(y)) == 2 else None
        interval = _bootstrap_auc(y, p) if auc is not None else None
        result[bucket] = {
            "rows": len(y),
            "positive_fraction": (sum(y) / len(y)) if y else None,
            "roc_auc": auc,
            "interval": interval,
        }
        log(f"   {bucket:11s}        n={len(y):,}  AUC "
            + (f"{auc:.4f}" if auc is not None else "n/a")
            + (f"  95% [{interval['p2_5']:.4f}, {interval['p97_5']:.4f}]" if interval else ""))
    if result["leaked"]["roc_auc"] is not None and result["clean"]["roc_auc"] is not None:
        result["leaked_minus_clean"] = result["leaked"]["roc_auc"] - result["clean"]["roc_auc"]
        difference = _bootstrap_difference(
            (groups["leaked"]["y"], groups["leaked"]["p"]),
            (groups["clean"]["y"], groups["clean"]["p"]),
        )
        result["leaked_minus_clean_interval"] = difference
        spans = difference is not None and difference["p2_5"] <= 0 <= difference["p97_5"]
        result["inflation_distinguishable_from_zero"] = difference is not None and not spans
        log(f"   leaked minus clean {result['leaked_minus_clean']:+.4f}"
            + (f"  95% [{difference['p2_5']:+.4f}, {difference['p97_5']:+.4f}]"
               if difference else "")
            + ("  (spans zero)" if spans else ""))
    return result


def _refit(
    label: str, head_name: str, rows: list[dict[str, Any]], assigned: dict[str, str],
    leaked: set[str],
) -> dict[str, Any]:
    """Refit cluster-disjoint and compare on the clean rows both rules hold out."""

    matrix = np.asarray(
        [stability_features(row["sequence"]) for row in rows], dtype=np.float32
    )
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)
    new = np.asarray([assigned.get(row["key"], "train") for row in rows], dtype=object)
    train = np.flatnonzero(new == "train")
    valid = np.flatnonzero(new == "valid")
    shared = np.asarray([
        index for index, row in enumerate(rows)
        if row["split"] == "test" and row["key"] not in leaked
        and assigned.get(row["key"]) == "test"
    ])
    if len(shared) < 30 or len(set(labels[shared].tolist())) < 2:
        log(f"   refit skipped: only {len(shared)} shared clean held rows")
        return {"comparable": False, "shared_rows": int(len(shared))}
    estimator = _fit_classifier(matrix[train], labels[train], iterations=150)
    slope, intercept, _ = _fit_calibration(_raw_logits(estimator, matrix[valid]), labels[valid])
    refit_scores = _apply_calibration(_raw_logits(estimator, matrix[shared]), slope, intercept)
    shipped_scores = _shipped_scores(head_name, [rows[i]["sequence"] for i in shared])
    truth = labels[shared].tolist()
    shipped_auc = roc_auc_score(truth, shipped_scores)
    refit_auc = roc_auc_score(truth, refit_scores.tolist())
    interval = _bootstrap_paired_delta(truth, shipped_scores, refit_scores.tolist())
    spans = interval is not None and interval["p2_5"] <= 0 <= interval["p97_5"]
    log(f"   shared clean held rows n={len(shared):,}  shipped {shipped_auc:.4f}  "
        f"cluster-disjoint {refit_auc:.4f}  delta {refit_auc - shipped_auc:+.4f}"
        + (f"  95% [{interval['p2_5']:+.4f}, {interval['p97_5']:+.4f}]" if interval else "")
        + ("  (spans zero)" if spans else ""))
    return {
        "comparable": True,
        "delta_interval": interval,
        "delta_distinguishable_from_zero": interval is not None and not spans,
        "shared_rows": int(len(shared)),
        "cluster_disjoint_train_rows": int(len(train)),
        "released_train_rows": int(sum(1 for row in rows if row["split"] == "train")),
        "shipped_auc": shipped_auc,
        "cluster_disjoint_auc": refit_auc,
        "delta": refit_auc - shipped_auc,
    }


def load_rp3_rows(source_name: str) -> list[dict[str, Any]]:
    import pandas as pd

    table = pd.read_parquet(EXPANDED / "rp3.pqt")
    fasta = _read_fasta_gzip(EXPANDED / "rp3.fasta.gz")
    names = {"TRAIN": "train", "VALIDATION": "valid", "TEST": "test"}
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for row in table.itertuples():
        if str(row.source) != source_name:
            continue
        sequence = fasta.get(str(row.fasta_id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        key = _key(sequence)
        if key in seen:
            continue
        seen.add(key)
        split = names.get(str(row.ds_type))
        if split is None:
            continue
        rows.append({
            "key": key, "sequence": sequence, "split": split,
            "label": int(bool(row.yield_binary)),
        })
    return rows


def load_netsolp_rows() -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    with (LARGE / "PSI_Biology_solubility_trainset.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            key = _key(sequence)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "key": key, "sequence": sequence, "split": "train",
                "label": int(float(row["solublility|0=Insoluble|1=Soluble"])),
            })
    with (LARGE / "NESG_testset.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            key = _key(sequence)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "key": key, "sequence": sequence, "split": "test",
                "label": int(row["solubility"]),
            })
    return rows


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    universes = (
        ("sgc-toronto", "ecoli_large_scale_purification_sgc_toronto",
         lambda: load_rp3_rows("SGC_Toronto")),
        ("sgc-stockholm", "ecoli_small_scale_production_sgc_stockholm",
         lambda: load_rp3_rows("SGC_Stockholm")),
        ("netsolp-solubility", "soluble_expression_ecoli_netsolp", load_netsolp_rows),
    )
    results: dict[str, Any] = {
        "schema_version": "protein-audit-leaked-head-impact/1.0",
        "question": (
            "The shipped head is scored on its own reported test rows, split by "
            "whether a row has a >=30% identity relative in what the head was fitted "
            "on. No retraining, so no training-volume confound."
        ),
        "universes": {},
    }
    for name, head_name, loader in universes:
        rows = loader()
        leaked, assigned = _leaked_keys(name, "test")
        entry = _decompose(name, head_name, rows, leaked)
        entry["cluster_disjoint_refit"] = _refit(name, head_name, rows, assigned, leaked)
        results["universes"][name] = entry
    path = OUTPUT / "leaked-head-impact.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

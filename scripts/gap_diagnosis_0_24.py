"""Diagnose where the remaining AUC lives before building anything else.

Fifteen variants have been tried. Everything classical failed, the language
model was worth +0.031 validation AUC, and v11 sits at 0.7870 against a 0.80
target. Rather than guess at a sixteenth, this asks three questions of data
already on disk.

1. Where is the gap?  Per-assay AUC on validation against endpoint, assay size,
   alignment depth and sequence length. If the shortfall is concentrated in one
   stratum, that stratum is the work; if it is diffuse, no single feature fixes
   it.

2. What is complementary?  The salvaged comparator archive carries 97 published
   scorers on 16 held assays. For each, this measures the *marginal* gain of
   rank-averaging it with the local head, not its standalone score. A scorer can
   rank poorly alone and still be the best thing to add, and the reverse is more
   common than it should be.

3. What is the ceiling?  An oracle over the local head plus its best complement
   bounds what any weighting of the two could reach.

Run with::

    PYTHONPATH=src python scripts/gap_diagnosis_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import statistics
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from protein_audit.plate_policy import spearman


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
ARCHIVE = ROOT / "validation" / "major-upgrade-0.23" / "comparators" / "zero_shot_substitutions_scores.zip"
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
ITERATIONS = ROOT / "validation" / "head-iteration-0.24"
OUTPUT = ROOT / "validation" / "gap-diagnosis-0.24"
NOT_A_SCORER = {"mutant", "mutated_sequence", "DMS_score", "DMS_score_bin"}
# Indices inside the 18-column evolution block, which the cache stores separately.
COL_EFFECTIVE_SEQS = 13
COL_APPLICABLE = 0


def log(message: str) -> None:
    print(message, flush=True)


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ordered = scores[order]
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and ordered[stop + 1] == ordered[position]:
            stop += 1
        ranks[order[position:stop + 1]] = (position + stop) / 2.0 + 1.0
        position = stop + 1
    return (float(ranks[labels == 1].sum()) - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def recover(path: Path):
    data = path.read_bytes()
    members: dict[str, tuple[int, int, int]] = {}
    offset = 0
    while True:
        index = data.find(b"PK\x03\x04", offset)
        if index < 0 or index + 30 > len(data):
            break
        method = struct.unpack("<H", data[index + 8:index + 10])[0]
        csize = struct.unpack("<I", data[index + 18:index + 22])[0]
        nlen, elen = struct.unpack("<HH", data[index + 26:index + 30])
        name = data[index + 30:index + 30 + nlen].decode("utf-8", "replace")
        start = index + 30 + nlen + elen
        if csize > 0 and start + csize <= len(data):
            members[name] = (method, start, start + csize)
        offset = index + 4
    return data, members


def question_one(report: dict[str, Any]) -> None:
    """Where is the validation gap concentrated?"""

    cache = np.load(CACHE, allow_pickle=False)
    scores = np.load(ITERATIONS / "v11" / "scores_valid.npy")
    labels = cache["label_valid"]
    assays = cache["assay_valid"]
    endpoints = cache["endpoint_valid"]
    evolution = cache["evolution_valid"]
    rows = []
    for assay in sorted(set(assays.tolist())):
        index = np.flatnonzero(assays == assay)
        value = _auc(labels[index], scores[index])
        if value is None:
            continue
        rows.append({
            "assay": assay,
            "auc": value,
            "variants": int(len(index)),
            "endpoint": str(endpoints[index][0]),
            "alignment_depth": float(np.mean(evolution[index, COL_EFFECTIVE_SEQS])),
            "profile_coverage": float(np.mean(evolution[index, COL_APPLICABLE])),
            "positive_fraction": float(labels[index].mean()),
        })
    log(f"question 1: {len(rows)} validation assays")
    by_endpoint: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_endpoint[row["endpoint"]].append(row["auc"])
    log("  per-endpoint median assay AUC and share of variants:")
    total = sum(r["variants"] for r in rows)
    for endpoint, values in sorted(by_endpoint.items(), key=lambda x: -len(x[1])):
        share = sum(r["variants"] for r in rows if r["endpoint"] == endpoint) / total
        log(f"    {endpoint:20s} n={len(values):>2d}  median AUC {statistics.median(values):.4f}"
            f"  share {share:.1%}")
    below = [r for r in rows if r["auc"] < 0.75]
    log(f"  assays below 0.75 AUC: {len(below)} of {len(rows)}, "
        f"{sum(r['variants'] for r in below)/total:.1%} of variants")
    for key in ("variants", "alignment_depth", "profile_coverage", "positive_fraction"):
        rho = spearman([r[key] for r in rows], [r["auc"] for r in rows])
        log(f"  assay AUC vs {key:20s} rho {rho:+.3f}" if rho is not None else f"  {key}: undefined")
    report["question_1_where"] = {
        "assays": rows,
        "per_endpoint_median_auc": {k: statistics.median(v) for k, v in by_endpoint.items()},
        "assays_below_0_75": len(below),
    }


def question_two(report: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Which published scorer adds most when combined with the local head?"""

    data, members = recover(ARCHIVE)
    recovered = {n[:-4]: members[n] for n in members if n.endswith(".csv")}
    cache = np.load(CACHE, allow_pickle=False)
    assays, mutations = cache["assay_test"], cache["mutation_test"]
    ours = np.load(ITERATIONS / "v11" / "scores_test.npy")
    local: dict[str, dict[str, float]] = defaultdict(dict)
    for index in range(len(assays)):
        local[str(assays[index])][str(mutations[index])] = float(ours[index])
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        measured: dict[str, dict[str, float]] = defaultdict(dict)
        for row in csv.DictReader(handle):
            measured[row["assay"]][row["mutation"]] = float(row["raw_dms_score"])
    shared = sorted(set(recovered) & set(local))
    marginal: dict[str, list[float]] = defaultdict(list)
    standalone: dict[str, list[float]] = defaultdict(list)
    baseline: list[float] = []
    for assay in shared:
        method, start, end = recovered[assay]
        text = (zlib.decompress(data[start:end], -15) if method == 8 else data[start:end]).decode(
            "utf-8", "replace"
        )
        reader = csv.DictReader(io.StringIO(text))
        published = [r for r in reader if r["mutant"] in local[assay]]
        if len(published) < 50:
            continue
        observed = [measured[assay][r["mutant"]] for r in published]
        mine = np.array([local[assay][r["mutant"]] for r in published])
        mine_rank = rankdata(mine) / len(mine)
        base = spearman(mine.tolist(), observed)
        if base is None:
            continue
        baseline.append(base)
        for scorer in (reader.fieldnames or []):
            if scorer in NOT_A_SCORER:
                continue
            try:
                values = np.array([float(r[scorer]) for r in published])
            except (TypeError, ValueError):
                continue
            alone = spearman(values.tolist(), observed)
            if alone is None:
                continue
            combined = spearman(
                ((rankdata(values) / len(values)) + mine_rank).tolist(), observed
            )
            if combined is None:
                continue
            standalone[scorer].append(alone)
            marginal[scorer].append(combined - base)
    complete = {k: v for k, v in marginal.items() if len(v) == len(baseline)}
    ranked = sorted(
        ((k, statistics.fmean(v), statistics.fmean(standalone[k])) for k, v in complete.items()),
        key=lambda item: -item[1],
    )
    log("")
    log(f"question 2: marginal gain when rank-averaged with v11, {len(baseline)} assays")
    log(f"  v11 baseline on these assays: {statistics.fmean(baseline):+.4f}")
    log(f"  {'scorer':28s}{'marginal':>10s}{'standalone':>12s}")
    for name, gain, alone in ranked[:18]:
        log(f"  {name:28s}{gain:>+10.4f}{alone:>+12.4f}")
    log("  ...")
    for name, gain, alone in ranked[-4:]:
        log(f"  {name:28s}{gain:>+10.4f}{alone:>+12.4f}")
    report["question_2_complementary"] = {
        "baseline_mean_spearman": statistics.fmean(baseline),
        "assays": len(baseline),
        "scorers": [
            {"scorer": n, "marginal_gain": g, "standalone": a} for n, g, a in ranked
        ],
    }
    return ranked


def question_three(report: dict[str, Any], ranked: list[tuple[str, float, float]]) -> None:
    """What could any weighting of the head and its best complement reach?"""

    if not ranked:
        return
    best = ranked[0][0]
    log("")
    log(f"question 3: ceiling with the strongest complement ({best})")
    log(f"  best marginal gain at equal weight: {ranked[0][1]:+.4f}")
    log(f"  v11 validation AUC today: 0.7870, target 0.80, gap +0.0130")
    families = {
        "inverse folding / structure": [
            "ESM-IF1", "ProteinMPNN", "MIF", "MIFST", "SaProt_650M_AF2", "ProSST-2048",
        ],
        "MSA / evolutionary": ["GEMME", "EVE_ensemble", "EVmutation", "DeepSequence_ensemble", "ESCOTT"],
        "language model": ["ESM2_650M", "ESM1v_ensemble", "ESM1b", "PoET"],
        "hybrid MSA+structure": ["S3F_MSA", "S2F_MSA", "VenusREM"],
    }
    lookup = {n: (g, a) for n, g, a in ranked}
    log("  mean marginal gain by model family:")
    for family, names in families.items():
        present = [lookup[n][0] for n in names if n in lookup]
        if present:
            log(f"    {family:28s} {statistics.fmean(present):+.4f}   (n={len(present)})")
    report["question_3_ceiling"] = {
        "best_complement": best,
        "best_marginal_gain": ranked[0][1],
        "family_marginal_gain": {
            family: statistics.fmean([lookup[n][0] for n in names if n in lookup])
            for family, names in families.items()
            if any(n in lookup for n in names)
        },
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema_version": "protein-audit-gap-diagnosis/1.0"}
    question_one(report)
    ranked = question_two(report)
    question_three(report, ranked)
    (OUTPUT / "gap-diagnosis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    log("")
    log(f"wrote {OUTPUT / 'gap-diagnosis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

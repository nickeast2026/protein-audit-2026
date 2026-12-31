"""Score the released and cluster-disjoint developability heads on one shared test set.

Retraining under a new split rule changes two things at once: what is held out and
how much training data remains. Comparing the released test Spearman against the
cluster-disjoint test Spearman therefore compares two different populations, and
the difference cannot be attributed to leakage.

The controlled question is narrower and answerable. Sequences that are test under
both the released rule and the cluster-disjoint rule were never trained on by
either model, so both models can be scored on exactly those sequences. Any gap
there is attributable to the fitting, not to the evaluation set.

Run with::

    PYTHONPATH=src;scripts python scripts/controlled_developability_retrain_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

from protein_audit.developability import predict_developability
from protein_audit.plate_policy import spearman

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_split_integrity_0_24 import load_esol, load_meltome_human  # noqa: E402


ROOT = Path(__file__).parents[1]
MANIFESTS = ROOT / "validation" / "split-audit-0.24"
RELEASED_MODEL = ROOT / "src" / "protein_audit" / "model_data" / "developability_prescreen_v1.json.gz"
CLUSTER_MODEL = (
    ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"
    / "developability_cluster30.json.gz"
)
EVIDENCE_DB = ROOT / "validation" / "evidence-database" / "protein-audit-evidence-v3.sqlite3"
MELTOME_HUMAN = ROOT / "validation" / "public-evidence-0.14" / "source" / "meltome-human.csv.gz"
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")


def log(message: str) -> None:
    print(message, flush=True)


def _manifest(name: str) -> dict[str, str]:
    payload = json.loads((MANIFESTS / f"{name}-cluster-split-manifest.json").read_text("utf-8"))
    return {str(item["sequence_id"]): str(item["split"]) for item in payload["assignments"]}


def _esol_targets() -> dict[str, float]:
    """Measured soluble fraction per sequence, keyed the way the trainer keys it."""

    database = sqlite3.connect(EVIDENCE_DB)
    database.row_factory = sqlite3.Row
    rows = {
        str(row["sequence_pk"]): float(row["value"])
        for row in database.execute(
            """SELECT sequence_pk, value_real AS value FROM measurements
               WHERE source_id='esol_niwa_2009' AND property_type='soluble_fraction'
                 AND value_real IS NOT NULL"""
        )
    }
    database.close()
    return rows


def _meltome_targets() -> dict[str, float]:
    targets: dict[str, float] = {}
    with gzip.open(MELTOME_HUMAN, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = str(row["sequence"]).strip().upper()
            if not sequence or not set(sequence) <= CANONICAL:
                continue
            key = hashlib.sha256(sequence.encode("ascii", "ignore")).hexdigest()[:16]
            targets.setdefault(key, float(row["target"]))
    return targets


def _paired_bootstrap(
    released: list[float], cluster: list[float], observed: list[float], *, draws: int = 2000
) -> dict[str, float]:
    """Percentile interval on the paired difference, resampling sequences together.

    With 46 shared eSOL sequences a point estimate carries almost no information,
    so the interval is the result rather than a decoration on it.
    """

    generator = random.Random(20260812)
    size = len(observed)
    differences: list[float] = []
    for _ in range(draws):
        picks = [generator.randrange(size) for _ in range(size)]
        if len({observed[i] for i in picks}) < 3:
            continue
        differences.append(
            spearman([cluster[i] for i in picks], [observed[i] for i in picks])
            - spearman([released[i] for i in picks], [observed[i] for i in picks])
        )
    differences.sort()
    return {
        "draws": len(differences),
        "delta_p2_5": differences[int(0.025 * len(differences))],
        "delta_p97_5": differences[int(0.975 * (len(differences) - 1))],
    }


def _score(sequences: dict[str, str], keys: list[str], head: str, model: Path) -> list[float]:
    scores: list[float] = []
    for key in keys:
        prediction = predict_developability(sequences[key], model_path=str(model))
        scores.append(float(prediction["heads"][head]["prediction"]))
    return scores


def _comparison(
    label: str, head: str, sequences: dict[str, str], shared: list[str],
    targets: dict[str, float],
) -> dict[str, Any]:
    if len(shared) < 30:
        log(f"   {label}: only {len(shared)} sequences, too few for a comparison")
        return {"head": head, "shared_rows": len(shared), "comparable": False}
    observed = [targets[key] for key in shared]
    released_scores = _score(sequences, shared, head, RELEASED_MODEL)
    cluster_scores = _score(sequences, shared, head, CLUSTER_MODEL)
    released_rho = spearman(released_scores, observed)
    cluster_rho = spearman(cluster_scores, observed)
    interval = _paired_bootstrap(released_scores, cluster_scores, observed)
    spans = interval["delta_p2_5"] <= 0 <= interval["delta_p97_5"]
    log(f"   {label}: n={len(shared):,}  released {released_rho:+.4f}  "
        f"cluster-disjoint {cluster_rho:+.4f}  delta {cluster_rho - released_rho:+.4f}  "
        f"95% [{interval['delta_p2_5']:+.4f}, {interval['delta_p97_5']:+.4f}]"
        + ("  (spans zero)" if spans else ""))
    return {
        "head": head,
        "comparable": True,
        "shared_rows": len(shared),
        "released_model_spearman": released_rho,
        "cluster_disjoint_model_spearman": cluster_rho,
        "delta": cluster_rho - released_rho,
        "delta_95_interval": interval,
        "delta_distinguishable_from_zero": not spans,
    }


def _universe(
    label: str, head: str, sequences: dict[str, str], released: dict[str, str],
    manifest: dict[str, str], targets: dict[str, float],
) -> dict[str, Any]:
    usable = [
        key for key in sequences
        if key in targets and set(sequences[key]) <= CANONICAL
    ]
    shared = sorted(
        key for key in usable
        if released.get(key) == "test" and manifest.get(key) == "test"
    )
    # Held out of fitting under both rules but usable for calibration, which is a
    # weaker guarantee applied symmetrically. It exists because the strict
    # intersection is too small on eSOL to separate a fit difference from noise.
    never_trained = sorted(
        key for key in usable
        if released.get(key) != "train" and manifest.get(key) != "train"
    )
    log(f"== {label} ({head}), {len(usable):,} sequences with a target")
    return {
        "test_under_both_rules": _comparison(
            "test under both rules", head, sequences, shared, targets),
        "never_in_training_under_either_rule": _comparison(
            "never trained under either", head, sequences, never_trained, targets),
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    esol_sequences, esol_released = load_esol()
    meltome_sequences, meltome_released = load_meltome_human()
    results = {
        "schema_version": "protein-audit-developability-controlled-retrain/1.0",
        "question": (
            "Both models are scored on sequences held out under both split rules, so "
            "neither trained on them and the evaluation population is identical."
        ),
        "esol": _universe(
            "esol", "soluble_expression", esol_sequences, esol_released,
            _manifest("esol"), _esol_targets(),
        ),
        "meltome_human": _universe(
            "meltome-human", "thermal_stability", meltome_sequences, meltome_released,
            _manifest("meltome-human"), _meltome_targets(),
        ),
        "caveat": (
            "The cluster-disjoint model trains on fewer rows for both heads, so a small "
            "negative delta is consistent with training volume rather than with the "
            "released splits having been optimistic."
        ),
    }
    path = OUTPUT / "controlled-comparison.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n", "utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A zero-shot ranker from parts this package already has, scored once.

The supervision ablation showed that essentially the whole of the local heads'
position in the head-to-head is bought by training on 148 sibling ProteinGym
assays: supervision is worth +0.1381 where the margin over the best published
scorer is +0.0064. The engineered feature set is weak without weights - below
+0.37 unsupervised - while every published scorer in that table reaches its score
with no labels at all.

Those scorers are all some blend of a language model's likelihood and an
alignment-derived conservation signal. This package owns both halves already, so
this builds that blend and enters it in the same comparison on equal terms.

**The rule is fixed here, before any evaluation, and is not tuned.**

``plm``
    the ESM-2 650M wild-type marginal, summed over a variant's substitutions:
    log p(mutant) - log p(wild type). Verified in 0.25.5 to reproduce the
    original trial on all 38 assays.
``msa``
    ``sum_log_odds_alt_vs_wt`` from the weighted-MSA profile. Chosen because it
    is the direct alignment counterpart of the PLM quantity - the same log-odds
    of alternate against wild type, read from homologues instead of a model -
    and not because of how it scores.
``blend``
    rank-normalise each within an assay, average them with equal weight. Where a
    profile does not apply to a row, the PLM component stands alone.

Nothing above was selected on the held assays, no weighting was searched, and the
script is run once. Trying five blends and reporting the best would be
supervision with a worse audit trail.

Run with::

    PYTHONPATH=src;scripts python scripts/zero_shot_blend_0_25.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_audit.plate_policy import spearman
from esm2_assets import require_features


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
HEAD_TO_HEAD = ROOT / "validation" / "head-to-head-0.25" / "head-to-head.json"
OUTPUT = ROOT / "validation" / "zero-shot-blend-0.25"
# Indices into the evolution feature block, by name, from the shipped model's
# evolution_feature_names.
APPLICABLE = 0
SUM_LOG_ODDS = 4
PLM_SCORE = 0


def log(message: str) -> None:
    print(message, flush=True)


def _rank_normalise(values: list[float]) -> list[float]:
    """To [0, 1] with ties averaged; the only per-assay normalisation used."""

    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    span = max(len(values) - 1, 1)
    return [rank / span for rank in ranks]


def main() -> int:
    features = require_features("test") / "esm2_features_test.npy"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    evolution = cache["evolution_test"]
    targets, assays = cache["target_test"], cache["assay_test"]
    plm = np.load(features)[:, PLM_SCORE]
    if len(plm) != len(targets):
        raise SystemExit("the ESM-2 feature file is not aligned to the cached test rows")

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, assay in enumerate(assays):
        grouped[str(assay)].append(index)
    log(f"{len(grouped)} held assays, {len(targets):,} variants")

    per_assay: dict[str, dict[str, float]] = {}
    coverage: list[float] = []
    for assay, rows in sorted(grouped.items()):
        truth = [float(targets[i]) for i in rows]
        plm_values = [float(plm[i]) for i in rows]
        msa_values = [float(evolution[i, SUM_LOG_ODDS]) for i in rows]
        applicable = [bool(evolution[i, APPLICABLE]) for i in rows]
        coverage.append(sum(applicable) / len(rows))
        plm_rank = _rank_normalise(plm_values)
        msa_rank = _rank_normalise(msa_values)
        blend = [
            (plm_rank[i] + msa_rank[i]) / 2.0 if applicable[i] else plm_rank[i]
            for i in range(len(rows))
        ]
        per_assay[assay] = {
            "plm": spearman(plm_values, truth),
            "msa": spearman(msa_values, truth),
            "blend": spearman(blend, truth),
            "profile_coverage": sum(applicable) / len(rows),
            "variants": len(rows),
        }

    means = {
        name: statistics.fmean(entry[name] for entry in per_assay.values())
        for name in ("plm", "msa", "blend")
    }
    medians = {
        name: statistics.median(entry[name] for entry in per_assay.values())
        for name in ("plm", "msa", "blend")
    }
    log("")
    log(f"{'component':10s}{'mean':>10s}{'median':>10s}")
    for name in ("plm", "msa", "blend"):
        log(f"{name:10s}{means[name]:>+10.4f}{medians[name]:>+10.4f}")
    log(f"mean profile coverage: {statistics.fmean(coverage):.1%}")

    placement: dict[str, Any] = {}
    if HEAD_TO_HEAD.is_file():
        table = json.loads(HEAD_TO_HEAD.read_text(encoding="utf-8"))["ranking"]
        published = [e for e in table if not e["is_local"]]
        better = sum(1 for e in published if e["mean_spearman"] > means["blend"])
        placement = {
            "published_scorers": len(published),
            "published_scorers_ahead": better,
            "rank_among_published": better + 1,
            "best_published": published[0]["scorer"],
            "best_published_spearman": published[0]["mean_spearman"],
            "supervised_ensemble_spearman": next(
                e["mean_spearman"] for e in table
                if e["scorer"].startswith("protein-audit v0.23")
            ),
        }
        log("")
        log(f"among {len(published)} zero-shot published scorers, this blend would "
            f"rank {better + 1}")
        log(f"  best published {published[0]['scorer']} "
            f"{published[0]['mean_spearman']:+.4f}")
        log(f"  supervised ensemble {placement['supervised_ensemble_spearman']:+.4f}")

    payload = {
        "schema_version": "protein-audit-zero-shot-blend/1.0",
        "rule": (
            "equal-weight average of within-assay rank normalisations of the ESM-2 "
            "wild-type marginal and the MSA sum_log_odds_alt_vs_wt; the PLM component "
            "alone where no profile applies. Fixed before evaluation, not tuned, run once"
        ),
        "supervision": "none",
        "assays": len(per_assay),
        "variants": int(len(targets)),
        "mean_spearman": means,
        "median_spearman": medians,
        "mean_profile_coverage": statistics.fmean(coverage),
        "placement_among_published_zero_shot": placement,
        "per_assay": per_assay,
    }
    path = OUTPUT / "zero-shot-blend.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

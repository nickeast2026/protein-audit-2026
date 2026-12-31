"""Does FoldIndex discriminate, or is it hydrophobicity the package already has?

The disorder module was implemented because metapredict cannot be installed on
Windows and the alternatives are worse. That made it available. It did not make
it useful, and the PROPKA measurement is the reason to be suspicious: that extra
also measured something real, also looked principled, and ordered fitness no
better than a CA-neighbour count already in the feature set.

FoldIndex has the same shape of risk, more so. It is a linear combination of mean
hydrophobicity and absolute net charge - and `structure:mean_hydrophobicity_delta`
and `structure:mean_charge_delta` are both already computed for every variant. If
the local FoldIndex adds nothing over those, the module is evidence a user can
ask for and nothing the ranking should be told about.

Two features are scored on the 38 held ProteinGym assays:

``local FoldIndex``
    the parent's FoldIndex in a window centred on the mutated position - a
    position-level property, like PROPKA's burial.
``delta FoldIndex``
    the same window in the mutant minus the parent - variant-level, and the one
    the existing hydrophobicity delta is a direct competitor to.

Both are compared paired against the two features already shipped, on identical
rows. Predicting the result before running it: redundant.

Run with::

    PYTHONPATH=src;scripts python scripts/foldindex_discrimination_0_26.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_audit.sequence_disorder import fold_index


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
METADATA = (
    ROOT / "validation" / "expanded-evidence-0.21" / "source" / "DMS_substitutions.csv"
)
OUTPUT = ROOT / "validation" / "foldindex-discrimination-0.26"
MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")
HYDROPHOBICITY = "structure:mean_hydrophobicity_delta"
BURIAL = "structure:max_neighbor_count_10a"
WINDOW = 51
MINIMUM_VARIANTS = 30
DRAWS = 4000
SEED = 20260818


def log(message: str) -> None:
    print(message, flush=True)


def _tied_ranks(values: list[float]) -> list[float]:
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
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    x, y = _tied_ranks(a), _tied_ranks(b)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    nx = sum(v * v for v in dx) ** 0.5
    ny = sum(v * v for v in dy) ** 0.5
    if nx < 1e-12 or ny < 1e-12:
        return None
    return sum(p * q for p, q in zip(dx, dy)) / (nx * ny)


def _paired(a: list[float], b: list[float], generator: random.Random) -> dict[str, Any]:
    differences = [x - y for x, y in zip(a, b, strict=True)]
    count = len(differences)
    means = sorted(
        statistics.fmean(differences[generator.randrange(count)] for _ in range(count))
        for _ in range(DRAWS)
    )
    low, high = means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]
    return {
        "mean_difference": statistics.fmean(differences),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0.0 or high < 0.0,
        "better_on": sum(1 for d in differences if d > 0),
        "of": count,
    }


def _feature_names() -> list[str]:
    from protein_audit.mutation_fitness import MUTATION_FEATURE_NAMES
    from protein_audit.structure_fitness import STRUCTURE_FEATURE_NAMES

    evolution = json.loads(
        gzip.decompress(
            (ROOT / "src" / "protein_audit" / "model_data"
             / "evolution_structure_mutation_fitness_v1.json.gz").read_bytes()
        ).decode()
    )["evolution_feature_names"]
    return (
        [f"msa:{n}" for n in evolution]
        + [f"sequence:{n}" for n in MUTATION_FEATURE_NAMES]
        + [f"structure:{n}" for n in STRUCTURE_FEATURE_NAMES]
    )


def _targets() -> dict[str, str]:
    with METADATA.open(encoding="utf-8-sig", newline="") as handle:
        return {
            row["DMS_id"]: row["target_seq"].strip().upper()
            for row in csv.DictReader(handle)
            if row.get("target_seq")
        }


def main() -> int:
    if not METADATA.is_file():
        raise SystemExit(f"{METADATA} not found; the ProteinGym metadata is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cache = np.load(CACHE, allow_pickle=False)
    target, assays, mutations = (
        cache["target_test"], cache["assay_test"], cache["mutation_test"]
    )
    block = np.concatenate((cache["evolution_test"], cache["combined_test"]), axis=1)
    names = _feature_names()
    hydro_column = names.index(HYDROPHOBICITY)
    burial_column = names.index(BURIAL)

    parents = _targets()
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, assay in enumerate(assays):
        grouped[str(assay)].append(index)
    log(f"{len(grouped)} held assays; {len(parents)} parent sequences available")

    half = WINDOW // 2
    per_assay: list[dict[str, Any]] = []
    for assay, rows in sorted(grouped.items()):
        parent = parents.get(assay)
        if not parent:
            per_assay.append({"assay": assay, "skipped": "no_parent_sequence"})
            continue
        local, delta, hydro, burial, fitness = [], [], [], [], []
        mismatched = 0
        for row in rows:
            label = str(mutations[row])
            if ":" in label:
                continue
            match = MUTATION.match(label)
            if not match:
                continue
            wild, position, mutant = match.group(1), int(match.group(2)), match.group(3)
            if position < 1 or position > len(parent) or parent[position - 1] != wild:
                mismatched += 1
                continue
            start = max(0, position - 1 - half)
            stop = min(len(parent), position - 1 + half + 1)
            parent_window = parent[start:stop]
            offset = position - 1 - start
            mutant_window = (
                parent_window[:offset] + mutant + parent_window[offset + 1:]
            )
            parent_index = fold_index(parent_window)
            local.append(parent_index)
            delta.append(fold_index(mutant_window) - parent_index)
            hydro.append(float(block[row, hydro_column]))
            burial.append(-float(block[row, burial_column]))
            fitness.append(float(target[row]))
        if len(fitness) < MINIMUM_VARIANTS:
            per_assay.append({
                "assay": assay, "skipped": "too_few_usable_variants",
                "variants": len(fitness), "mismatched": mismatched,
            })
            continue
        entry = {
            "assay": assay,
            "variants": len(fitness),
            "mismatched_against_parent": mismatched,
            "local_fold_index": _spearman(local, fitness),
            "delta_fold_index": _spearman(delta, fitness),
            "mean_hydrophobicity_delta": _spearman(hydro, fitness),
            "burial_proxy": _spearman(burial, fitness),
            # Is delta FoldIndex simply the hydrophobicity delta rescaled?
            "delta_vs_hydrophobicity": _spearman(delta, hydro),
        }
        per_assay.append(entry)
        show = lambda v: f"{v:+.3f}" if v is not None else "  n/a"
        log(f"  {assay[:42]:42s} n={entry['variants']:>4} "
            f"local={show(entry['local_fold_index'])} "
            f"delta={show(entry['delta_fold_index'])} "
            f"hydro={show(entry['mean_hydrophobicity_delta'])}")

    scored = [
        e for e in per_assay
        if "skipped" not in e
        and e["delta_fold_index"] is not None
        and e["mean_hydrophobicity_delta"] is not None
        and e["local_fold_index"] is not None
        and e["burial_proxy"] is not None
    ]
    generator = random.Random(SEED)
    delta = [e["delta_fold_index"] for e in scored]
    local = [e["local_fold_index"] for e in scored]
    hydro = [e["mean_hydrophobicity_delta"] for e in scored]
    burial = [e["burial_proxy"] for e in scored]
    against_hydro = _paired(delta, hydro, generator)
    against_burial = _paired(local, burial, generator)
    redundancy = [
        e["delta_vs_hydrophobicity"] for e in scored
        if e["delta_vs_hydrophobicity"] is not None
    ]

    payload = {
        "schema_version": "protein-audit-foldindex-discrimination/1.0",
        "question": (
            "FoldIndex is a linear combination of mean hydrophobicity and absolute "
            "net charge, and this package already computes a hydrophobicity delta "
            "and a charge delta for every variant. This asks whether it adds "
            "anything to the ranking or is only evidence"
        ),
        "window": WINDOW,
        "assays_scored": len(scored),
        "assays_available": len(grouped),
        "mean_spearman": {
            "delta_fold_index": statistics.fmean(delta) if delta else None,
            "local_fold_index": statistics.fmean(local) if local else None,
            "mean_hydrophobicity_delta": statistics.fmean(hydro) if hydro else None,
            "burial_proxy": statistics.fmean(burial) if burial else None,
        },
        "delta_minus_hydrophobicity": against_hydro,
        "local_minus_burial_proxy": against_burial,
        "delta_vs_hydrophobicity_correlation": (
            statistics.fmean(redundancy) if redundancy else None
        ),
        "per_assay": per_assay,
    }
    payload["foldindex_adds_signal"] = bool(
        against_hydro["mean_difference"] > 0
        and against_hydro["distinguishable_from_zero"]
    )
    payload["conclusion"] = (
        f"across {len(scored)} assays, delta FoldIndex orders fitness at "
        f"{statistics.fmean(delta):+.4f} mean Spearman against "
        f"{statistics.fmean(hydro):+.4f} for the hydrophobicity delta already "
        f"shipped, a difference of {against_hydro['mean_difference']:+.4f} "
        f"(95% [{against_hydro['interval_95'][0]:+.4f}, "
        f"{against_hydro['interval_95'][1]:+.4f}]). "
        + (
            "It adds signal the existing feature does not carry."
            if payload["foldindex_adds_signal"] else
            "It adds nothing the existing feature does not already carry, so the "
            "module stays evidence and the ranking is left alone."
        )
    )
    path = OUTPUT / "foldindex-discrimination.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

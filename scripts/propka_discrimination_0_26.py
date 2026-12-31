"""Does pKa evidence discriminate, and does it beat the proxy already computed?

The electrostatics module was added on an argument: burial in this package is a
CA-neighbour-count proxy, `mean_charge_delta` cannot tell a surface aspartate
from a buried one, and PROPKA measures the environment instead. That is a reason
to try it, not evidence that it helps.

This is the test. For each of the 38 held ProteinGym assays, run PROPKA once on
the assay's AlphaFold2 structure, attach the pKa features to every variant whose
mutated position carries a titratable group, and ask whether they order the
measured fitness.

**The control is the point.** `structure:max_neighbor_count_10a` is already in
the shipped feature set and already answers "is this position crowded". If
PROPKA's measured burial ranks variants no better than that proxy, the extra
earns nothing however principled it is. So both are scored on identical rows and
compared paired.

Coverage is a real limit and is reported rather than hidden: pKa exists only at
titratable positions, roughly a third of a protein, so this measures what the
feature can do where it applies rather than across a whole library.

Run with::

    PYTHONPATH=src;scripts python scripts/propka_discrimination_0_26.py
"""

from __future__ import annotations

import gzip
import json
import random
import re
import statistics
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_audit import electrostatics


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
STRUCTURES = ROOT / "validation" / "structure-aware-0.22" / "ProteinGym_AF2_structures.zip"
OUTPUT = ROOT / "validation" / "propka-discrimination-0.26"
MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")
PROXY = "structure:max_neighbor_count_10a"
MINIMUM_VARIANTS = 30
DRAWS = 4000
SEED = 20260818
CHARGED = frozenset("DEKRH")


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


def _effect(selected: list[float], rest: list[float]) -> float | None:
    """Rank-biserial effect of one group against another, -1 to +1.

    Negative means the selected variants are less fit. Reported rather than a
    difference of means because assays differ in scale.
    """

    if len(selected) < 5 or len(rest) < 5:
        return None
    combined = selected + rest
    ranks = _tied_ranks(combined)
    chosen = statistics.fmean(ranks[:len(selected)])
    other = statistics.fmean(ranks[len(selected):])
    return round(2 * (chosen - other) / len(combined), 4)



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


def _structure_index() -> dict[str, str]:
    with zipfile.ZipFile(STRUCTURES) as archive:
        return {
            name.split("/")[-1].rsplit(".", 1)[0]: name
            for name in archive.namelist()
            if name.lower().endswith(".pdb")
        }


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


def main() -> int:
    if not electrostatics.propka_available():
        raise SystemExit(
            "this needs the optional extra: pip install protein-audit[propka]"
        )
    if not STRUCTURES.is_file():
        raise SystemExit(f"{STRUCTURES} not found; the AF2 structure set is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cache = np.load(CACHE, allow_pickle=False)
    target, assays, mutations = (
        cache["target_test"], cache["assay_test"], cache["mutation_test"]
    )
    block = np.concatenate((cache["evolution_test"], cache["combined_test"]), axis=1)
    names = _feature_names()
    proxy_column = names.index(PROXY)

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, assay in enumerate(assays):
        grouped[str(assay)].append(index)

    index = _structure_index()
    log(f"{len(index)} structures available, {len(grouped)} held assays")

    per_assay: list[dict[str, Any]] = []
    started = time.perf_counter()
    with zipfile.ZipFile(STRUCTURES) as archive:
        for assay, rows in sorted(grouped.items()):
            stem = next(
                (s for s in index if assay.startswith(s.split("_")[0]) and s in assay),
                None,
            ) or next((s for s in index if assay.startswith(s)), None)
            if stem is None:
                continue
            text = archive.read(index[stem]).decode("utf-8", errors="ignore")
            context = electrostatics.electrostatic_context(text, [], ph=7.0)
            if context["status"] != "assessed":
                per_assay.append({
                    "assay": assay, "skipped": context["status"],
                })
                continue
            groups = electrostatics._cached_groups(text)
            by_position: dict[int, dict[str, Any]] = {}
            for group in groups:
                current = by_position.get(group["position"])
                if current is None or abs(group["shift"]) > abs(current["shift"]):
                    by_position[group["position"]] = group

            buried, shift, proxy, fitness, introduces_charge = [], [], [], [], []
            raw_buried: list[float] = []
            for row in rows:
                label = str(mutations[row])
                if ":" in label:
                    continue
                match = MUTATION.match(label)
                if not match:
                    continue
                position = int(match.group(2))
                entry = by_position.get(position)
                if entry is None:
                    continue
                buried.append(-entry["buried"])
                raw_buried.append(entry["buried"])
                shift.append(-abs(entry["shift"]))
                proxy.append(-float(block[row, proxy_column]))
                fitness.append(float(target[row]))
                introduces_charge.append(
                    1.0 if match.group(3) in CHARGED and entry["buried"] >= 0.5 else 0.0
                )
            if len(fitness) < MINIMUM_VARIANTS:
                per_assay.append({
                    "assay": assay, "skipped": "too_few_titratable_variants",
                    "variants": len(fitness),
                })
                continue
            entry = {
                "assay": assay,
                "variants": len(fitness),
                "variants_in_assay": len(rows),
                "coverage": round(len(fitness) / len(rows), 4),
                "titratable_positions": len(by_position),
                "propka_buried": _spearman(buried, fitness),
                "propka_absolute_shift": _spearman(shift, fitness),
                "neighbour_count_proxy": _spearman(proxy, fitness),
                "buried_charge_introduced": int(sum(introduces_charge)),
                # Do the three features measure the same thing? A pKa shifts
                # because the group sits in a low-dielectric environment, so
                # shift is largely a restatement of burial, and burial is what
                # the neighbour count already approximates.
                "burial_vs_proxy": _spearman(buried, proxy),
                "burial_vs_shift": _spearman(buried, shift),
                # The one claim PROPKA uniquely supports: introducing a charge
                # at a buried position should be worse than other substitutions
                # at titratable positions in the same assay.
                "buried_charge_effect": _effect(
                    [f for f, c in zip(fitness, introduces_charge) if c],
                    [f for f, c in zip(fitness, introduces_charge) if not c],
                ),
                # The control that decides whether the flag is anything but
                # burial restated. Compare charge-introducing variants against
                # other variants *at equally buried positions*: if the effect
                # survives, the charge matters; if it vanishes, the flag was
                # measuring burial, which the proxy already has.
                "buried_charge_effect_within_buried": _effect(
                    [
                        f for f, c, b in zip(fitness, introduces_charge, raw_buried)
                        if c and b >= 0.5
                    ],
                    [
                        f for f, c, b in zip(fitness, introduces_charge, raw_buried)
                        if not c and b >= 0.5
                    ],
                ),
            }
            per_assay.append(entry)
            # A constant column yields no correlation; report it rather than
            # formatting None into a float and dying two thirds of the way in.
            show = lambda v: f"{v:+.3f}" if v is not None else "  n/a"
            log(f"  {assay[:44]:44s} n={entry['variants']:>4} "
                f"buried={show(entry['propka_buried'])} "
                f"proxy={show(entry['neighbour_count_proxy'])} "
                f"({time.perf_counter() - started:,.0f}s)")

    # Both arms must be defined on an assay for a paired comparison to mean
    # anything, so an assay missing either is excluded from both.
    scored = [
        e for e in per_assay
        if "skipped" not in e
        and e["propka_buried"] is not None
        and e["neighbour_count_proxy"] is not None
    ]
    generator = random.Random(SEED)
    burial = [e["propka_buried"] for e in scored]
    proxy_values = [e["neighbour_count_proxy"] for e in scored]
    shift_values = [
        e["propka_absolute_shift"] for e in scored
        if e["propka_absolute_shift"] is not None
    ]
    comparison = _paired(burial, proxy_values, generator)

    payload = {
        "schema_version": "protein-audit-propka-discrimination/1.0",
        "question": (
            "the electrostatics module was added on an argument. This asks whether "
            "PROPKA's measured burial orders measured fitness better than the "
            "CA-neighbour-count proxy the package already computes"
        ),
        "assays_scored": len(scored),
        "assays_available": len(grouped),
        "mean_coverage_of_assay_variants": (
            round(statistics.fmean(e["coverage"] for e in scored), 4) if scored else None
        ),
        "mean_spearman": {
            "propka_buried": statistics.fmean(burial) if burial else None,
            "propka_absolute_shift": (
                statistics.fmean(shift_values) if shift_values else None
            ),
            "neighbour_count_proxy": (
                statistics.fmean(proxy_values) if proxy_values else None
            ),
        },
        "propka_minus_proxy": comparison,
        "why_the_three_agree": {
            "mean_burial_vs_proxy": None,
            "mean_burial_vs_shift": None,
            "note": (
                "a pKa shifts because the group sits in a low-dielectric "
                "environment, so shift restates burial, and burial is what the "
                "neighbour count already approximates"
            ),
        },
        "buried_charge_effect": {
            "mean_rank_biserial": None,
            "assays_measured": 0,
            "note": (
                "negative means variants introducing a charge at a >50% buried "
                "position are less fit than other substitutions at titratable "
                "positions in the same assay"
            ),
            "within_buried_positions": {
                "mean_rank_biserial": None,
                "assays_measured": 0,
                "note": (
                    "the same comparison restricted to buried positions, so both "
                    "arms are equally buried and only the introduced charge "
                    "differs. This is what separates a new signal from burial "
                    "restated"
                ),
            },
        },
        "coverage_limit": (
            "pKa exists only at titratable positions, so these figures describe "
            "where the feature applies rather than a whole library"
        ),
        "per_assay": per_assay,
    }
    agree = [e for e in scored if e.get("burial_vs_proxy") is not None]
    if agree:
        payload["why_the_three_agree"]["mean_burial_vs_proxy"] = statistics.fmean(
            e["burial_vs_proxy"] for e in agree
        )
    shifted = [e for e in scored if e.get("burial_vs_shift") is not None]
    if shifted:
        payload["why_the_three_agree"]["mean_burial_vs_shift"] = statistics.fmean(
            e["burial_vs_shift"] for e in shifted
        )
    effects = [
        e["buried_charge_effect"] for e in scored
        if e.get("buried_charge_effect") is not None
    ]
    if effects:
        payload["buried_charge_effect"]["mean_rank_biserial"] = statistics.fmean(effects)
        payload["buried_charge_effect"]["assays_measured"] = len(effects)
        payload["buried_charge_effect"]["negative_on"] = sum(1 for e in effects if e < 0)
    within = [
        e["buried_charge_effect_within_buried"] for e in scored
        if e.get("buried_charge_effect_within_buried") is not None
    ]
    if within:
        block = payload["buried_charge_effect"]["within_buried_positions"]
        block["mean_rank_biserial"] = statistics.fmean(within)
        block["assays_measured"] = len(within)
        block["negative_on"] = sum(1 for e in within if e < 0)

    payload["propka_beats_the_proxy"] = bool(
        comparison["mean_difference"] > 0 and comparison["distinguishable_from_zero"]
    )
    payload["conclusion"] = (
        f"across {len(scored)} assays, PROPKA's measured burial orders fitness at "
        f"{statistics.fmean(burial):+.4f} mean Spearman against "
        f"{statistics.fmean(proxy_values):+.4f} for the neighbour-count proxy on "
        f"identical rows, a difference of {comparison['mean_difference']:+.4f} "
        f"(95% [{comparison['interval_95'][0]:+.4f}, "
        f"{comparison['interval_95'][1]:+.4f}]). "
        + (
            "The measured burial is better, so the extra earns its place."
            if payload["propka_beats_the_proxy"] else
            "The difference is not distinguishable from zero, so on this evidence "
            "the proxy already captures what the pKa calculation would add."
        )
    )
    path = OUTPUT / "propka-discrimination.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

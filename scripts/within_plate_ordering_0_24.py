"""Which available signal orders the plate best, using nothing measured?

The signal diagnostic established two things. The plate's outcomes vary as much
as the library's or more, so there is something to rank. And a model refitted on
the plate recovers roughly +0.28 mean Spearman where the shipped selection score
manages about 0.00. That refit needs the plate's own measured outcomes, which do
not exist when the plate is being chosen, so it is not a selection-time fix.

This asks the selection-time question. The shipped score is not merely
uninformative inside the plate, it is *anti*-correlated on three of five
landscapes. There is a standing explanation for that. The order clause is a
lexicographic chain, and by the time it is separating candidates that are all in
the top 96, the primary evidence has saturated and the ordering is being driven
by the tail of the chain - which includes ``protein_sol`` and
``trained_production_rank_score``, both of which were measured in 0.24 as
anti-correlated with activity endpoints and deliberately kept as last-resort
tie-breaks.

If that explanation is right, ordering the plate by the primary evidence alone
should beat the full chain inside the plate while leaving the purchased set
untouched, because which 96 are bought is decided before the tie-breaks matter.

Every candidate ordering below uses only what is known at selection time.

Run with::

    PYTHONPATH=src;scripts python scripts/within_plate_ordering_0_24.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_plate_policies_0_24 import (  # noqa: E402
    DATASETS,
    build_candidates,
    policy_rank_profile_top96,
)

from protein_audit.plate_policy import spearman  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "within-plate-0.24"


def log(message: str) -> None:
    print(message, flush=True)


def _first_present(candidate: Any, names: tuple[str, ...]) -> float | None:
    for name in names:
        value = getattr(candidate, name, None)
        if value is not None:
            return float(value)
    return None


ACTIVITY_HEADS = ("fitness_activity", "fitness_rank", "fitness_binding")


def _orderings(candidate: Any) -> dict[str, float | None]:
    """Candidate within-plate keys, each computable before any assay is run."""

    mutation_count = float(len(candidate.mutations))
    primary = _first_present(candidate, ACTIVITY_HEADS)
    return {
        "blosum62": candidate.blosum,
        "mutation_count_fewest_first": -mutation_count,
        "protein_sol": candidate.protein_sol,
        "primary_fitness_head": primary,
        "primary_then_blosum": (
            None if primary is None else primary + 1e-6 * candidate.blosum
        ),
        "blosum_per_mutation": (
            candidate.blosum / mutation_count if mutation_count else candidate.blosum
        ),
    }


def _interval(scores: list[float], targets: list[float], *, draws: int = 2000):
    generator = random.Random(20260812)
    size = len(targets)
    values: list[float] = []
    for _ in range(draws):
        picks = [generator.randrange(size) for _ in range(size)]
        sampled = [targets[i] for i in picks]
        if len(set(sampled)) < 3:
            continue
        values.append(spearman([scores[i] for i in picks], sampled))
    if not values:
        return None
    values.sort()
    return {
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
    }


def _paired_delta(
    challenger: list[float], shipped: list[float], targets: list[float],
    *, draws: int = 4000,
):
    """Interval on challenger minus shipped, resampling the 96 wells once for both.

    Paired, because both orderings are scored on the same plate. An unpaired
    interval would carry the plate-to-plate variation twice and hide a real
    difference behind it.
    """

    generator = random.Random(20260812)
    size = len(targets)
    values: list[float] = []
    for _ in range(draws):
        picks = [generator.randrange(size) for _ in range(size)]
        sampled = [targets[i] for i in picks]
        if len(set(sampled)) < 3:
            continue
        values.append(
            spearman([challenger[i] for i in picks], sampled)
            - spearman([shipped[i] for i in picks], sampled)
        )
    if not values:
        return None
    values.sort()
    return {
        "delta": statistics.fmean(values),
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    per_dataset: dict[str, Any] = {}
    collected: dict[str, list[float]] = {}
    for name, filename, _ in DATASETS:
        candidates, _ = build_candidates(name, filename)
        selection = policy_rank_profile_top96(candidates, 2024)
        indices = list(selection.indices)
        targets = [candidates[index].target for index in indices]
        entry: dict[str, Any] = {}
        # scores is indexed over the whole library, so take the purchased rows.
        shipped_scores = [selection.scores[index] for index in indices]
        shipped = spearman(shipped_scores, targets)
        entry["shipped_order_clause"] = {
            "spearman": shipped, "interval": _interval(shipped_scores, targets),
        }
        collected.setdefault("shipped_order_clause", []).append(shipped)
        log(f"== {name}")
        log(f"   {'shipped_order_clause':28s} {shipped:+.4f}")
        keys = _orderings(candidates[indices[0]])
        for key in keys:
            scores = [_orderings(candidates[index])[key] for index in indices]
            if any(value is None for value in scores):
                entry[key] = {"spearman": None, "note": "not available on this landscape"}
                log(f"   {key:28s} unavailable")
                continue
            rho = spearman(scores, targets)
            delta = _paired_delta(scores, shipped_scores, targets)
            entry[key] = {
                "spearman": rho,
                "interval": _interval(scores, targets),
                "paired_delta_against_shipped": delta,
            }
            collected.setdefault(key, []).append(rho)
            beats = delta is not None and delta["p2_5"] > 0
            collected.setdefault(f"__beats__{key}", []).append(1.0 if beats else 0.0)
            log(f"   {key:28s} {rho:+.4f}"
                + (f"  vs shipped {delta['delta']:+.4f} "
                   f"[{delta['p2_5']:+.4f}, {delta['p97_5']:+.4f}]"
                   + ("  BEATS" if beats else "") if delta else ""))
        per_dataset[name] = entry

    summary = {
        key: {
            "landscapes": len(values),
            "mean_spearman": statistics.fmean(values),
            "positive_on": sum(1 for value in values if value > 0),
        }
        for key, values in collected.items()
        if not key.startswith("__beats__") and all(value is not None for value in values)
    }
    for key in list(summary):
        beats = collected.get(f"__beats__{key}")
        if beats is not None:
            summary[key]["beats_shipped_with_interval_clear_of_zero_on"] = int(sum(beats))
    log("")
    log(f"{'ordering':28s}{'mean':>9s}{'positive on':>13s}")
    for key, entry in sorted(summary.items(), key=lambda item: -item[1]["mean_spearman"]):
        beats = entry.get("beats_shipped_with_interval_clear_of_zero_on")
        log(f"{key:28s}{entry['mean_spearman']:+9.4f}"
            f"{entry['positive_on']:>9d}/{entry['landscapes']}"
            + (f"   beats shipped on {beats}/{entry['landscapes']}" if beats is not None else ""))

    payload = {
        "schema_version": "protein-audit-within-plate-ordering/1.0",
        "question": (
            "Which ordering of the purchased 96 correlates best with the measured "
            "outcome, using only information available before any assay is run? The "
            "purchased set is identical in every row; only the order differs."
        ),
        "datasets": per_dataset,
        "summary": summary,
    }
    path = OUTPUT / "within-plate-ordering.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

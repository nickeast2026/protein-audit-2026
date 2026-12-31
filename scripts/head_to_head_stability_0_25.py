"""Is the top of the head-to-head table real, or is it a coin flip?

Completing the score archive moved the local heads from 4th and 11th of 97 to
1st and 6th. A correction that flatters the thing being corrected deserves more
scepticism than one that does not, and the margin at the top is thin: +0.5423
against VenusREM's +0.5359, a gap of 0.0064 across 38 assays.

This asks two questions the ranking table cannot answer on its own.

**How stable is the rank?** Resampling the 38 assays with replacement and
re-ranking every scorer gives the distribution of places each one occupies. A
scorer that holds first place in 12% of resamples is not "the best"; it is one of
several indistinguishable at the top.

**How large is the margin over the nearest published scorer?** Paired across
assays, because every scorer is measured on the same ones.

The supervision asymmetry is not addressed here and cannot be: the local heads
are trained on other ProteinGym assays and the published scorers are zero-shot.
That favours the local heads, it is stated wherever the ranking appears, and no
amount of resampling changes it.

Run with::

    PYTHONPATH=src;scripts python scripts/head_to_head_stability_0_25.py
"""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "validation" / "head-to-head-0.25" / "head-to-head.json"
DETAIL = ROOT / "validation" / "head-to-head-0.25" / "per-assay.json"
OUTPUT = ROOT / "validation" / "head-to-head-0.25"
DRAWS = 4000
SEED = 20260813
LOCAL_PREFIX = "protein-audit"


def log(message: str) -> None:
    print(message, flush=True)


def main() -> int:
    if not DETAIL.is_file():
        raise SystemExit(
            f"{DETAIL} not found; head_to_head_0_25.py must record per-assay values"
        )
    per_assay: dict[str, dict[str, float]] = json.loads(
        DETAIL.read_text(encoding="utf-8")
    )["per_assay"]
    assays = sorted({assay for values in per_assay.values() for assay in values})
    scorers = sorted(per_assay)
    full = {
        scorer: statistics.fmean(per_assay[scorer][a] for a in assays)
        for scorer in scorers
        if all(a in per_assay[scorer] for a in assays)
    }
    log(f"{len(full)} scorers with complete coverage of {len(assays)} assays")
    ordered = sorted(full, key=lambda s: -full[s])
    locals_ = [s for s in ordered if s.startswith(LOCAL_PREFIX)]
    log(f"point ranking: " + ", ".join(
        f"{s} #{ordered.index(s) + 1}" for s in locals_
    ))

    generator = random.Random(SEED)
    places: dict[str, Counter] = {scorer: Counter() for scorer in full}
    for _ in range(DRAWS):
        picks = [generator.randrange(len(assays)) for _ in range(len(assays))]
        sampled = {
            scorer: statistics.fmean(per_assay[scorer][assays[i]] for i in picks)
            for scorer in full
        }
        for place, scorer in enumerate(
            sorted(sampled, key=lambda s: -sampled[s]), start=1
        ):
            places[scorer][place] += 1

    def summary(scorer: str) -> dict[str, Any]:
        counter = places[scorer]
        spread = sorted(counter.elements())
        return {
            "scorer": scorer,
            "point_rank": ordered.index(scorer) + 1,
            "mean_spearman": full[scorer],
            "share_of_resamples_at_rank_1": counter[1] / DRAWS,
            "rank_central_90pct": [
                spread[int(0.05 * (len(spread) - 1))],
                spread[int(0.95 * (len(spread) - 1))],
            ],
            "median_rank": statistics.median(spread),
        }

    top = ordered[0]
    best_published = next(s for s in ordered if not s.startswith(LOCAL_PREFIX))
    paired = [
        per_assay[top][a] - per_assay[best_published][a] for a in assays
    ]
    differences: list[float] = []
    for _ in range(DRAWS):
        picks = [generator.randrange(len(paired)) for _ in range(len(paired))]
        differences.append(statistics.fmean(paired[i] for i in picks))
    differences.sort()
    margin = {
        "top_scorer": top,
        "best_published_scorer": best_published,
        "mean_difference": statistics.fmean(paired),
        "interval_95": [
            differences[int(0.025 * (len(differences) - 1))],
            differences[int(0.975 * (len(differences) - 1))],
        ],
        "assays_where_top_wins": sum(1 for value in paired if value > 0),
        "of_assays": len(paired),
    }
    margin["distinguishable_from_zero"] = margin["interval_95"][0] > 0

    # The same question under the median. A mean of 38 per-assay Spearmans is one
    # summary and the median is another, and 83 of 97 scorers change rank between
    # them, so a stability result computed only on the mean tests only half the
    # claim. The median of paired differences is not the difference of medians, so
    # this resamples the assays and recomputes both medians rather than reusing
    # `paired` above.
    full_median = {
        scorer: statistics.median(per_assay[scorer][a] for a in assays)
        for scorer in full
    }
    ordered_median = sorted(full_median, key=lambda s: -full_median[s])
    top_median = ordered_median[0]
    best_published_median = next(
        s for s in ordered_median if not s.startswith(LOCAL_PREFIX)
    )
    median_places: dict[str, Counter] = {scorer: Counter() for scorer in full}
    median_differences: list[float] = []
    wins_median = 0
    for _ in range(DRAWS):
        picks = [generator.randrange(len(assays)) for _ in range(len(assays))]
        sampled = {
            scorer: statistics.median(per_assay[scorer][assays[i]] for i in picks)
            for scorer in full
        }
        for place, scorer in enumerate(
            sorted(sampled, key=lambda s: -sampled[s]), start=1
        ):
            median_places[scorer][place] += 1
        difference = sampled[top_median] - sampled[best_published_median]
        median_differences.append(difference)
        wins_median += 1 if difference > 0 else 0
    median_differences.sort()
    median_margin = {
        "top_scorer": top_median,
        "best_published_scorer": best_published_median,
        "median_difference": full_median[top_median] - full_median[best_published_median],
        "interval_95": [
            median_differences[int(0.025 * (len(median_differences) - 1))],
            median_differences[int(0.975 * (len(median_differences) - 1))],
        ],
        "resamples_where_top_leads": wins_median,
        "of_resamples": DRAWS,
    }
    median_margin["distinguishable_from_zero"] = median_margin["interval_95"][0] > 0

    def median_summary(scorer: str) -> dict[str, Any]:
        counter = median_places[scorer]
        spread = sorted(counter.elements())
        return {
            "scorer": scorer,
            "point_rank": ordered_median.index(scorer) + 1,
            "median_spearman": full_median[scorer],
            "share_of_resamples_at_rank_1": counter[1] / DRAWS,
            "rank_central_90pct": [
                spread[int(0.05 * (len(spread) - 1))],
                spread[int(0.95 * (len(spread) - 1))],
            ],
            "median_resampled_rank": statistics.median(spread),
        }

    watched = list(dict.fromkeys(locals_ + ordered[:6]))
    payload = {
        "schema_version": "protein-audit-head-to-head-stability/1.0",
        "question": (
            "completing the archive moved the local heads up the table; this asks "
            "whether the resulting places are stable under resampling the assays"
        ),
        "assays": len(assays),
        "scorers": len(full),
        "draws": DRAWS,
        "top_of_table_margin": margin,
        "top_of_table_margin_by_median": median_margin,
        "rank_stability": [summary(scorer) for scorer in watched],
        "rank_stability_by_median": [median_summary(scorer) for scorer in watched],
        "summaries_disagree": (
            "the mean and the median rank these scorers differently; both are "
            "resampled here so a claim can say which summary it rests on"
        ),
        "supervision_caveat": (
            "the local heads are trained on other ProteinGym assays and the published "
            "scorers are zero-shot; resampling does not address that and it favours "
            "the local heads"
        ),
    }
    path = OUTPUT / "rank-stability.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")

    log("")
    log(f"{'scorer':44s}{'rank':>6s}{'P(rank 1)':>11s}{'90% rank range':>17s}")
    for entry in payload["rank_stability"]:
        low, high = entry["rank_central_90pct"]
        log(f"{entry['scorer'][:44]:44s}{entry['point_rank']:>6d}"
            f"{entry['share_of_resamples_at_rank_1']:>11.1%}{f'{low}-{high}':>17s}")
    log("")
    log(f"{top} minus {best_published}: {margin['mean_difference']:+.4f} "
        f"95% [{margin['interval_95'][0]:+.4f}, {margin['interval_95'][1]:+.4f}]"
        + ("  distinguishable from zero" if margin["distinguishable_from_zero"]
           else "  NOT distinguishable from zero"))
    log(f"wins on {margin['assays_where_top_wins']} of {margin['of_assays']} assays")

    log("")
    log("the same, ranked by the median per-assay Spearman instead of the mean:")
    log(f"{'scorer':44s}{'rank':>6s}{'P(rank 1)':>11s}{'90% rank range':>17s}")
    for entry in payload["rank_stability_by_median"]:
        low, high = entry["rank_central_90pct"]
        log(f"{entry['scorer'][:44]:44s}{entry['point_rank']:>6d}"
            f"{entry['share_of_resamples_at_rank_1']:>11.1%}{f'{low}-{high}':>17s}")
    log("")
    log(f"{median_margin['top_scorer']} minus {median_margin['best_published_scorer']}: "
        f"{median_margin['median_difference']:+.4f} 95% "
        f"[{median_margin['interval_95'][0]:+.4f}, "
        f"{median_margin['interval_95'][1]:+.4f}]"
        + ("  distinguishable from zero"
           if median_margin["distinguishable_from_zero"]
           else "  NOT distinguishable from zero"))
    log(f"leads in {median_margin['resamples_where_top_leads']:,} of "
        f"{median_margin['of_resamples']:,} resamples")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

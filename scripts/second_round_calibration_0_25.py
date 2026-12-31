"""Can the calibration gap be corrected, or is the estimate simply uninformative?

Second-round ordering reports a nested cross-validated Spearman that overstates
what the ordering achieves by a median of 0.175. Three attempts have narrowed
that - rank-ordered folds, honest fold sizing, an effect floor, and leading with
the interval's lower bound - and none has closed it.

The obvious next move is to correct the number: fit achieved against claimed and
publish the corrected value. Before doing that it is worth asking whether the
claim carries any signal to correct. On the 40 orderings of the 38-assay base,
the correlation between claimed and achieved is **-0.143**. The estimate is not
merely biased; it is close to uninformative about the outcome, and rescaling
something uninformative produces a more confident-looking version of nothing.

This tests that properly. Four predictors of what an ordering will achieve are
compared under leave-one-assay-out validation, so a predictor is never scored on
an assay that helped build it:

``claimed``
    the nested cross-validated Spearman, as reported today.
``lower_bound``
    the interval's lower bound, which the payload currently leads with.
``linear``
    achieved recalibrated against claimed, fitted on the other assays.
``constant``
    the mean achieved of the other assays, ignoring the campaign entirely.

If the constant wins, the per-campaign estimate should stop being presented as a
forecast, because a number that cannot beat "ignore the input" is not one.

Run with::

    PYTHONPATH=src;scripts python scripts/second_round_calibration_0_25.py
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).parents[1]
EVIDENCE = ROOT / "validation" / "second-round-0.25" / "second-round-evidence.json"
FULL_CORPUS = ROOT / "validation" / "second-round-0.25" / "second-round-full-corpus.json"
OUTPUT = ROOT / "validation" / "second-round-0.25"


def log(message: str) -> None:
    print(message, flush=True)


def _fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least squares, falling back to the mean when x does not vary."""

    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator < 1e-12:
        return mean_y, 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
    return mean_y - slope * mean_x, slope


def _interval(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    return (
        ordered[int(0.1 * (len(ordered) - 1))],
        ordered[int(0.9 * (len(ordered) - 1))],
    )


def main() -> int:
    # The 214-assay base when it exists: the 40-ordering conclusion deserves
    # re-testing on a base an order of magnitude larger before it is relied on.
    source = FULL_CORPUS if FULL_CORPUS.is_file() else EVIDENCE
    log(f"base: {source.name}")
    evidence = json.loads(source.read_text(encoding="utf-8"))
    cases = [
        case for case in evidence["all_cases"]
        if case["status"] in {"ordered", "unvalidated"}
    ]
    assays = sorted({case["assay"] for case in cases})
    log(f"{len(cases)} orderings across {len(assays)} assays")

    # The full-corpus base records the claim but not the interval, so the
    # lower-bound predictor is scored only where it exists rather than forcing a
    # 75-minute re-run to compare a predictor already shown to lose.
    has_lower = all("lower_bound" in case for case in cases)
    names = ["claimed", "linear", "constant"] + (["lower_bound"] if has_lower else [])
    if not has_lower:
        log("  lower_bound is not recorded in this base; comparing the other three")
    predictions: dict[str, list[float]] = {name: [] for name in names}
    truth: list[float] = []
    for assay in assays:
        held = [case for case in cases if case["assay"] == assay]
        rest = [case for case in cases if case["assay"] != assay]
        if len(rest) < 5:
            continue
        intercept, slope = _fit_line(
            [case["claimed"] for case in rest], [case["achieved"] for case in rest]
        )
        constant = statistics.fmean(case["achieved"] for case in rest)
        for case in held:
            truth.append(case["achieved"])
            predictions["claimed"].append(case["claimed"])
            if has_lower:
                predictions["lower_bound"].append(case["lower_bound"])
            predictions["linear"].append(intercept + slope * case["claimed"])
            predictions["constant"].append(constant)

    def error(name: str) -> dict[str, float]:
        values = predictions[name]
        residuals = [p - t for p, t in zip(values, truth, strict=True)]
        return {
            "mean_absolute_error": statistics.fmean(abs(r) for r in residuals),
            "root_mean_square_error": math.sqrt(
                statistics.fmean(r * r for r in residuals)
            ),
            "median_signed_error": statistics.median(residuals),
        }

    def paired_advantage(better: str, worse: str, draws: int = 4000) -> dict[str, float]:
        """Interval on the MAE difference, resampling the scored orderings.

        An 0.01 gap in mean absolute error on 478 points is small enough that it
        could be sampling noise, and shipping a correction on the strength of a
        margin that is not real would be the same mistake as the one this whole
        analysis exists to avoid.
        """

        import random as _random

        generator = _random.Random(20260813)
        left = [abs(p - t) for p, t in zip(predictions[better], truth, strict=True)]
        right = [abs(p - t) for p, t in zip(predictions[worse], truth, strict=True)]
        size = len(truth)
        values: list[float] = []
        for _ in range(draws):
            picks = [generator.randrange(size) for _ in range(size)]
            values.append(
                statistics.fmean(right[i] for i in picks)
                - statistics.fmean(left[i] for i in picks)
            )
        values.sort()
        return {
            "mean_advantage": statistics.fmean(values),
            "p2_5": values[int(0.025 * (len(values) - 1))],
            "p97_5": values[int(0.975 * (len(values) - 1))],
        }

    scores = {name: error(name) for name in predictions}
    ranked = sorted(scores.items(), key=lambda item: item[1]["mean_absolute_error"])
    best = ranked[0][0]

    log("")
    log(f"{'predictor':14s}{'MAE':>9s}{'RMSE':>9s}{'median signed':>16s}")
    for name, entry in ranked:
        log(f"{name:14s}{entry['mean_absolute_error']:>9.4f}"
            f"{entry['root_mean_square_error']:>9.4f}"
            f"{entry['median_signed_error']:>+16.4f}")

    achieved = [case["achieved"] for case in cases]
    low, high = _interval(achieved)
    payload: dict[str, Any] = {
        "schema_version": "protein-audit-second-round-calibration/1.0",
        "question": (
            "can the reported estimate be corrected into a forecast, or does it carry "
            "too little signal about the outcome to be worth correcting"
        ),
        "validation": f"leave-one-assay-out over {len(assays)} assays",
        "orderings": len(cases),
        "assays": len(assays),
        "predictors": scores,
        "best_predictor": best,
        "per_campaign_estimate_beats_a_constant": best not in {"constant"},
        "empirical_outcome": {
            "median_achieved": statistics.median(achieved),
            "mean_achieved": statistics.fmean(achieved),
            "central_80pct": [low, high],
            "minimum": min(achieved),
            "positive": sum(1 for value in achieved if value > 0),
            "of": len(achieved),
        },
    }
    advantage = paired_advantage(best, "constant") if best != "constant" else None
    if advantage is not None:
        payload["advantage_over_a_constant"] = advantage
        payload["advantage_distinguishable_from_zero"] = advantage["p2_5"] > 0
        log("")
        log(f"{best} over constant: MAE advantage "
            f"{advantage['mean_advantage']:+.4f} "
            f"95% [{advantage['p2_5']:+.4f}, {advantage['p97_5']:+.4f}]"
            + ("  real" if advantage["p2_5"] > 0 else "  NOT distinguishable from zero"))
    payload["conclusion"] = (
        f"the best out-of-assay predictor is '{best}'. "
        + (
            "The per-campaign estimate carries no usable signal about the outcome: a "
            "constant fitted on other assays predicts better than the campaign's own "
            "cross-validated number. Correcting the estimate would produce a more "
            "confident-looking version of nothing, so the honest fix is to stop "
            "presenting it as a forecast and report the empirical distribution instead."
            if best == "constant" else
            (
                "The per-campaign estimate carries usable signal and the recalibration "
                "beats a constant by a margin that survives resampling, so it is worth "
                "shipping."
                if advantage and advantage["p2_5"] > 0 else
                "The recalibration edges a constant on the point estimate, but the "
                "margin does not survive resampling, so neither is a forecast and the "
                "empirical distribution remains what should be reported."
            )
        )
    )
    payload["base"] = source.name
    path = OUTPUT / (
        "calibration-analysis-full-corpus.json" if source is FULL_CORPUS
        else "calibration-analysis.json"
    )
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log("")
    log(f"empirical outcome when an ordering is produced: median "
        f"{statistics.median(achieved):+.4f}, central 80% [{low:+.4f}, {high:+.4f}], "
        f"minimum {min(achieved):+.4f}, positive on "
        f"{payload['empirical_outcome']['positive']}/{len(achieved)}")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

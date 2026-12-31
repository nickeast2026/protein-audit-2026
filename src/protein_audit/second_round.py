"""Order the unassayed remainder of a campaign from wells you have already run.

The first plate is a set, not a ranking. Measured across five public landscapes
in ``validation/within-plate-0.24``, the order inside the purchased 96 correlates
+0.015 with the outcome, and nothing computable before an assay improves on that
reliably. That limit is real and this module does not lift it.

What it does instead is use the thing the first plate did not have: outcomes. A
ridge fitted on the wells you measured, applied to the candidates you did not,
reached +0.282 mean out-of-fold Spearman on the same landscapes where the
selection-time ordering managed -0.010. The signal was always in the features;
it needed a landscape to be fitted to.

Two properties matter more than the ordering itself.

**It validates itself on your data.** The model is scored by nested
cross-validation inside your measured wells, with the penalty chosen on inner
folds only, so the reported number is not the number that chose the model. A
bootstrap interval accompanies it.

That estimate gates the ordering. On its own scale it does not forecast it, and
the module reports both a recalibration of it and the distribution of what such
orderings actually achieve.

The history is worth keeping because it is a lesson about evidence bases. On 38
assays and 40 orderings, the estimate overstated the outcome by a median of
0.175; three rounds of correction narrowed that without closing it; and a
leave-one-assay-out comparison then showed why - a constant beat the estimate,
so it appeared to carry no signal at all and rescaling it would have dressed up
noise.

At 478 orderings across 214 assays that reverses. The recalibration reaches
0.1531 mean absolute error against a constant's 0.1626, an advantage of +0.0094
whose 95% interval clears zero. The signal was there; 40 points could not see it.
``RECALIBRATION`` ships it, with a slope near 0.5 - the shrinkage the earlier
rounds kept trying to apply by hand - and a residual spread wide enough that the
interval matters more than the point.

On that base every ordering the module produced was positive, 40 of 40, worst
+0.021. The single harmful ordering that dominated the earlier five-landscape
record does not recur at scale. It is worth knowing why the earlier record said
otherwise: with five landscapes, one bad case in five looks like a characteristic
failure and is indistinguishable from a tail.

**It abstains, and it separates two reasons for doubt.** A fit that learns
nothing from the assayed wells produces no ordering at all. A fit that clearly
learns something, but cannot be shown to transfer to the candidates being
ordered, produces an ordering marked ``unvalidated`` rather than nothing.

Both bands earn their place on the 38-assay base: 33 certified orderings and 7
unvalidated ones, every one of the 40 positive. Refusing the uncertifiable band
outright is right if the ordering decides what to discard, and wrong if it
decides what to assay first, where a bad ordering costs some early wells rather
than a candidate. The caller is told which situation they are in and chooses.

It declines on 416 of those 456 cases, and that is the feature working rather
than failing.

Runtime is stdlib only: the ridge is normal equations with Gaussian elimination.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from typing import Any


SCHEMA = "protein-audit-second-round-order/1.0"
MINIMUM_MEASURED_WELLS = 24
MINIMUM_DISTINCT_OUTCOMES = 8
OUTER_FOLDS = 8
INNER_FOLDS = 4
PENALTIES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
BOOTSTRAP_DRAWS = 2000
SEED = 20260813

# What orderings that cleared this gate actually achieved, over the 478 produced
# across 214 ProteinGym assays in validation/second-round-0.25. This supersedes a
# 40-ordering, 38-assay base whose figures it corrects in two ways: that base
# reported 40 of 40 positive, which was a rate estimated from too few samples -
# at 478 orderings, 3 are negative and the worst is -0.27.
EMPIRICAL_OUTCOME = {
    "median_spearman": 0.5597,
    "central_80pct": [0.2539, 0.7668],
    "minimum_observed": -0.2748,
    "positive": 475,
    "orderings": 478,
    "assays_contributing": 105,
    "assays": 214,
    "basis": "validation/second-round-0.25/second-round-full-corpus.json",
    "note": (
        "the distribution of what orderings from this gate achieved across 214 public "
        "assays; a prior about the method rather than a forecast for this campaign. "
        "99.4% were positive, which is a rate rather than a guarantee: 3 of 478 were "
        "not, the worst at -0.27"
    ),
}

# Recalibration of the cross-validated estimate onto the outcome, fitted on all
# 478 orderings. The 38-assay base could not see this: there, a constant beat the
# estimate and the honest reading was that the estimate carried no signal. At 478
# orderings a leave-one-assay-out comparison reverses that - the recalibration
# reaches 0.1531 mean absolute error against the constant's 0.1626, an advantage
# of +0.0094 with a 95% interval of [+0.0043, +0.0144] that clears zero. The 0.25.6
# record said that if a predictor ever beat the constant out-of-assay the honest
# move was to ship it, so here it is. The slope near 0.5 is the shrinkage the
# earlier work kept trying to apply by hand.
RECALIBRATION = {
    "intercept": 0.230963,
    "slope": 0.498725,
    "fitted_on_orderings": 478,
    "residual_central_80pct": [-0.2696, 0.2110],
    "mean_absolute_error": 0.1531,
    "mean_absolute_error_of_a_constant": 0.1626,
    "advantage_over_a_constant": 0.0094,
    "advantage_interval_95": [0.0043, 0.0144],
    "validation": "leave-one-assay-out across 105 contributing assays",
    "note": (
        "maps the cross-validated estimate onto the outcome scale. It beats ignoring "
        "the estimate by a small but resampling-stable margin, and its residual spread "
        "is wide: read the interval, not the point"
    ),
}


def recalibrated(claimed: float) -> float:
    """The estimate mapped onto the outcome scale, as fitted across 214 assays."""

    return RECALIBRATION["intercept"] + RECALIBRATION["slope"] * float(claimed)
# A feature reproducing the outcome's order this closely on 24+ wells is the
# outcome under another name, not a predictor worth keeping.
OUTCOME_COPY_SPEARMAN = 0.999

# Columns that are identifiers, free text, or derived from measurement. Anything
# already carrying an outcome would let the model predict the endpoint from a
# copy of itself, so the prefixes are excluded rather than the exact names.
EXCLUDED_EXACT = frozenset({
    "sequence_id", "sequence", "description", "well", "plate_number",
    "selection_order", "campaign_rank", "sequence_family_id",
    "family_representative_id", "campaign_source_id", "campaign_backbone_id",
})
EXCLUDED_PREFIXES = ("measured_", "exact_", "accession_")
# Columns naming the position a candidate held in the selection. Never features,
# but the module needs them to tell whether it is interpolating or extrapolating.
RANK_COLUMNS = ("selection_order", "campaign_rank", "rank")
# Above this share of candidates ranked below every measured well, the two
# populations are not exchangeable and interleaved folds estimate the wrong
# quantity. A plate assayed in well order trips it; a random half does not.
EXTRAPOLATION_SHARE = 0.5
# Rank-ordered folds train only on wells ranked above the held block, so a block
# near the top leaves almost no training data. Blocks are only scored once this
# share of the measured wells sits above them.
MINIMUM_TRAINING_SHARE = 0.6
# The interval must clear this, not merely zero. Gating at zero passed a shuffled
# control once in thirty runs and passed a real case whose ordering then achieved
# +0.04, because conditioning on a high estimate from the same wells that produced
# it selects for optimism. plate_policy.estimate_ranking_direction met the same
# problem and answered it the same way: an effect floor, not a significance test.
MINIMUM_SUPPORTED_LOWER_BOUND = 0.25


def _rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    """Tie-aware Spearman, duplicated from plate_policy to keep imports one-way."""

    if len(left) != len(right):
        raise ValueError("spearman inputs must have equal length")
    if len(left) < 3:
        return 0.0
    first, second = _rank(left), _rank(right)
    mean_first, mean_second = statistics.fmean(first), statistics.fmean(second)
    covariance = sum(
        (a - mean_first) * (b - mean_second) for a, b in zip(first, second, strict=True)
    )
    spread_first = math.sqrt(sum((a - mean_first) ** 2 for a in first))
    spread_second = math.sqrt(sum((b - mean_second) ** 2 for b in second))
    if spread_first <= 0.0 or spread_second <= 0.0:
        return 0.0
    return covariance / (spread_first * spread_second)


def _numeric(raw: Any) -> float | None:
    text = str(raw if raw is not None else "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def usable_feature_columns(
    rows: Sequence[Mapping[str, Any]], *, exclude: Sequence[str] = ()
) -> list[str]:
    """Numeric columns that vary, are not identifiers, and are not outcomes.

    Auto-detected rather than hardcoded so a campaign carrying new evidence
    columns benefits from them, and recorded in the report so the choice stays
    auditable.

    ``exclude`` must name the endpoint. Auto-detection will otherwise happily
    pick up a column holding the outcome itself when the caller passes a merged
    table, and a model that predicts the endpoint from a copy of the endpoint
    reports a near-perfect cross-validated score. :func:`order_next_round`
    excludes the endpoint by name and screens for copies it was not told about.
    """

    if not rows:
        return []
    banned = set(EXCLUDED_EXACT) | {str(name) for name in exclude}
    columns: list[str] = []
    for name in rows[0]:
        if name in banned or any(name.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        values = [_numeric(row.get(name)) for row in rows]
        present = [value for value in values if value is not None]
        if len(present) < max(3, len(rows) // 10):
            continue
        if len(set(present)) < 2:
            continue
        columns.append(name)
    return columns


def feature_vector(row: Mapping[str, Any], columns: Sequence[str]) -> list[float]:
    """Each column contributes its value and a present/absent indicator.

    A missing head becomes 0.0 with the indicator at 0.0, so the model can tell
    'not measured' from 'measured as zero' instead of conflating them.
    """

    values: list[float] = []
    for name in columns:
        value = _numeric(row.get(name))
        values.append(0.0 if value is None else value)
        values.append(0.0 if value is None else 1.0)
    return values


def fit_ridge(
    matrix: Sequence[Sequence[float]], targets: Sequence[float], penalty: float
) -> dict[str, Any]:
    """Standardised ridge by normal equations. Stdlib only, deterministic."""

    if not matrix or not matrix[0]:
        raise ValueError("ridge needs at least one row and one column")
    width = len(matrix[0])
    columns = list(zip(*matrix))
    means = [statistics.fmean(column) for column in columns]
    spreads = []
    for column in columns:
        deviation = statistics.pstdev(column)
        spreads.append(deviation if deviation > 1e-12 else 1.0)
    scaled = [
        [(row[index] - means[index]) / spreads[index] for index in range(width)]
        for row in matrix
    ]
    centre = statistics.fmean(targets)
    centred = [value - centre for value in targets]
    gram = [[0.0] * width for _ in range(width)]
    moment = [0.0] * width
    for row, target in zip(scaled, centred, strict=True):
        for i in range(width):
            moment[i] += row[i] * target
            row_i = row[i]
            for j in range(width):
                gram[i][j] += row_i * row[j]
    for i in range(width):
        gram[i][i] += penalty
    augmented = [gram[i][:] + [moment[i]] for i in range(width)]
    for column in range(width):
        pivot = max(range(column, width), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            continue
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for other in range(width):
            if other == column:
                continue
            factor = augmented[other][column]
            if factor:
                augmented[other] = [
                    a - factor * b for a, b in zip(augmented[other], augmented[column])
                ]
    return {
        "means": means,
        "spreads": spreads,
        "weights": [augmented[i][width] for i in range(width)],
        "intercept": centre,
        "penalty": penalty,
    }


def apply_ridge(model: Mapping[str, Any], row: Sequence[float]) -> float:
    weights = model["weights"]
    means, spreads = model["means"], model["spreads"]
    return float(model["intercept"]) + sum(
        (row[index] - means[index]) / spreads[index] * weights[index]
        for index in range(len(weights))
    )


def _folds(count: int, folds: int) -> list[list[int]]:
    """Deterministic interleaved folds; no shuffle, so no seed to disagree on.

    Correct when the measured wells and the candidates being ordered are
    exchangeable, which is what happens when the assayed subset was chosen at
    random rather than taken off the top of the plate.
    """

    return [[index for index in range(count) if index % folds == fold] for fold in range(folds)]


def _forward_folds(order: "Sequence[int]", folds: int) -> list[list[int]]:
    """Blocks held out in rank order, training only on better-ranked wells.

    When the assayed wells are the top of the plate and the ones to order are the
    rest, every prediction the model will actually make is an extrapolation down
    the ranking. Interleaved folds never ask for that, so they measure
    interpolation and report a number the ordering will not reach. These folds
    hold out a worse-ranked block and train on everything above it, which is the
    question being asked of the model in use.
    """

    count = len(order)
    size = count // (folds + 1)
    if size < 2:
        return []
    held: list[list[int]] = []
    for fold in range(1, folds + 1):
        start = size * fold
        # The training set is everything ranked above the block. Blocks near the
        # top leave too little of it, and a model fitted on a tenth of the wells
        # fails for want of data rather than because extrapolation is hard. The
        # first draft of this scheme abstained on two orderings that were in fact
        # good, for exactly that reason.
        if start < MINIMUM_TRAINING_SHARE * count:
            continue
        stop = count if fold == folds else size * (fold + 1)
        block = [order[position] for position in range(start, stop)]
        if block:
            held.append(block)
    return held


def detect_rank_column(rows: "Sequence[Mapping[str, Any]]") -> str | None:
    """The column recording where the selection placed each candidate, if any."""

    if not rows:
        return None
    for name in RANK_COLUMNS:
        if name in rows[0] and _numeric(rows[0].get(name)) is not None:
            return name
    return None


def rank_shift(
    measured: "Sequence[Mapping[str, Any]]",
    remaining: "Sequence[Mapping[str, Any]]",
    rank_column: str | None,
) -> dict[str, "Any"]:
    """How far the candidates being ordered sit below the wells that were assayed."""

    if not rank_column or not measured or not remaining:
        return {"rank_column": rank_column, "measurable": False, "share_below": None}
    measured_ranks = [_numeric(row.get(rank_column)) for row in measured]
    remaining_ranks = [_numeric(row.get(rank_column)) for row in remaining]
    if any(value is None for value in measured_ranks + remaining_ranks):
        return {"rank_column": rank_column, "measurable": False, "share_below": None}
    worst_measured = max(measured_ranks)
    share = sum(1 for value in remaining_ranks if value > worst_measured) / len(remaining_ranks)
    return {
        "rank_column": rank_column,
        "measurable": True,
        "share_below": share,
        "extrapolating": share > EXTRAPOLATION_SHARE,
        "note": (
            "the share of candidates to order that rank below every assayed well; "
            "above 0.5 the two populations are not exchangeable, and validation "
            "switches to rank-ordered folds so it measures the extrapolation the "
            "ordering will actually perform"
        ),
    }


def _select_penalty(
    matrix: Sequence[Sequence[float]], targets: Sequence[float],
    order: Sequence[int] | None = None,
) -> float:
    """Inner cross-validation, so the penalty never sees the outer held rows.

    ``order`` switches the inner folds to rank order as well, so the penalty is
    chosen for the extrapolation the model will be asked to perform rather than
    for an interpolation it will not.
    """

    inner = _forward_folds(order, INNER_FOLDS) if order is not None else []
    if not inner:
        inner = _folds(len(targets), INNER_FOLDS)
    best_penalty, best_score = PENALTIES[len(PENALTIES) // 2], -2.0
    for penalty in PENALTIES:
        predictions = [0.0] * len(targets)
        usable = False
        for held in inner:
            kept = [index for index in range(len(targets)) if index not in set(held)]
            if len(kept) < 8 or not held:
                continue
            model = fit_ridge([matrix[i] for i in kept], [targets[i] for i in kept], penalty)
            for index in held:
                predictions[index] = apply_ridge(model, matrix[index])
            usable = True
        if not usable:
            continue
        score = spearman(predictions, targets)
        if score > best_score:
            best_penalty, best_score = penalty, score
    return best_penalty


def nested_cross_validated_scores(
    matrix: Sequence[Sequence[float]], targets: Sequence[float],
    order: Sequence[int] | None = None,
) -> tuple[list[float], list[int]]:
    """Out-of-fold predictions whose penalty was chosen without seeing them.

    Selecting the penalty on the same rows that report the score is how a flat
    result becomes an impressive one, so the selection happens on inner folds of
    the outer training set only.
    """

    predictions = [0.0] * len(targets)
    scored: list[int] = []
    position: dict[int, int] | None = None
    outer: list[list[int]] = []
    if order is not None:
        outer = _forward_folds(order, OUTER_FOLDS)
        if outer:
            position = {index: place for place, index in enumerate(order)}
    if not outer:
        outer = _folds(len(targets), OUTER_FOLDS)
        position = None
    for held in outer:
        if position is not None:
            # Train only on wells ranked above the held block, never below it.
            floor = min(position[index] for index in held)
            kept = [index for index in range(len(targets)) if position[index] < floor]
        else:
            held_set = set(held)
            kept = [index for index in range(len(targets)) if index not in held_set]
        if len(kept) < 12 or not held:
            continue
        inner_matrix = [matrix[i] for i in kept]
        inner_targets = [targets[i] for i in kept]
        inner_order = (
            sorted(range(len(kept)), key=lambda place: position[kept[place]])
            if position is not None else None
        )
        penalty = _select_penalty(inner_matrix, inner_targets, inner_order)
        model = fit_ridge(inner_matrix, inner_targets, penalty)
        for index in held:
            predictions[index] = apply_ridge(model, matrix[index])
            scored.append(index)
    return predictions, scored


def _bootstrap(scores: Sequence[float], targets: Sequence[float]) -> dict[str, float]:
    generator = random.Random(SEED)
    size = len(targets)
    values: list[float] = []
    for _ in range(BOOTSTRAP_DRAWS):
        picks = [generator.randrange(size) for _ in range(size)]
        sampled = [targets[i] for i in picks]
        if len(set(sampled)) < 3:
            continue
        values.append(spearman([scores[i] for i in picks], sampled))
    if not values:
        return {"p2_5": 0.0, "p97_5": 0.0, "draws": 0}
    values.sort()
    return {
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * (len(values) - 1))],
        "draws": len(values),
    }


def order_next_round(
    measured: Sequence[Mapping[str, Any]],
    remaining: Sequence[Mapping[str, Any]],
    *,
    outcomes: Mapping[str, float],
    direction: str = "max",
    identifier_column: str = "sequence_id",
    endpoint_column: str | None = None,
    rank_column: str | None = None,
) -> dict[str, Any]:
    """Rank ``remaining`` using a model fitted on the wells in ``measured``.

    ``outcomes`` maps identifier to the measured endpoint value. ``direction``
    is ``max`` when larger is better and ``min`` when smaller is.
    ``endpoint_column`` names the endpoint where the caller's rows also carry it,
    so it is never used as a feature. ``rank_column`` names the selection order;
    it is auto-detected when absent, and decides whether the validation measures
    interpolation or extrapolation. The result always carries the
    self-validation; it carries an ordering only when that validation supports
    one.
    """

    if direction not in {"max", "min"}:
        raise ValueError("direction must be 'max' or 'min'")
    sign = 1.0 if direction == "max" else -1.0
    fitted_rows = [
        row for row in measured
        if str(row.get(identifier_column, "")) in outcomes
    ]
    targets = [
        sign * float(outcomes[str(row[identifier_column])]) for row in fitted_rows
    ]
    report: dict[str, Any] = {
        "schema_version": SCHEMA,
        "direction": direction,
        "measured_wells": len(fitted_rows),
        "candidates_to_order": len(remaining),
        "minimum_measured_wells": MINIMUM_MEASURED_WELLS,
        "claim_limit": (
            "an ordering learned from this campaign's own measured wells; it does not "
            "transfer to another library, and it is not a probability that any "
            "candidate will succeed"
        ),
        "calibration_note": (
            "read expected_spearman, not validation. The cross-validated figure gates the "
            "ordering and overstates the outcome on its own scale; expected_spearman maps "
            "it across 214 public assays and 478 orderings, beating a constant by +0.0094 "
            "mean absolute error with a 95% interval clear of zero. Read its interval "
            "rather than its point: the residual spread is about 0.48 wide. "
            "expected_outcome gives the unconditional distribution for context - 99.4% of "
            "those 478 orderings were positive, which is a rate and not a guarantee, with "
            "3 negative and the worst at -0.27. Treat the ordering as a prioritisation to "
            "assay first, not as a filter for candidates to discard"
        ),
        "assay_design_note": (
            "prefer wells chosen at random from the plate: they leave the rest "
            "exchangeable with them, and on 38 assays that design produced 28 of the 40 "
            "orderings with better calibration (median gap 0.14 against 0.20). Assaying "
            "the best-ranked wells first makes every prediction an extrapolation below "
            "everything the model saw, so it qualifies far less often - 12 orderings "
            "across six assays - though all 12 were positive. Assay most of the plate "
            "either way: the calibration gap is 0.31 at 24 wells and 0.03 at 72"
        ),
    }
    if len(fitted_rows) < MINIMUM_MEASURED_WELLS:
        report.update({
            "status": "insufficient_measured_wells",
            "ordering": None,
            "reason": (
                f"{len(fitted_rows)} wells carry an outcome; at least "
                f"{MINIMUM_MEASURED_WELLS} are needed before a fit can be checked"
            ),
        })
        return report
    if len(set(targets)) < MINIMUM_DISTINCT_OUTCOMES:
        report.update({
            "status": "outcomes_too_coarse",
            "ordering": None,
            "reason": (
                f"the measured wells take only {len(set(targets))} distinct values; "
                f"at least {MINIMUM_DISTINCT_OUTCOMES} are needed to fit an ordering"
            ),
        })
        return report
    if not remaining:
        report.update({
            "status": "nothing_to_order", "ordering": None,
            "reason": "no unmeasured candidates were supplied",
        })
        return report

    columns = usable_feature_columns(
        fitted_rows, exclude=[endpoint_column] if endpoint_column else []
    )
    # Second line of defence. A merged table can carry the endpoint under a name
    # the caller did not pass, and a feature that reproduces the outcome's order
    # on this many wells is that column rather than an excellent predictor.
    copies = []
    for name in list(columns):
        values = [_numeric(row.get(name)) for row in fitted_rows]
        if any(value is None for value in values):
            continue
        if abs(spearman(values, targets)) > OUTCOME_COPY_SPEARMAN:
            columns.remove(name)
            copies.append(name)
    report["feature_columns"] = columns
    report["columns_dropped_as_outcome_copies"] = copies
    if not columns:
        report.update({
            "status": "no_usable_features", "ordering": None,
            "reason": "no numeric column varies across the measured wells",
        })
        return report
    matrix = [feature_vector(row, columns) for row in fitted_rows]
    resolved_rank = rank_column or detect_rank_column(fitted_rows)
    shift = rank_shift(fitted_rows, remaining, resolved_rank)
    report["rank_shift"] = shift

    # Always measure the fit on exchangeable wells. It answers a different
    # question from transfer -- whether the model learned anything at all -- and
    # it is what separates an ordering worth offering unvalidated from noise.
    interleaved_scores, _ = nested_cross_validated_scores(matrix, targets)
    interleaved = _bootstrap(interleaved_scores, targets)
    report["fit_quality"] = {
        "interleaved_out_of_fold_spearman": spearman(interleaved_scores, targets),
        "interval_95": interleaved,
        "note": (
            "measured on interleaved folds, so it says whether the assayed wells "
            "taught the model anything, not whether that transfers to the "
            "candidates being ordered"
        ),
    }
    # Interleaved folds ask the model to interpolate. When the candidates being
    # ordered nearly all sit below the assayed wells, the model will extrapolate
    # instead, and only rank-ordered folds measure that.
    order = None
    if shift.get("extrapolating"):
        ranks = [_numeric(row.get(resolved_rank)) or 0.0 for row in fitted_rows]
        order = sorted(range(len(fitted_rows)), key=lambda index: ranks[index])
    out_of_fold, scored = nested_cross_validated_scores(matrix, targets, order)
    if scored:
        subset_scores = [out_of_fold[index] for index in scored]
        subset_targets = [targets[index] for index in scored]
    else:
        subset_scores, subset_targets = out_of_fold, list(targets)
    achieved = spearman(subset_scores, subset_targets)
    interval = _bootstrap(subset_scores, subset_targets)
    report["expected_outcome"] = dict(EMPIRICAL_OUTCOME)
    report["expected_spearman"] = {
        "estimate": recalibrated(achieved),
        "central_80pct": [
            recalibrated(achieved) + RECALIBRATION["residual_central_80pct"][0],
            recalibrated(achieved) + RECALIBRATION["residual_central_80pct"][1],
        ],
        "how": dict(RECALIBRATION),
    }
    report["validation"] = {
        # Both of these gate the ordering. Neither forecasts it: leave-one-assay-out
        # over 38 assays, a constant beats them both at predicting the outcome, so
        # presenting either as an expected result would be presenting noise.
        "role": "gate criterion, not a forecast",
        "predicts_the_outcome": False,
        "nested_out_of_fold_spearman": achieved,
        "gate_lower_bound": interval["p2_5"],
        "interval_95": interval,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "fold_scheme": "rank_ordered" if order is not None else "interleaved",
        "scored_wells": len(subset_targets),
        "note": (
            "the penalty is chosen on inner folds of each outer training set, so this "
            "number is not the number that selected the model"
            + (
                "; folds are held out in rank order because the candidates being "
                "ordered sit below the assayed wells, so this measures the "
                "extrapolation the ordering will actually perform"
                if order is not None else
                "; folds are interleaved because the assayed wells and the "
                "candidates being ordered are exchangeable"
            )
        ),
    }
    supported = interval["p2_5"] >= MINIMUM_SUPPORTED_LOWER_BOUND
    fit_is_real = interleaved["p2_5"] >= MINIMUM_SUPPORTED_LOWER_BOUND
    if not supported and not fit_is_real:
        report.update({
            "status": "unsupported",
            "ordering": None,
            "reason": (
                f"cross-validated Spearman on your own measured wells is "
                f"{achieved:+.4f} with a 95% interval of [{interval['p2_5']:+.4f}, "
                f"{interval['p97_5']:+.4f}], and the fit on exchangeable wells reaches "
                f"only [{interleaved['p2_5']:+.4f}, {interleaved['p97_5']:+.4f}]. Both "
                f"lower bounds must reach {MINIMUM_SUPPORTED_LOWER_BOUND:+.2f} before an "
                f"ordering is offered, because an estimate barely clearing zero on this "
                f"few wells is as often noise as signal; these wells do not support "
                f"ordering the remainder"
            ),
        })
        return report

    penalty = _select_penalty(matrix, targets, order)
    model = fit_ridge(matrix, targets, penalty)
    scored = [
        {
            "identifier": str(row.get(identifier_column, "")),
            "score": apply_ridge(model, feature_vector(row, columns)),
        }
        for row in remaining
    ]
    scored.sort(key=lambda item: (-item["score"], item["identifier"]))
    report.update({
        "status": "ordered" if supported else "unvalidated",
        "penalty": penalty,
        "ordering": [
            {"rank": position, "identifier": item["identifier"], "score": item["score"]}
            for position, item in enumerate(scored, start=1)
        ],
    })
    if not supported:
        report["reason"] = (
            f"the assayed wells taught the model something real - the fit reaches "
            f"[{interleaved['p2_5']:+.4f}, {interleaved['p97_5']:+.4f}] on exchangeable "
            f"wells - but it cannot be shown to transfer to the candidates being "
            f"ordered, which reach only [{interval['p2_5']:+.4f}, "
            f"{interval['p97_5']:+.4f}] under rank-ordered folds. The ordering is "
            f"supplied unvalidated. On five public landscapes six such orderings were "
            f"produced: five helped and one was actively wrong while claiming +0.50. "
            f"Use it to decide what to assay first, never what to discard, and prefer "
            f"assaying wells chosen at random so transfer can be checked next time"
        )
    return report

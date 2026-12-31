"""Outcome metrics for a fixed purchase plate, with bootstrap intervals.

A matched random plate is a floor, not a baseline: beating it says the policy is
not noise, which is a much weaker claim than a wet-lab lead needs.  This module
reports enrichment first -- what was actually measured in the wells that were
bought -- and keeps the random comparison as one reference among several.

Every function here is outcome-blind at selection time by construction: it takes
a plate that has already been fixed and joins measured values afterwards.  All
resampling is seeded, so a run is reproducible from its seed alone.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any


PLATE_METRICS_SCHEMA_VERSION = "protein-audit-plate-policy/1.0"
DEFAULT_BOOTSTRAP_ROUNDS = 2000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval around a point estimate."""

    point: float
    low: float
    high: float
    rounds: int
    confidence: float
    reliable: bool = True
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlateMetrics:
    """Everything measured about one fixed plate."""

    policy: str
    plate_size: int
    population_size: int
    population_mean: float
    population_max: float
    hit_threshold: float
    hit_threshold_source: str
    plate_mean: Interval
    plate_max: Interval
    mean_uplift: Interval
    enrichment_ratio: Interval | None
    hit_rate: Interval
    hit_rate_uplift: Interval
    spearman: Interval | None
    selected_indices: tuple[int, ...] = field(repr=False, default=())

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": PLATE_METRICS_SCHEMA_VERSION,
            "policy": self.policy,
            "plate_size": self.plate_size,
            "population_size": self.population_size,
            "population_mean": self.population_mean,
            "population_max": self.population_max,
            "hit_threshold": self.hit_threshold,
            "hit_threshold_source": self.hit_threshold_source,
        }
        for name in (
            "plate_mean", "plate_max", "mean_uplift", "enrichment_ratio",
            "hit_rate", "hit_rate_uplift", "spearman",
        ):
            value = getattr(self, name)
            payload[name] = value.to_dict() if value is not None else None
        return payload


def _ranks(values: Sequence[float]) -> list[float]:
    """Return average ranks, so ties do not distort a rank correlation."""

    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        average = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = average
        position = stop + 1
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Return Spearman rank correlation, or None when it is undefined."""

    if len(left) != len(right):
        raise ValueError("spearman inputs must have equal length")
    if len(left) < 3:
        return None
    left_ranks, right_ranks = _ranks(left), _ranks(right)
    left_mean, right_mean = statistics.fmean(left_ranks), statistics.fmean(right_ranks)
    covariance = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left_ranks, right_ranks, strict=True)
    )
    left_spread = math.sqrt(sum((a - left_mean) ** 2 for a in left_ranks))
    right_spread = math.sqrt(sum((b - right_mean) ** 2 for b in right_ranks))
    if left_spread == 0.0 or right_spread == 0.0:
        return None
    return covariance / (left_spread * right_spread)


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("no values to take a percentile of")
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def quantile_threshold(values: Sequence[float], fraction: float) -> float:
    """Return the value at ``fraction`` of the population, for hit-rate scoring."""

    if not 0.0 <= fraction <= 1.0:
        raise ValueError("quantile fraction must be between zero and one")
    return _percentile(sorted(values), fraction)


def _bootstrap(
    values: Sequence[float],
    statistic,
    *,
    seed: int,
    rounds: int,
    confidence: float,
    reliable: bool = True,
    note: str | None = None,
) -> Interval:
    point = statistic(values)
    rng = random.Random(seed)
    size = len(values)
    draws = sorted(
        statistic([values[rng.randrange(size)] for _ in range(size)]) for _ in range(rounds)
    )
    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=point,
        low=_percentile(draws, tail),
        high=_percentile(draws, 1.0 - tail),
        rounds=rounds,
        confidence=confidence,
        reliable=reliable,
        note=note,
    )


def _paired_bootstrap(
    pairs: Sequence[tuple[float, float]],
    statistic,
    *,
    seed: int,
    rounds: int,
    confidence: float,
) -> Interval:
    """Bootstrap a statistic of paired observations, resampling wells together."""

    point = statistic(pairs)
    rng = random.Random(seed)
    size = len(pairs)
    draws: list[float] = []
    for _ in range(rounds):
        sample = [pairs[rng.randrange(size)] for _ in range(size)]
        value = statistic(sample)
        if value is not None:
            draws.append(value)
    if not draws:
        return Interval(point or 0.0, 0.0, 0.0, rounds, confidence, False, "no resample was defined")
    draws.sort()
    tail = (1.0 - confidence) / 2.0
    return Interval(
        point=point if point is not None else 0.0,
        low=_percentile(draws, tail),
        high=_percentile(draws, 1.0 - tail),
        rounds=rounds,
        confidence=confidence,
    )


def evaluate_plate(
    population: Sequence[float],
    selected_indices: Sequence[int],
    *,
    policy: str,
    scores: Sequence[float] | None = None,
    hit_threshold: float | None = None,
    hit_quantile: float = 0.90,
    seed: int = 0,
    rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
    confidence: float = DEFAULT_CONFIDENCE,
) -> PlateMetrics:
    """Score one already-fixed plate against the measured population.

    ``scores`` are the policy's own ranking scores for every candidate.  They are
    used only for the within-plate Spearman correlation, never for selection.
    """

    if not population:
        raise ValueError("population is empty")
    if not selected_indices:
        raise ValueError("no wells were selected")
    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("selected_indices contains duplicates")
    if any(index < 0 or index >= len(population) for index in selected_indices):
        raise ValueError("selected index is outside the population")
    if scores is not None and len(scores) != len(population):
        raise ValueError("scores must cover the whole population")

    selected = [float(population[index]) for index in selected_indices]
    population_mean = statistics.fmean(population)
    if hit_threshold is None:
        hit_threshold = quantile_threshold(population, hit_quantile)
        threshold_source = f"population {hit_quantile:.0%} quantile"
    else:
        threshold_source = "caller-supplied absolute value"
    population_hit_rate = sum(value >= hit_threshold for value in population) / len(population)

    plate_mean = _bootstrap(
        selected, statistics.fmean, seed=seed, rounds=rounds, confidence=confidence
    )
    plate_max = _bootstrap(
        selected, max, seed=seed + 1, rounds=rounds, confidence=confidence,
        reliable=False,
        note=(
            "a bootstrap interval for an extremum is not trustworthy: resampling with "
            "replacement cannot exceed the observed maximum, so the interval is biased "
            "downward and its upper bound is the point estimate"
        ),
    )
    mean_uplift = Interval(
        point=plate_mean.point - population_mean,
        low=plate_mean.low - population_mean,
        high=plate_mean.high - population_mean,
        rounds=rounds,
        confidence=confidence,
    )
    enrichment_ratio: Interval | None = None
    # A ratio needs a ratio scale. Assay scores that cross zero -- most DMS
    # fitness scales -- produce an arbitrarily large ratio as the denominator
    # approaches zero, so report the uplift in assay units instead.
    if population_mean > 0.0 and min(population) >= 0.0:
        enrichment_ratio = Interval(
            point=plate_mean.point / population_mean,
            low=plate_mean.low / population_mean,
            high=plate_mean.high / population_mean,
            rounds=rounds,
            confidence=confidence,
        )
    hit_rate = _bootstrap(
        [1.0 if value >= hit_threshold else 0.0 for value in selected],
        statistics.fmean, seed=seed + 2, rounds=rounds, confidence=confidence,
    )
    hit_rate_uplift = Interval(
        point=hit_rate.point - population_hit_rate,
        low=hit_rate.low - population_hit_rate,
        high=hit_rate.high - population_hit_rate,
        rounds=rounds,
        confidence=confidence,
    )
    plate_spearman: Interval | None = None
    if scores is not None:
        pairs = [(float(scores[index]), float(population[index])) for index in selected_indices]
        if spearman([a for a, _ in pairs], [b for _, b in pairs]) is not None:
            plate_spearman = _paired_bootstrap(
                pairs,
                lambda sample: spearman([a for a, _ in sample], [b for _, b in sample]),
                seed=seed + 3, rounds=rounds, confidence=confidence,
            )
    return PlateMetrics(
        policy=policy,
        plate_size=len(selected_indices),
        population_size=len(population),
        population_mean=population_mean,
        population_max=max(population),
        hit_threshold=hit_threshold,
        hit_threshold_source=threshold_source,
        plate_mean=plate_mean,
        plate_max=plate_max,
        mean_uplift=mean_uplift,
        enrichment_ratio=enrichment_ratio,
        hit_rate=hit_rate,
        hit_rate_uplift=hit_rate_uplift,
        spearman=plate_spearman,
        selected_indices=tuple(selected_indices),
    )


def matched_random_null(
    population: Sequence[float],
    *,
    plate_size: int,
    hit_threshold: float,
    seed: int = 0,
    rounds: int = 10_000,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Draw matched random plates and summarise the floor they establish."""

    if plate_size < 1:
        raise ValueError("plate_size must be positive")
    rng = random.Random(seed)
    size = min(plate_size, len(population))
    means: list[float] = []
    maxima: list[float] = []
    hit_rates: list[float] = []
    for _ in range(rounds):
        sample = rng.sample(list(population), size)
        means.append(statistics.fmean(sample))
        maxima.append(max(sample))
        hit_rates.append(sum(value >= hit_threshold for value in sample) / size)
    means.sort()
    maxima.sort()
    hit_rates.sort()
    tail = (1.0 - confidence) / 2.0
    return {
        "rounds": rounds,
        "plate_size": size,
        "mean": {
            "point": statistics.fmean(means),
            "low": _percentile(means, tail),
            "high": _percentile(means, 1.0 - tail),
        },
        "max": {
            "point": statistics.fmean(maxima),
            "low": _percentile(maxima, tail),
            "high": _percentile(maxima, 1.0 - tail),
        },
        "hit_rate": {
            "point": statistics.fmean(hit_rates),
            "low": _percentile(hit_rates, tail),
            "high": _percentile(hit_rates, 1.0 - tail),
        },
    }


def empirical_p_value(observed: float, null_values: Sequence[float]) -> float:
    """One-sided empirical p-value with the usual add-one correction."""

    return (1 + sum(value >= observed for value in null_values)) / (len(null_values) + 1)


# Matches the 30-observation floor the same-context outcome calibration already
# uses, so a first plate of 96 wells clears it comfortably.
MINIMUM_DIRECTION_OBSERVATIONS = 30
# Base rates govern this test, not convention. Across 214 ProteinGym assays only
# 7 (3.3%) have conservation pointing the wrong way. A 95% interval excludes zero
# by chance about 2.5% of the time per side, which against a 3.3% base rate would
# make roughly half of all inversion calls false. Requiring a 99% interval *and*
# an effect at least as large as the real inversions observed (-0.17, -0.14)
# keeps a positive call informative.
DIRECTION_CONFIDENCE = 0.99
MINIMUM_DIRECTION_CORRELATION = 0.15


@dataclass(frozen=True)
class RankingDirection:
    """Which way a campaign's conservation signal actually points."""

    status: str
    sign: int
    correlation: float | None
    low: float | None
    high: float | None
    observations: int
    reason: str

    @property
    def resolved(self) -> bool:
        return self.status != "abstained"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_ranking_direction(
    conservation: Sequence[float],
    outcomes: Sequence[float],
    *,
    minimum_observations: int = MINIMUM_DIRECTION_OBSERVATIONS,
    minimum_correlation: float = MINIMUM_DIRECTION_CORRELATION,
    seed: int = 0,
    rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
    confidence: float = DIRECTION_CONFIDENCE,
) -> RankingDirection:
    """Decide from measured wells whether to rank toward or away from the parent.

    Libraries divide into two regimes.  In a damage-tolerance library conservative
    substitutions score better and the shipped ranking is pointed correctly.  In
    an improvement library the winners are the variants that moved away from the
    parent, and every conservation-derived signal is inverted.  Mean mutations per
    sequence does not separate the two, so the regime cannot be read off a FASTA
    -- but a plate of measured wells resolves it directly.

    Abstains unless the bootstrap interval clears zero, because ranking backwards
    on a misread direction is worse than keeping the default.
    """

    if len(conservation) != len(outcomes):
        raise ValueError("conservation and outcome arrays must have equal length")
    observations = len(outcomes)
    if observations < minimum_observations:
        return RankingDirection(
            status="abstained", sign=0, correlation=None, low=None, high=None,
            observations=observations,
            reason=(
                f"{observations} measured wells is below the {minimum_observations}-observation "
                "floor for resolving a direction"
            ),
        )
    pairs = [(float(a), float(b)) for a, b in zip(conservation, outcomes, strict=True)]
    point = spearman([a for a, _ in pairs], [b for _, b in pairs])
    if point is None:
        return RankingDirection(
            status="abstained", sign=0, correlation=None, low=None, high=None,
            observations=observations,
            reason="the conservation signal or the outcomes have no spread to correlate",
        )
    interval = _paired_bootstrap(
        pairs,
        lambda sample: spearman([a for a, _ in sample], [b for _, b in sample]),
        seed=seed, rounds=rounds, confidence=confidence,
    )
    # The whole interval must clear the effect-size floor, not merely the point
    # estimate. With 96 wells a point estimate reaches 0.15 by chance often
    # enough to matter; a 99% bound reaching it does not.
    if interval.low >= minimum_correlation:
        return RankingDirection(
            status="conserve", sign=1, correlation=point,
            low=interval.low, high=interval.high, observations=observations,
            reason="conservative candidates measured better; the default ranking direction holds",
        )
    if interval.high <= -minimum_correlation:
        return RankingDirection(
            status="diversify", sign=-1, correlation=point,
            low=interval.low, high=interval.high, observations=observations,
            reason=(
                "candidates further from the parent measured better; this is an improvement "
                "library and conservation-derived ranking is inverted for it"
            ),
        )
    spans_zero = interval.low <= 0.0 <= interval.high
    return RankingDirection(
        status="abstained", sign=0, correlation=point,
        low=interval.low, high=interval.high, observations=observations,
        reason=(
            "the interval spans zero, so the direction is not resolved by these wells and the "
            "default ranking direction is kept"
            if spans_zero else
            f"the interval [{interval.low:+.3f}, {interval.high:+.3f}] does not clear the "
            f"{minimum_correlation:.2f} effect-size floor; real inversions measured around "
            "-0.15 or stronger, and calling a direction on less would be noise given how rare "
            "inversion is"
        ),
    )


# Columns the first-plate ordering reads but which only prepare_first_plate adds.
_FIRST_PLATE_COLUMNS = (
    "first_plate_metadata_score REAL",
    "first_plate_metadata_coverage REAL NOT NULL DEFAULT 0",
    "first_plate_consensus_score REAL",
    "first_plate_mutation_distance INTEGER",
    "first_plate_stratum TEXT",
)

_REQUIRED_DEFAULTS = {
    "description": "",
    "experimental_evidence_status": "none",
    "function_rank": 9,
    "domain_rank": 9,
    "medium_density": 0.0,
    "low_density": 0.0,
    "summary_json": "{}",
}


def rank_profile_order(
    candidates: Sequence[Mapping[str, Any]],
    *,
    profile: str = "first-plate",
    production_context: str = "unspecified",
    first_plate_goal: str = "balanced",
    mutation_direction: str = "conserve",
) -> list[int]:
    """Order candidates with the production ranking clause itself.

    This calls ``campaign._order_clause`` against a real SQLite table with the
    real candidate schema, so the tie-break chain under test is the shipped one
    rather than a Python re-implementation of it.  Plate assembly is a separate
    stage and is not performed here.

    ``candidates`` is a sequence of column/value mappings; every column the
    ranking reads may be left out and will be NULL, exactly as it would be for a
    campaign where that evidence was never produced.
    """

    import sqlite3

    from .campaign import _order_clause, initialize_candidate_table

    if not candidates:
        raise ValueError("no candidates to rank")
    database = sqlite3.connect(":memory:")
    try:
        initialize_candidate_table(database)
        for definition in _FIRST_PLATE_COLUMNS:
            database.execute(f"ALTER TABLE candidates ADD COLUMN {definition}")
        known = {row[1] for row in database.execute("PRAGMA table_info(candidates)")}
        for position, candidate in enumerate(candidates):
            unknown = set(candidate) - known
            if unknown:
                raise ValueError("unknown candidate columns: " + ", ".join(sorted(unknown)))
            sequence = str(candidate.get("sequence", ""))
            row: dict[str, Any] = dict(_REQUIRED_DEFAULTS)
            row.update({
                "sequence_id": str(candidate.get("sequence_id", f"candidate-{position}")),
                "sequence_number": position,
                "sequence": sequence,
                "sequence_sha256": str(position),
                "sequence_length": len(sequence),
            })
            row.update(candidate)
            columns = ", ".join(row)
            placeholders = ", ".join("?" for _ in row)
            database.execute(
                f"INSERT INTO candidates ({columns}) VALUES ({placeholders})",
                list(row.values()),
            )
        clause = _order_clause(
            profile, production_context, first_plate_goal, mutation_direction
        )
        return [
            int(row[0])
            for row in database.execute(
                f"SELECT sequence_number FROM candidates ORDER BY {clause}"
            )
        ]
    finally:
        database.close()

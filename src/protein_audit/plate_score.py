"""A fitted plate score that combines every ranking signal at once.

The SQL ranking clause is lexicographic: the first column that is not NULL and
not tied decides the order, and everything after it is a tie-break.  A candidate
marginally worse on mutation plausibility but far better on every other signal
can never win.  That is also why the correlation between a plate's own rank order
and its measured outcome sits near zero -- a tie-break chain carries no gradient.

This module evaluates a calibrated linear combination instead.  Fitting happens
offline in ``scripts/train_plate_score_0_24.py`` with numpy and scikit-learn; the
result is exported as plain coefficients so scoring here stays stdlib-only, and
the score is a deterministic function of the feature vector.

Features are rank-normalised inside each campaign before combination.  The raw
signals live on incomparable scales -- BLOSUM62 sums are unbounded and negative,
Protein-Sol is a 0-1 score, finding counts are integers -- and a campaign is
ranked only against itself, so within-campaign percentiles are the meaningful
common footing.  A signal a campaign never produced is marked missing and
imputed at the median rather than silently scored as zero.
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PLATE_SCORE_SCHEMA_VERSION = "protein-audit-plate-score/1.0"

# Order is part of the exported contract: coefficients are positional.
FEATURE_NAMES = (
    "blosum",
    "protein_sol",
    "prescreen",
    "production_rank",
    "fitness_rank",
    "fitness_activity",
    "fitness_binding",
    "fitness_expression",
    "fitness_stability",
    "mutation_count",
    "medium_density",
    "low_density",
)
# Signals that may legitimately be absent get an explicit present/absent flag, so
# the fit can learn what an abstaining head is worth instead of guessing.
OPTIONAL_FEATURES = (
    "protein_sol",
    "prescreen",
    "production_rank",
    "fitness_rank",
    "fitness_activity",
    "fitness_binding",
    "fitness_expression",
    "fitness_stability",
)
MISSING_IMPUTED_PERCENTILE = 0.5


@dataclass(frozen=True)
class PlateScoreModel:
    """Exported coefficients for the combined plate score."""

    intercept: float
    coefficients: dict[str, float]
    model_id: str
    training_scope: dict[str, Any]
    validation: dict[str, Any]
    schema_version: str = PLATE_SCORE_SCHEMA_VERSION

    @property
    def feature_order(self) -> tuple[str, ...]:
        return FEATURE_NAMES + tuple(f"{name}__present" for name in OPTIONAL_FEATURES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "feature_order": list(self.feature_order),
            "training_scope": self.training_scope,
            "validation": self.validation,
            "claim_limit": (
                "within-campaign ordering prior fitted on public mutation landscapes; not a "
                "probability of experimental success for any individual candidate"
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PlateScoreModel:
        version = str(payload.get("schema_version"))
        if version != PLATE_SCORE_SCHEMA_VERSION:
            raise ValueError(f"unsupported plate score schema: {version}")
        return cls(
            intercept=float(payload["intercept"]),
            coefficients={str(k): float(v) for k, v in payload["coefficients"].items()},
            model_id=str(payload["model_id"]),
            training_scope=dict(payload.get("training_scope") or {}),
            validation=dict(payload.get("validation") or {}),
        )


def load_plate_score_model(path: str | Path) -> PlateScoreModel:
    """Load an exported model from JSON or gzipped JSON."""

    source = Path(path)
    raw = source.read_bytes()
    if source.suffix == ".gz":
        raw = gzip.decompress(raw)
    return PlateScoreModel.from_dict(json.loads(raw.decode("utf-8")))


def rank_normalize(values: Sequence[float | None]) -> list[float]:
    """Return within-campaign percentiles in [0, 1], averaging ties.

    Missing entries are imputed at the median percentile so an absent signal is
    neutral rather than worst.
    """

    present = [(value, index) for index, value in enumerate(values) if value is not None]
    normalized = [MISSING_IMPUTED_PERCENTILE] * len(values)
    if not present:
        return normalized
    if len(present) == 1:
        normalized[present[0][1]] = MISSING_IMPUTED_PERCENTILE
        return normalized
    present.sort(key=lambda item: (item[0], item[1]))
    denominator = len(present) - 1
    position = 0
    while position < len(present):
        stop = position
        while stop + 1 < len(present) and present[stop + 1][0] == present[position][0]:
            stop += 1
        average = (position + stop) / 2.0 / denominator
        for offset in range(position, stop + 1):
            normalized[present[offset][1]] = average
        position = stop + 1
    return normalized


def build_feature_matrix(
    candidates: Sequence[Mapping[str, Any]]
) -> tuple[list[list[float]], tuple[str, ...]]:
    """Rank-normalise every signal within this campaign and add presence flags."""

    if not candidates:
        raise ValueError("no candidates to score")
    columns: dict[str, list[float]] = {}
    for name in FEATURE_NAMES:
        raw = [
            None if candidate.get(name) is None else float(candidate[name])
            for candidate in candidates
        ]
        columns[name] = rank_normalize(raw)
    for name in OPTIONAL_FEATURES:
        columns[f"{name}__present"] = [
            0.0 if candidate.get(name) is None else 1.0 for candidate in candidates
        ]
    order = FEATURE_NAMES + tuple(f"{name}__present" for name in OPTIONAL_FEATURES)
    matrix = [[columns[name][index] for name in order] for index in range(len(candidates))]
    return matrix, order


def score_candidates(
    candidates: Sequence[Mapping[str, Any]], model: PlateScoreModel
) -> list[float]:
    """Return a calibrated 0-1 score per candidate, higher is better."""

    matrix, order = build_feature_matrix(candidates)
    missing = [name for name in order if name not in model.coefficients]
    if missing:
        raise ValueError("model is missing coefficients for: " + ", ".join(missing))
    weights = [model.coefficients[name] for name in order]
    scores: list[float] = []
    for row in matrix:
        total = model.intercept + sum(w * v for w, v in zip(weights, row, strict=True))
        # Plain logistic; the fit is a logistic regression, so this inverts it.
        scores.append(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, total)))))
    return scores


def rank_by_plate_score(
    candidates: Sequence[Mapping[str, Any]], model: PlateScoreModel
) -> list[int]:
    """Return candidate indices ordered best first, ties broken deterministically."""

    scores = score_candidates(candidates, model)
    return sorted(range(len(candidates)), key=lambda index: (-scores[index], index))

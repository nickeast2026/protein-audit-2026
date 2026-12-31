"""Transparent same-campaign sequence-to-outcome learning for variant libraries.

The model is deliberately narrow: it learns additive and pairwise mutation effects
around a fixed-length campaign consensus.  It is intended for round-two selection
after measuring round one, not for transfer between unrelated proteins or assays.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "protein-audit-campaign-sequence-outcome-model/1.0"
FEATURE_DIMENSION = 8192
MINIMUM_TRAINING_ROWS = 30
MINIMUM_VALIDATION_ROWS = 10
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _open_csv(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _number(value: Any, label: str) -> float:
    try:
        result = float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"non-numeric {label}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"non-finite {label}: {value!r}")
    return result


def _validate_sequence(value: Any, label: str) -> str:
    sequence = "".join(str(value or "").split()).upper()
    invalid = sorted(set(sequence) - CANONICAL)
    if not sequence or invalid:
        detail = ", ".join(invalid) if invalid else "empty sequence"
        raise ValueError(f"invalid {label}: {detail}")
    return sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2.0
        for position in order[index:end]:
            ranks[position] = rank
        index = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None
    x, y = _ranks(left), _ranks(right)
    x_mean, y_mean = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    return numerator / denominator if denominator else None


def _consensus(sequences: Iterable[str], length: int) -> str:
    columns = [Counter() for _ in range(length)]
    for sequence in sequences:
        if len(sequence) != length:
            continue
        for index, residue in enumerate(sequence):
            columns[index][residue] += 1
    return "".join(sorted(column.items(), key=lambda item: (-item[1], item[0]))[0][0] for column in columns)


def mutation_tokens(sequence: str, consensus: str) -> tuple[str, ...]:
    if len(sequence) != len(consensus):
        return ()
    return tuple(
        f"{index + 1}:{reference}>{candidate}"
        for index, (reference, candidate) in enumerate(zip(consensus, sequence, strict=True))
        if reference != candidate
    )


def _hash_feature(token: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.sha256(token.encode("ascii")).digest()
    index = 1 + int.from_bytes(digest[:8], "big") % (dimension - 1)
    sign = 1.0 if digest[8] & 1 else -1.0
    return index, sign


def _features(sequence: str, consensus: str, dimension: int) -> tuple[dict[int, float], tuple[str, ...]]:
    tokens = mutation_tokens(sequence, consensus)
    values: dict[int, float] = {0: 1.0}
    for token in tokens:
        index, sign = _hash_feature("S:" + token, dimension)
        values[index] = values.get(index, 0.0) + sign
    # Pair features capture limited epistasis but remain bounded for heavily mutated rows.
    for left in range(min(len(tokens), 12)):
        for right in range(left + 1, min(len(tokens), 12)):
            index, sign = _hash_feature(f"P:{tokens[left]}|{tokens[right]}", dimension)
            values[index] = values.get(index, 0.0) + sign
    return values, tokens


def _predict_standardized(weights: list[float], features: dict[int, float]) -> float:
    return sum(weights[index] * value for index, value in features.items())


def _fit_sgd(
    examples: list[tuple[dict[int, float], float]],
    *,
    dimension: int,
    learning_rate: float,
    l2: float,
    epochs: int,
) -> list[float]:
    weights = [0.0] * dimension
    accumulators = [1e-8] * dimension
    for epoch in range(epochs):
        # A deterministic cyclic offset avoids learning a fixed final-row bias.
        offset = (epoch * 104729) % len(examples)
        for step in range(len(examples)):
            features, target = examples[(offset + step) % len(examples)]
            error = max(-10.0, min(10.0, _predict_standardized(weights, features) - target))
            for index, value in features.items():
                gradient = error * value + l2 * weights[index]
                accumulators[index] += gradient * gradient
                weights[index] -= learning_rate * gradient / math.sqrt(accumulators[index])
    return weights


def _metrics(
    weights: list[float],
    examples: list[tuple[dict[int, float], float]],
    raw_targets: list[float],
    target_mean: float,
    target_std: float,
) -> dict[str, Any]:
    if not examples:
        return {"count": 0, "spearman": None, "mean_absolute_error": None}
    predicted = [
        target_mean + target_std * _predict_standardized(weights, features)
        for features, _ in examples
    ]
    return {
        "count": len(examples),
        "spearman": _spearman(predicted, raw_targets),
        "mean_absolute_error": statistics.fmean(
            abs(left - right) for left, right in zip(predicted, raw_targets, strict=True)
        ),
    }


def train_campaign_model(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sequence_column: str,
    outcome_column: str,
    direction: str,
    context: str,
    split_column: str = "set",
    validation_column: str = "validation",
    fasta_path: str | Path | None = None,
    sequence_id_column: str = "sequence_id",
    feature_dimension: int = FEATURE_DIMENSION,
) -> dict[str, Any]:
    """Train and serialize a fixed-construct mutation landscape model."""
    if direction not in {"max", "min"}:
        raise ValueError("direction must be max or min")
    if not context.strip() or context.strip().lower() == "unspecified":
        raise ValueError("provide the assay, host and protocol context")
    if feature_dimension < 256:
        raise ValueError("feature dimension must be at least 256")
    source, destination = Path(input_path), Path(output_path)
    fasta_source = Path(fasta_path) if fasta_path else None
    fasta_sequences: dict[str, str] = {}
    if fasta_source:
        from .sequence import read_fasta

        fasta_records = read_fasta(fasta_source)
        fasta_sequences = {record.identifier: record.sequence for record in fasta_records}
    with _open_csv(source) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or outcome_column not in reader.fieldnames:
            raise ValueError("input is missing the configured outcome column")
        sequence_in_csv = sequence_column in reader.fieldnames
        if not sequence_in_csv and (
            not fasta_sequences or sequence_id_column not in reader.fieldnames
        ):
            raise ValueError(
                "input must contain the sequence column, or provide --fasta with a matching sequence ID column"
            )
        rows: list[tuple[str, float, str]] = []
        for row_number, row in enumerate(reader, start=2):
            if sequence_in_csv:
                raw_sequence = row.get(sequence_column)
            else:
                identifier = str(row.get(sequence_id_column) or "").strip()
                if identifier not in fasta_sequences:
                    raise ValueError(
                        f"sequence ID at row {row_number} is absent from the supplied FASTA: {identifier!r}"
                    )
                raw_sequence = fasta_sequences[identifier]
            sequence = _validate_sequence(raw_sequence, f"sequence at row {row_number}")
            outcome = _number(row.get(outcome_column), f"{outcome_column} at row {row_number}")
            split = str(row.get(split_column) or "train").strip().lower()
            if split == "test":
                role = "test"
            elif validation_column in row and _truthy(row.get(validation_column)):
                role = "validation"
            else:
                role = "train"
            rows.append((sequence, outcome, role))
    training_rows = [row for row in rows if row[2] == "train"]
    validation_rows = [row for row in rows if row[2] == "validation"]
    test_rows = [row for row in rows if row[2] == "test"]
    if len(training_rows) < MINIMUM_TRAINING_ROWS:
        raise ValueError(f"at least {MINIMUM_TRAINING_ROWS} training rows are required")
    lengths = Counter(len(sequence) for sequence, _, _ in training_rows + validation_rows)
    dominant_length, dominant_count = sorted(lengths.items(), key=lambda item: (-item[1], item[0]))[0]
    development_count = len(training_rows) + len(validation_rows)
    if dominant_count / development_count < 0.95:
        raise ValueError(
            "campaign model requires a fixed-length variant landscape; fewer than 95% of development rows share one length"
        )
    excluded_length_count = sum(len(sequence) != dominant_length for sequence, _, _ in rows)
    training_rows = [row for row in training_rows if len(row[0]) == dominant_length]
    validation_rows = [row for row in validation_rows if len(row[0]) == dominant_length]
    test_rows = [row for row in test_rows if len(row[0]) == dominant_length]
    consensus = _consensus((sequence for sequence, _, _ in training_rows), dominant_length)
    target_values = [target for _, target, _ in training_rows]
    target_mean = statistics.fmean(target_values)
    target_std = statistics.pstdev(target_values) or 1.0

    def encode(source_rows: list[tuple[str, float, str]]):
        examples: list[tuple[dict[int, float], float]] = []
        raw: list[float] = []
        mutation_counts: list[int] = []
        seen: Counter[str] = Counter()
        for sequence, target, _ in source_rows:
            features, tokens = _features(sequence, consensus, feature_dimension)
            examples.append((features, (target - target_mean) / target_std))
            raw.append(target)
            mutation_counts.append(len(tokens))
            seen.update(tokens)
        return examples, raw, mutation_counts, seen

    train_examples, train_raw, train_distances, seen_mutations = encode(training_rows)
    validation_examples, validation_raw, validation_distances, _ = encode(validation_rows)
    test_examples, test_raw, test_distances, _ = encode(test_rows)
    candidates = (
        (0.03, 1e-4), (0.06, 1e-4), (0.10, 1e-4),
        (0.03, 1e-3), (0.06, 1e-3), (0.10, 1e-3),
    )
    search: list[dict[str, Any]] = []
    best: tuple[float, float, float, float] | None = None
    for learning_rate, l2 in candidates:
        weights = _fit_sgd(
            train_examples, dimension=feature_dimension,
            learning_rate=learning_rate, l2=l2, epochs=18,
        )
        evaluation_examples = validation_examples or train_examples
        evaluation_raw = validation_raw or train_raw
        result = _metrics(weights, evaluation_examples, evaluation_raw, target_mean, target_std)
        spearman = float(result["spearman"] if result["spearman"] is not None else -2.0)
        mae = float(result["mean_absolute_error"] or math.inf)
        search.append({"learning_rate": learning_rate, "l2": l2, **result})
        proposal = (spearman, -mae, -learning_rate, -l2)
        if best is None or proposal > best:
            best = proposal
            selected = (learning_rate, l2)
    development_rows = training_rows + validation_rows
    development_examples, development_raw, development_distances, seen_mutations = encode(development_rows)
    final_weights = _fit_sgd(
        development_examples, dimension=feature_dimension,
        learning_rate=selected[0], l2=selected[1], epochs=24,
    )
    training_metrics = _metrics(
        final_weights, development_examples, development_raw, target_mean, target_std
    )
    test_metrics = _metrics(final_weights, test_examples, test_raw, target_mean, target_std)
    validation_reference = min(search, key=lambda item: (
        -(item["spearman"] if item["spearman"] is not None else -2.0),
        item["mean_absolute_error"] if item["mean_absolute_error"] is not None else math.inf,
    ))
    validation_status = (
        "user_or_publisher_validation_split"
        if validation_rows
        else "unavailable_resubstitution_only"
    )
    payload = {
        "schema_version": SCHEMA,
        "model_type": "hashed additive-and-pairwise fixed-construct mutation regression",
        "context": context.strip(),
        "outcome": outcome_column,
        "direction": direction,
        "consensus_sequence": consensus,
        "sequence_length": dominant_length,
        "feature_dimension": feature_dimension,
        "weights": [round(value, 10) for value in final_weights],
        "target_mean": target_mean,
        "target_standard_deviation": target_std,
        "target_min": min(target for _, target, _ in development_rows),
        "target_max": max(target for _, target, _ in development_rows),
        "training_mutation_distance_min": min(development_distances),
        "training_mutation_distance_max": max(development_distances),
        "seen_mutation_counts": dict(sorted(seen_mutations.items())),
        "split_counts": {
            "training": len(training_rows), "validation": len(validation_rows),
            "test": len(test_rows), "excluded_wrong_length": excluded_length_count,
        },
        "hyperparameters": {
            "learning_rate": selected[0], "l2": selected[1], "epochs": 24,
            "search": search,
        },
        "development_fit_metrics": training_metrics,
        "held_out_test_metrics": test_metrics,
        "validation_error_reference": validation_reference,
        "validation_status": validation_status,
        "source": {
            "name": source.name, "bytes": source.stat().st_size, "sha256": _sha256(source),
            "sequence_column": sequence_column, "outcome_column": outcome_column,
            "split_column": split_column, "validation_column": validation_column,
            "sequence_id_column": sequence_id_column,
            "fasta": (
                {"name": fasta_source.name, "bytes": fasta_source.stat().st_size, "sha256": _sha256(fasta_source)}
                if fasta_source else None
            ),
        },
        "claim_limit": (
            "same-construct, same-assay mutation-landscape model; not transferable to another family, "
            "construct, host, assay or protocol, and held-out metrics remain retrospective"
            + (
                "; no validation split was supplied, so hyperparameter selection and its error "
                "reference are optimistic resubstitution estimates"
                if not validation_rows else ""
            )
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    return payload


@lru_cache(maxsize=8)
def load_campaign_model(path: str, modified_ns: int, size: int) -> dict[str, Any]:
    del modified_ns, size
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != SCHEMA:
        raise ValueError(f"campaign model must use {SCHEMA}")
    if len(payload.get("weights", [])) != int(payload.get("feature_dimension", 0)):
        raise ValueError("campaign model weight vector is incomplete")
    if len(str(payload.get("consensus_sequence", ""))) != int(payload.get("sequence_length", 0)):
        raise ValueError("campaign model consensus is incomplete")
    return payload


def apply_campaign_model(sequence: str, path: str | None) -> dict[str, Any]:
    if not path:
        return {"status": "not_configured", "score": None}
    source = Path(path)
    stat = source.stat()
    model = load_campaign_model(str(source.resolve()), stat.st_mtime_ns, stat.st_size)
    sequence = _validate_sequence(sequence, "candidate sequence")
    consensus = str(model["consensus_sequence"])
    if len(sequence) != len(consensus):
        return {
            "status": "out_of_campaign_sequence_length", "score": None,
            "expected_length": len(consensus), "observed_length": len(sequence),
        }
    features, tokens = _features(sequence, consensus, int(model["feature_dimension"]))
    maximum_distance = int(model["training_mutation_distance_max"])
    if len(tokens) > maximum_distance + 2:
        return {
            "status": "out_of_campaign_mutation_distance", "score": None,
            "mutation_count": len(tokens), "training_maximum": maximum_distance,
        }
    seen = model.get("seen_mutation_counts", {})
    seen_fraction = (
        sum(token in seen for token in tokens) / len(tokens) if tokens else 1.0
    )
    if tokens and seen_fraction < 0.50:
        return {
            "status": "insufficient_campaign_mutation_coverage", "score": None,
            "mutation_count": len(tokens), "seen_mutation_fraction": seen_fraction,
        }
    standardized = _predict_standardized(model["weights"], features)
    predicted = float(model["target_mean"]) + float(model["target_standard_deviation"]) * standardized
    target_min = float(model["target_min"])
    target_max = float(model["target_max"])
    extrapolation_margin = float(model["target_standard_deviation"])
    outside_training_range = predicted < target_min or predicted > target_max
    if predicted < target_min - extrapolation_margin or predicted > target_max + extrapolation_margin:
        return {
            "status": "out_of_campaign_outcome_range", "score": None,
            "predicted_outcome": predicted, "mutation_count": len(tokens),
            "seen_mutation_fraction": seen_fraction,
        }
    oriented = predicted if model["direction"] == "max" else -predicted
    validation_mae = model.get("validation_error_reference", {}).get("mean_absolute_error")
    return {
        "status": "same_campaign_sequence_model_estimate",
        "score": oriented,
        "predicted_outcome": predicted,
        "outcome": model["outcome"],
        "context": model["context"],
        "mutation_count": len(tokens),
        "seen_mutation_fraction": seen_fraction,
        "prediction_outside_training_outcome_range": outside_training_range,
        "validation_mean_absolute_error": validation_mae,
        "validation_status": model.get("validation_status", "unreported"),
    }

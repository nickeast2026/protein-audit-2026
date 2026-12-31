"""Benchmark Protein Audit against compact public experimental landscapes.

Raw endpoint values are never pooled across assays. Cross-assay summaries use
within-assay ranks or count directionally successful selections only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import sqlite3
import statistics
from pathlib import Path

from protein_audit.campaign_model import apply_campaign_model
from protein_audit.protein_sol import predict_protein_sol


ROOT = Path(__file__).parents[1]
VALIDATION = ROOT / "validation" / "public-evidence-0.14"
SOURCE = VALIDATION / "source"
MODELS = VALIDATION / "models"
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
PLATE_SIZE = 96
RANDOM_ROUNDS = 10_000


DATASETS = (
    ("amylase", "amylase-by-mutation.csv.gz", "amylase.json", "enzyme activity", "published held-out mutation split"),
    ("gb1", "gb1-low-vs-high.csv.gz", "gb1.json", "binding fitness", "published low-fitness-to-high-fitness split"),
    ("ired", "ired-random.csv.gz", "ired.json", "enzyme activity", "published random held-out split"),
    ("nucb", "nucb-random.csv.gz", "nucb.json", "nuclease activity", "published random held-out split"),
    ("trpb", "trpb-one-to-many.csv.gz", "trpb.json", "enzyme fitness", "published one-to-many split"),
    ("hydrophobic_core", "hydro-low-to-high.csv.gz", None, "folding/fitness proxy", "published low-to-high multi-length split"),
    ("rhomax", "rhomax-by-wild-type.csv.gz", None, "absorption maximum", "published by-wild-type split"),
    ("meltome_human", "meltome-human.csv.gz", None, "thermal stability", "published held-out human-protein split"),
)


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


def _selection_stats(
    population: list[float], selected: list[float], *, seed: int
) -> dict[str, float | int | list[float] | None]:
    if not selected:
        return {"selected_count": 0, "selected_mean": None}
    rng = random.Random(seed)
    size = len(selected)
    random_means = [
        statistics.fmean(rng.sample(population, size)) for _ in range(RANDOM_ROUNDS)
    ]
    random_means.sort()
    selected_mean = statistics.fmean(selected)
    threshold = sorted(population)[max(0, math.ceil(0.75 * len(population)) - 1)]
    population_std = statistics.pstdev(population)
    return {
        "selected_count": size,
        "selected_mean": selected_mean,
        "population_mean": statistics.fmean(population),
        "random_mean": statistics.fmean(random_means),
        "random_95pct": [
            random_means[round(0.025 * (RANDOM_ROUNDS - 1))],
            random_means[round(0.975 * (RANDOM_ROUNDS - 1))],
        ],
        "one_sided_empirical_p": (1 + sum(value >= selected_mean for value in random_means)) / (RANDOM_ROUNDS + 1),
        "standardized_mean_uplift": (
            (selected_mean - statistics.fmean(population)) / population_std if population_std else None
        ),
        "top_quartile_selected_fraction": sum(value >= threshold for value in selected) / size,
        "top_quartile_enrichment": (
            (sum(value >= threshold for value in selected) / size) / (sum(value >= threshold for value in population) / len(population))
        ),
    }


def _test_rows(path: Path) -> tuple[list[tuple[str, float]], dict[str, int]]:
    rows: list[tuple[str, float]] = []
    invalid = 0
    non_test = 0
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("set") or "").strip().lower() != "test":
                non_test += 1
                continue
            sequence = "".join(str(row["sequence"]).split()).upper()
            if not sequence or set(sequence) - CANONICAL:
                invalid += 1
                continue
            rows.append((sequence, float(row["target"])))
    return rows, {"non_test_rows_excluded": non_test, "invalid_test_rows_excluded": invalid}


def _evaluate_dataset(
    name: str, source_name: str, model_name: str | None, endpoint: str, split: str
) -> dict[str, object]:
    path = SOURCE / source_name
    rows, exclusions = _test_rows(path)
    targets = [target for _, target in rows]
    protein_sol = [
        float(predict_protein_sol(sequence)["scaled_score_0_to_1"])
        for sequence, _ in rows
    ]
    protein_order = sorted(range(len(rows)), key=lambda index: (-protein_sol[index], index))[: min(PLATE_SIZE, len(rows))]
    result: dict[str, object] = {
        "dataset": name,
        "endpoint": endpoint,
        "split": split,
        "test_count": len(rows),
        **exclusions,
        "source": {
            "name": source_name, "bytes": path.stat().st_size, "sha256": _sha256(path),
        },
        "protein_sol_zero_shot": {
            "spearman": _spearman(protein_sol, targets),
            "plate": _selection_stats(
                targets, [targets[index] for index in protein_order],
                seed=int(hashlib.sha256((name + ":protein-sol").encode()).hexdigest()[:8], 16),
            ),
            "interpretation": "supporting solubility score tested against a different assay endpoint; not expected to predict universal activity",
        },
    }
    if model_name:
        model_path = MODELS / model_name
        supported: list[tuple[int, float]] = []
        statuses: dict[str, int] = {}
        for index, (sequence, _) in enumerate(rows):
            prediction = apply_campaign_model(sequence, str(model_path))
            status = str(prediction["status"])
            statuses[status] = statuses.get(status, 0) + 1
            if prediction.get("score") is not None:
                supported.append((index, float(prediction["score"])))
        supported.sort(key=lambda item: (-item[1], item[0]))
        selected = supported[: min(PLATE_SIZE, len(supported))]
        supported_indices = [index for index, _ in supported]
        result["same_campaign_model"] = {
            "coverage": len(supported) / len(rows) if rows else 0.0,
            "status_counts": dict(sorted(statuses.items())),
            "supported_spearman": _spearman(
                [score for _, score in supported],
                [targets[index] for index in supported_indices],
            ),
            "plate": _selection_stats(
                targets, [targets[index] for index, _ in selected],
                seed=int(hashlib.sha256((name + ":campaign-model").encode()).hexdigest()[:8], 16),
            ),
            "model": {
                "name": model_name, "bytes": model_path.stat().st_size, "sha256": _sha256(model_path),
            },
        }
    return result


def _evaluate_esol() -> dict[str, object]:
    database_path = ROOT / "validation" / "evidence-database" / "protein-audit-evidence-v3.sqlite3"
    database = sqlite3.connect(database_path)
    try:
        rows = list(database.execute(
            """
            SELECT s.sequence, m.value_real
            FROM measurements m JOIN sequences s USING (sequence_pk)
            WHERE m.source_id = 'esol_niwa_2009'
              AND m.property_type = 'soluble_fraction' AND m.value_real IS NOT NULL
            ORDER BY m.source_record_id
            """
        ))
    finally:
        database.close()
    invalid_count = sum(bool(set(str(sequence).upper()) - CANONICAL) for sequence, _ in rows)
    rows = [
        (str(sequence).upper(), target) for sequence, target in rows
        if not set(str(sequence).upper()) - CANONICAL
    ]
    targets = [float(target) for _, target in rows]
    scores = [float(predict_protein_sol(sequence)["scaled_score_0_to_1"]) for sequence, _ in rows]
    order = sorted(range(len(rows)), key=lambda index: (-scores[index], index))[:PLATE_SIZE]
    return {
        "dataset": "esol_niwa_2009",
        "endpoint": "PURE-system soluble fraction",
        "test_count": len(rows),
        "invalid_rows_excluded": invalid_count,
        "protein_sol": {
            "spearman": _spearman(scores, targets),
            "plate": _selection_stats(targets, [targets[index] for index in order], seed=2009),
        },
        "source": {"name": database_path.name, "bytes": database_path.stat().st_size, "sha256": _sha256(database_path)},
        "leakage_warning": "Protein-Sol was developed from the Niwa/eSOL data; this is training-domain reproduction, not independent validation",
    }


def main() -> None:
    results = [_evaluate_dataset(*dataset) for dataset in DATASETS]
    results.append(_evaluate_esol())
    campaign_results = [result for result in results if "same_campaign_model" in result]
    successful = sum(
        result["same_campaign_model"]["plate"]["one_sided_empirical_p"] <= 0.05
        for result in campaign_results
        if result["same_campaign_model"]["plate"].get("one_sided_empirical_p") is not None
    )
    payload = {
        "schema_version": "protein-audit-public-evidence-benchmark/1.0",
        "package_version": "0.14.0",
        "dataset_count": len(results),
        "citations": {
            "flip2": "Didi et al. (2026), FLIP2, doi:10.5281/zenodo.18433203",
            "flip": "Dallago et al. (2021), FLIP, NeurIPS Datasets and Benchmarks",
            "esol": "Niwa et al. (2009), PNAS, doi:10.1073/pnas.0811922106",
            "per_dataset": "retained source/*-README.md files record original assay attribution and license",
        },
        "experimental_test_sequence_count": sum(int(result["test_count"]) for result in results),
        "same_campaign_model_summary": {
            "evaluated_landscape_count": len(campaign_results),
            "significant_plate_enrichment_count": successful,
            "median_held_out_spearman": statistics.median(
                float(result["same_campaign_model"]["supported_spearman"])
                for result in campaign_results
                if result["same_campaign_model"]["supported_spearman"] is not None
            ),
        },
        "datasets": results,
        "excluded_public_assets": {
            "aav_two_vs_many": "downloaded split contains no held-out test rows",
            "cas9_positive_selection": "rows include variable fragments rather than a purchase-ready fixed construct",
            "pdz3": "sequence field represents a receptor:peptide pair separated by a colon, not one purchasable protein sequence",
        },
        "claim_limit": (
            "retrospective public-data validation using publisher-provided splits; endpoints remain separate, "
            "Protein-Sol is not relabeled as an activity model, and no result establishes prospective purchase success"
        ),
    }
    VALIDATION.mkdir(parents=True, exist_ok=True)
    (VALIDATION / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    print(json.dumps(payload["same_campaign_model_summary"], indent=2, sort_keys=True))
    print(f"Experimental test sequences: {payload['experimental_test_sequence_count']:,}")


if __name__ == "__main__":
    main()

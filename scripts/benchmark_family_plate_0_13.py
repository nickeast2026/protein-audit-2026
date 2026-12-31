"""Retained semantic benchmark for sequence-family-aware plate allocation."""

from __future__ import annotations

import csv
import json
import random
import shutil
import sqlite3
from pathlib import Path

from protein_audit import __version__
from protein_audit.campaign import CampaignConfig, add_candidate, initialize_candidate_table, rank_and_select_campaign


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "family-plate-0.13"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _libraries() -> list[tuple[str, str, float, int]]:
    rng = random.Random(13013)
    rows: list[tuple[str, str, float, int]] = []
    for family_index in range(8):
        base = "".join(rng.choice(ALPHABET) for _ in range(60))
        for variant_index in range(20):
            sequence = list(base)
            if variant_index:
                for change in range(1 + variant_index % 3):
                    position = (variant_index * 11 + change * 17) % len(sequence)
                    choices = [residue for residue in ALPHABET if residue != sequence[position]]
                    sequence[position] = choices[(family_index + variant_index + change) % len(choices)]
            score = 1.0 - family_index * 0.10 - variant_index * 0.001
            rows.append((f"family{family_index}_variant{variant_index:02d}", "".join(sequence), score, family_index))
    return rows


def _database(rows: list[tuple[str, str, float, int]]) -> sqlite3.Connection:
    database = sqlite3.connect(":memory:")
    initialize_candidate_table(database)
    for number, (identifier, sequence, score, _) in enumerate(rows, start=1):
        add_candidate(
            database, sequence_number=number, sequence_id=identifier, sequence=sequence,
            description="synthetic mutation-family benchmark", summary={
                "protein_sol_score": score,
                "function_confidence": "no_call", "function_status": "insufficient_evidence",
                "high_findings": 0, "medium_findings": 0, "low_findings": 0,
                "stability_status": "out_of_domain",
            },
        )
    return database


def _run(rows: list[tuple[str, str, float, int]], name: str, config: CampaignConfig) -> dict[str, object]:
    destination = OUTPUT / name
    shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True)
    database = _database(rows)
    try:
        outcome = rank_and_select_campaign(database, destination, config)
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            plate = list(csv.DictReader(handle))
        expected_by_id = {identifier: expected for identifier, _, _, expected in rows}
        inferred_by_expected: dict[int, set[str]] = {}
        for row in database.execute(
            "SELECT sequence_id, sequence_family_id FROM sequence_family_assignments"
        ):
            inferred_by_expected.setdefault(expected_by_id[row[0]], set()).add(row[1])
        expected_by_inferred: dict[str, set[int]] = {}
        for expected, inferred_ids in inferred_by_expected.items():
            for inferred in inferred_ids:
                expected_by_inferred.setdefault(inferred, set()).add(expected)
        return {
            "selected_count": len(plate),
            "selected_sequence_family_count": len({row["sequence_family_id"] for row in plate}),
            "selected_expected_family_count": len({expected_by_id[row["sequence_id"]] for row in plate}),
            "plate_role_counts": {
                role: sum(row["plate_role"] == role for row in plate)
                for role in sorted({row["plate_role"] for row in plate})
            },
            "inferred_family_count": outcome["family_clustering"]["family_count"],
            "expected_families_split": sum(len(value) > 1 for value in inferred_by_expected.values()),
            "inferred_families_mixed": sum(len(value) > 1 for value in expected_by_inferred.values()),
            "family_diversity_selected_count": outcome["family_diversity_selected_count"],
            "ranked_backfill_count": outcome["ranked_backfill_count"],
        }
    finally:
        database.close()


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = _libraries()
    rank_only = _run(
        rows, "rank-only",
        CampaignConfig(
            plate_size=16, family_identity=0.80, diversity_identity=1.0,
            maximum_high_findings=None,
        ),
    )
    family_aware = _run(
        rows, "family-aware",
        CampaignConfig(
            plate_size=16, family_identity=0.80, diversity_identity=1.0,
            family_diversity_slots=8, maximum_per_sequence_family=4,
            maximum_high_findings=None,
        ),
    )
    checks = {
        "all_expected_families_recovered_without_split": family_aware["expected_families_split"] == 0,
        "no_inferred_family_mixes_expected_families": family_aware["inferred_families_mixed"] == 0,
        "rank_only_plate_is_single_family": rank_only["selected_expected_family_count"] == 1,
        "family_aware_plate_is_full": family_aware["selected_count"] == 16,
        "family_aware_plate_covers_all_families": family_aware["selected_expected_family_count"] == 8,
        "family_aware_increases_family_coverage": (
            family_aware["selected_expected_family_count"] > rank_only["selected_expected_family_count"]
        ),
    }
    payload = {
        "schema_version": "protein-audit-family-plate-benchmark/1.0",
        "package_version": __version__,
        "candidate_count": len(rows),
        "expected_family_count": 8,
        "variants_per_family": 20,
        "rank_only": rank_only,
        "family_aware": family_aware,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "claim_limit": (
            "synthetic semantic benchmark of clustering and allocation behavior; not evidence of biological family recovery or wet-lab enrichment"
        ),
    }
    (OUTPUT / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    (OUTPUT / "README.md").write_text(
        "\n".join([
            "# Protein Audit 0.13 family-aware plate validation", "",
            "A deterministic mutation-rich library contained 160 candidates: eight unrelated 60-residue parents with 20 close variants each. Scores were deliberately ordered so a rank-only 16-well plate would be dominated by the first family.", "",
            f"- All checks passed: **{all(checks.values())}**",
            f"- Rank-only expected-family coverage: **{rank_only['selected_expected_family_count']}/8**",
            f"- Family-aware expected-family coverage: **{family_aware['selected_expected_family_count']}/8**",
            f"- Family-aware selected wells: **{family_aware['selected_count']}/16**",
            f"- Inferred families mixing unrelated parents: **{family_aware['inferred_families_mixed']}**",
            f"- Expected families split by clustering: **{family_aware['expected_families_split']}**", "",
            "The family-aware policy used eight reserved family-diversity wells and a four-per-family ceiling. Any unused reserved roles were eligible for ranked backfill without relaxing diversity or family caps.", "",
            "This validates software semantics only. The families and scores are synthetic; prospective expression/activity measurements are still required to establish purchasing benefit.", "",
        ]),
        encoding="utf-8", newline="",
    )
    print(json.dumps({"output": str(OUTPUT), "all_checks_pass": all(checks.values())}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

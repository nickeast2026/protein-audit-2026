"""Second-round ordering across the whole ProteinGym corpus: 217 assays, not 38.

The 0.25.3 base used the 38 held assays, and 13 of them produced every ordering.
That concentration was the last open question about this feature: is its
willingness a property of the method, or of those thirteen landscapes?

Completing the score archive makes a bigger base possible. Each of its 217 files
carries the measured DMS score for every variant alongside 95 published zero-shot
scores, so a landscape with usable evidence columns exists for every assay in the
corpus - and, importantly, none of those columns come from a model trained on
this project's splits. The 38-assay base used the pipeline's own evidence, which
is in-sample on the other 179 assays and could not have been extended honestly.

Eight scorers are used as evidence, chosen from deliberately different families
rather than eight variants of the same idea: a site-independent baseline, a
pairwise-epistasis model, a VAE, an evolutionary-tree method, two protein
language models of different lineages, a structure-conditioned model, and a weak
autoregressive one. Correlated features would understate what a ridge can do with
24 measured wells.

That difference is worth stating: this base tests the same *method* - gate, fit,
order, abstain - on 5.7 times as many landscapes, with different evidence columns
from the production ones. Agreement between the two bases is the result worth
having; identity of setup is not claimed.

Run with::

    PYTHONPATH=src;scripts python scripts/second_round_full_corpus_0_25.py
"""

from __future__ import annotations

import csv
import io
import json
import random
import statistics
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from protein_audit.second_round import order_next_round, spearman


ROOT = Path(__file__).parents[1]
ARCHIVE = (
    ROOT / "validation" / "major-upgrade-0.23" / "comparators"
    / "zero_shot_substitutions_scores.zip"
)
OUTPUT = ROOT / "validation" / "second-round-0.25"
PLATE = 96
BUDGETS = (24, 48, 72)
RANDOM_DRAWS = 3
SEED = 20260813
# Deliberately different families, so the ridge sees varied evidence rather than
# eight readings of the same signal.
FEATURES = (
    "Site_Independent",       # position frequency baseline
    "EVmutation",             # pairwise epistasis
    "DeepSequence_ensemble",  # variational autoencoder
    "GEMME",                  # evolutionary tree
    "ESM1v_ensemble",         # protein language model
    "CARP_640M",              # a different language-model lineage
    "ESM-IF1",                # structure-conditioned
    "ProtGPT2",               # weak autoregressive
)
SELECTION = "ESM1v_ensemble"


def log(message: str) -> None:
    print(message, flush=True)


def _rows(archive: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    with archive.open(name) as member:
        reader = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8", newline=""))
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(reader):
            measured = str(row.get("DMS_score") or "").strip()
            selection = str(row.get(SELECTION) or "").strip()
            if not measured or not selection:
                continue
            candidate: dict[str, Any] = {
                "sequence_id": f"{index}",
                "outcome": float(measured),
                "selection": float(selection),
            }
            usable = True
            for feature in FEATURES:
                raw = str(row.get(feature) or "").strip()
                if not raw:
                    usable = False
                    break
                candidate[feature] = float(raw)
            if usable:
                rows.append(candidate)
    return rows


def _case(
    rows: list[dict[str, Any]], plate: list[int], measured_indices: list[int],
    truth: dict[str, float], shuffle: random.Random | None = None,
) -> dict[str, Any]:
    chosen = set(measured_indices)
    remainder = [index for index in plate if index not in chosen]
    if len(remainder) < 3:
        return {"status": "nothing_to_order"}
    outcomes = {
        rows[index]["sequence_id"]: truth[rows[index]["sequence_id"]]
        for index in measured_indices
    }
    if shuffle is not None:
        values = list(outcomes.values())
        shuffle.shuffle(values)
        outcomes = dict(zip(outcomes, values, strict=True))
    result = order_next_round(
        [rows[i] for i in measured_indices], [rows[i] for i in remainder],
        outcomes=outcomes, direction="max", endpoint_column="outcome",
    )
    entry: dict[str, Any] = {"status": result["status"]}
    if result["status"] not in {"ordered", "unvalidated"}:
        return entry
    entry["claimed"] = result["validation"]["nested_out_of_fold_spearman"]
    scores = [item["score"] for item in result["ordering"]]
    actual = [truth[item["identifier"]] for item in result["ordering"]]
    entry["achieved"] = spearman(scores, actual)
    entry["calibration_gap"] = entry["achieved"] - entry["claimed"]
    return entry


def main() -> int:
    if not ARCHIVE.exists():
        raise SystemExit(f"{ARCHIVE} not found; run fetch_proteingym_scores_0_25.py")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    generator = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    controls: list[str] = []
    skipped: list[str] = []
    started = time.perf_counter()

    with zipfile.ZipFile(ARCHIVE) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".csv"))
        log(f"{len(names)} assays in the archive; {len(FEATURES)} evidence columns")
        for number, name in enumerate(names, start=1):
            assay = Path(name).stem
            rows = _rows(archive, name)
            if len(rows) < PLATE * 2:
                skipped.append(assay)
                continue
            order = sorted(range(len(rows)), key=lambda i: (-rows[i]["selection"], i))
            for place, index in enumerate(order, start=1):
                rows[index]["selection_order"] = float(place)
            plate = order[:PLATE]
            truth = {row["sequence_id"]: row["outcome"] for row in rows}
            for budget in BUDGETS:
                designs = [("prefix", plate[:budget])]
                for draw in range(RANDOM_DRAWS):
                    picker = random.Random(SEED + budget * 31 + draw)
                    designs.append((f"random-{draw}", sorted(picker.sample(plate, budget))))
                for design, measured_indices in designs:
                    entry = _case(rows, plate, measured_indices, truth)
                    entry.update({
                        "assay": assay, "budget": budget,
                        "design": design.split("-")[0],
                    })
                    cases.append(entry)
                    controls.append(
                        _case(rows, plate, measured_indices, truth, shuffle=generator)
                        ["status"]
                    )
            if number % 20 == 0:
                log(f"  {number}/{len(names)} assays "
                    f"[{time.perf_counter() - started:,.0f}s, "
                    f"{sum(1 for c in cases if c['status'] in {'ordered','unvalidated'})} "
                    f"orderings so far]")

    offered = [c for c in cases if c["status"] in {"ordered", "unvalidated"}]
    positive = [c for c in offered if c["achieved"] > 0]
    gaps = [c["calibration_gap"] for c in offered]
    achieved = [c["achieved"] for c in offered]
    contributing = {c["assay"] for c in offered}
    control_offered = sum(1 for s in controls if s in {"ordered", "unvalidated"})
    ordered_sorted = sorted(achieved)
    payload = {
        "schema_version": "protein-audit-second-round-full-corpus/1.0",
        "extends": (
            "validation/second-round-0.25/second-round-evidence.json, which used the "
            "38 held assays and the pipeline's own evidence columns"
        ),
        "evidence_columns": list(FEATURES),
        "selection_column": SELECTION,
        "assays_available": 217,
        "assays_used": 217 - len(skipped),
        "assays_skipped_too_small": len(skipped),
        "cases": len(cases),
        "orderings_offered": len(offered),
        "certified": sum(1 for c in offered if c["status"] == "ordered"),
        "unvalidated": sum(1 for c in offered if c["status"] == "unvalidated"),
        "positive_orderings": len(positive),
        "assays_contributing_an_ordering": len(contributing),
        "median_achieved": statistics.median(achieved) if achieved else None,
        "central_80pct_achieved": (
            [ordered_sorted[int(0.1 * (len(ordered_sorted) - 1))],
             ordered_sorted[int(0.9 * (len(ordered_sorted) - 1))]]
            if achieved else None
        ),
        "worst_achieved": min(achieved) if achieved else None,
        "median_calibration_gap": statistics.median(gaps) if gaps else None,
        "shuffled_controls": len(controls),
        "shuffled_controls_offered_an_ordering": control_offered,
        "shuffled_abstention_rate": (
            (len(controls) - control_offered) / len(controls) if controls else None
        ),
        "caveat": (
            "the evidence columns are published zero-shot scores rather than the "
            "pipeline's own, because the pipeline's are in-sample on 179 of these "
            "assays. The method under test is identical; the setup is not"
        ),
        "all_cases": cases,
    }
    path = OUTPUT / "second-round-full-corpus.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"{len(cases):,} cases across {payload['assays_used']} assays in "
        f"{time.perf_counter() - started:,.0f}s")
    log(f"orderings offered: {len(offered)} from "
        f"{len(contributing)} assays ({payload['certified']} certified, "
        f"{payload['unvalidated']} unvalidated)")
    if achieved:
        log(f"positive: {len(positive)}/{len(offered)} "
            f"({len(positive) / len(offered):.1%})")
        log(f"achieved: median {statistics.median(achieved):+.4f}, central 80% "
            f"[{payload['central_80pct_achieved'][0]:+.4f}, "
            f"{payload['central_80pct_achieved'][1]:+.4f}], "
            f"worst {min(achieved):+.4f}")
        log(f"calibration gap: median {statistics.median(gaps):+.4f}")
    log(f"shuffled controls: {control_offered} of {len(controls):,} produced an "
        f"ordering ({payload['shuffled_abstention_rate']:.2%} abstention)")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Discharge the ESM-2 caveat: does the port reproduce the trial it was written from?

``protein_audit.esm2`` ships with its forward pass never having been executed.
The environment it was written in had neither the optional extra nor the 2.5 GB
of weights, so the module says so in every result it returns. Saying so is
honest but it is not a fix, and a caveat nobody can clear is only marginally
better than one nobody states.

This is the fix, waiting for a machine that has the weights. The trial that
motivated the module recorded a per-assay Spearman for all 38 held ProteinGym
assays, computed with the real model. That record is committed as
``validation/esm2-port-0.25/esm2-650M-reference.json``. If this port reproduces
those 38 numbers, the port is correct: the arithmetic, the window schedule, the
most-central-window rule and - the part no synthetic table can check - the
alignment between the tokenizer's vocabulary and the residue order the module
reads back.

Nothing here is needed to use the package. It exists so the unverified claim has
a stated, executable way to become a verified one.

Requires the optional extra and locally cached weights::

    pip install protein-audit[esm2]
    PYTHONPATH=src python scripts/verify_esm2_port_0_25.py --model-dir <cache>

Roughly an hour on CPU for all 38 assays; ``--assays`` scores fewer, and
``--check`` validates the setup and exits without scoring anything. Run the
check first: an hour is a long time to wait to discover a directory was wrong.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from protein_audit.esm2 import load_local_esm2, variant_features
from protein_audit.second_round import spearman


ROOT = Path(__file__).parents[1]
REFERENCE = ROOT / "validation" / "esm2-port-0.25" / "esm2-650M-reference.json"
METADATA = ROOT / "validation" / "expanded-evidence-0.21" / "source" / "DMS_substitutions.csv"
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "test-predictions.csv.gz"
OUTPUT = ROOT / "validation" / "esm2-port-0.25"


def log(message: str) -> None:
    print(message, flush=True)


REQUIRED_FILES = (
    ("config.json", "the model configuration"),
    ("vocab.txt", "the ESM tokenizer vocabulary"),
)
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def preflight(model_dir: Path) -> list[str]:
    """Everything that would stop a run, reported at once rather than one at a time.

    The forward pass takes about an hour. Discovering after fifty minutes that
    the tokenizer vocabulary was missing is a bad way to spend an afternoon, so
    every check happens up front and all the failures are listed together.
    """

    problems: list[str] = []
    import importlib.util
    import shutil

    for module in ("torch", "transformers"):
        if importlib.util.find_spec(module) is None:
            problems.append(
                f"{module} is not installed; run 'pip install protein-audit[esm2]'"
            )
    if not model_dir.is_dir():
        problems.append(f"{model_dir} is not a directory")
    else:
        for name, description in REQUIRED_FILES:
            if not (model_dir / name).is_file():
                problems.append(f"{model_dir / name} is missing ({description})")
        if not any((model_dir / name).is_file() for name in WEIGHT_FILES):
            problems.append(
                f"{model_dir} has none of {', '.join(WEIGHT_FILES)}; the weights "
                f"themselves are missing"
            )
    for path_, description in (
        (REFERENCE, "the reference this port is checked against"),
        (METADATA, "the parent sequences"),
        (PREDICTIONS, "the held variants"),
    ):
        if not path_.is_file():
            problems.append(f"{path_} is missing ({description})")
    free = shutil.disk_usage(model_dir if model_dir.is_dir() else Path.cwd()).free
    if free < 3_000_000_000:
        problems.append(
            f"only {free / 1e9:,.1f} GB free; the weights alone are about 2.5 GB"
        )
    return problems


def _parents() -> dict[str, str]:
    with METADATA.open(encoding="utf-8-sig", newline="") as handle:
        return {
            str(row["DMS_id"]): str(row["target_seq"]).strip().upper()
            for row in csv.DictReader(handle)
        }


def _held_rows() -> dict[str, list[tuple[str, float]]]:
    """The same held variants the reference was computed over."""

    rows: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = str(row.get("raw_dms_score") or "").strip()
            if not raw:
                continue
            rows[str(row["assay"])].append((str(row["mutation"]), float(raw)))
    return rows


def compare(
    scorer: Any,
    names: list[str],
    parents: dict[str, str],
    held: dict[str, list[tuple[str, float]]],
    expected: dict[str, Any],
    tolerance: float,
) -> list[dict[str, Any]]:
    """Score each assay with ``scorer`` and compare against the reference.

    Takes the scorer rather than building one, so the comparison - the part that
    does not need 2.5 GB of weights - is exercised by the test suite with a stub.
    A checker whose own logic is unverified would be a poor way to discharge an
    unverified claim.
    """

    results: list[dict[str, Any]] = []
    for number, assay in enumerate(names, start=1):
        parent = parents.get(assay)
        rows = held.get(assay)
        if not parent or not rows:
            log(f"  {assay}: no parent or no held rows in this checkout, skipped")
            continue
        table = scorer(parent)
        scores: list[float] = []
        truth: list[float] = []
        for label, measured in rows:
            features = variant_features(parent, label, table)
            if features is None:
                continue
            scores.append(features["score"])
            truth.append(measured)
        if len(scores) < 3:
            log(f"  {assay}: too few scorable variants, skipped")
            continue
        achieved = spearman(scores, truth)
        want = float(expected[assay]["spearman"])
        difference = achieved - want
        agrees = abs(difference) <= tolerance
        results.append({
            "assay": assay,
            "reference_spearman": want,
            "port_spearman": achieved,
            "difference": difference,
            "agrees": agrees,
            "scored_variants": len(scores),
            "reference_variants": expected[assay]["variants"],
        })
        log(f"  [{number:2d}/{len(names)}] {assay[:44]:44s} "
            f"reference {want:+.4f}  port {achieved:+.4f}  "
            f"diff {difference:+.4f}  {'ok' if agrees else 'MISMATCH'}")
    return results


def summarise(results: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """The verdict, separated from the run so a stubbed run can assert on it."""

    agreeing = sum(1 for item in results if item["agrees"])
    worst = max(results, key=lambda item: abs(item["difference"]))
    verified = agreeing == len(results)
    return {
        "schema_version": "protein-audit-esm2-port-verification/1.0",
        "reference": REFERENCE.name,
        "tolerance": tolerance,
        "assays_scored": len(results),
        "assays_agreeing": agreeing,
        "worst_absolute_difference": abs(worst["difference"]),
        "worst_assay": worst["assay"],
        "mean_reference_spearman": statistics.fmean(
            item["reference_spearman"] for item in results
        ),
        "mean_port_spearman": statistics.fmean(item["port_spearman"] for item in results),
        "port_verified": verified,
        "verdict": (
            "the port reproduces the trial on every assay scored; the forward pass, the "
            "window schedule and the tokenizer alignment are correct, and "
            "protein_audit.esm2's VERIFICATION block can be updated to say so"
            if verified else
            "the port does not reproduce the trial on every assay scored. The most likely "
            "causes, in order: the tokenizer's vocabulary order not matching the residue "
            "order read back, the window schedule, and the treatment of positions at a "
            "window edge"
        ),
        "per_assay": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, required=True,
        help="local directory of cached ESM-2 650M weights; never downloaded",
    )
    parser.add_argument(
        "--assays", type=int, default=0,
        help="score only the first N assays alphabetically; 0 scores all 38",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--check", action="store_true",
        help="validate the setup and exit without scoring; do this first",
    )
    options = parser.parse_args()

    problems = preflight(options.model_dir)
    if problems:
        log(f"not ready to verify: {len(problems)} problem(s)")
        for problem in problems:
            log(f"  - {problem}")
        return 2
    if options.check:
        log(f"ready to verify: {options.model_dir} has the weights and tokenizer, "
            f"the extra is installed, and the reference and held rows are present")
        log(f"run without --check to score; roughly an hour on CPU for all 38 assays")
        return 0

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    tolerance = float(reference["agreement_tolerance"])
    expected = reference["per_assay"]
    parents = _parents()
    held = _held_rows()

    names = sorted(expected)
    if options.assays:
        names = names[: options.assays]
    log(f"verifying {len(names)} of {len(expected)} assays against "
        f"{REFERENCE.name}, tolerance {tolerance}")

    try:
        scorer = load_local_esm2(options.model_dir, threads=options.threads)
    except (RuntimeError, ValueError) as exc:
        # The two expected ways to arrive here are no weights and no extra, and
        # both deserve the message rather than a traceback.
        log(f"cannot verify: {exc}")
        return 2
    started = time.perf_counter()
    results = compare(scorer, names, parents, held, expected, tolerance)

    if not results:
        log("no assay could be scored; nothing was verified")
        return 2
    payload = summarise(results, tolerance)
    payload["model_dir"] = str(options.model_dir.resolve())
    verified = payload["port_verified"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "port-verification.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"{payload['assays_agreeing']} of {len(results)} assays agree within "
        f"{tolerance} in {time.perf_counter() - started:,.0f}s")
    log(f"worst absolute difference {payload['worst_absolute_difference']:.4f} "
        f"on {payload['worst_assay']}")
    log(f"port_verified: {verified}")
    log(f"wrote {path}")
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())

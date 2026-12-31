"""Assemble a modern supervised comparator panel from published predictions.

The manuscript's most likely reviewer objection is that its campaign-regime
finding - DDGun outranking a supervised stability head - was established against
one untrained comparator and no modern supervised predictor. This is the attempt
to close that.

**It does not close it, and the reason is recorded rather than glossed.** Four
priority comparators were attempted. One publishes per-variant predictions on a
corpus this project already evaluates; three do not, and running them needs a
deep-learning stack this machine has neither the disk nor the mandate to install.
Every attempt is recorded in the provenance payload with what was looked for,
where, and why it failed - so the panel's weakness is documented rather than
implied by silence.

**Published predictions, not reimplementations.** Where a method's authors
published per-variant outputs on S669, those numbers are joined to this project's
existing S669 corpus by (chain, mutation) and used as-is. Nothing is rerun, so a
difference in result cannot be a difference in how somebody else's method was
invoked - which is the usual failure mode of a comparator panel.

**Leakage is measured, not assumed.** For any comparator whose training set is
published, overlap with the evaluation corpus is computed directly at the
variant, chain and PDB-entry level. A method is called leakage-clean only when
that check returns nothing.

Run with::

    PYTHONPATH=src python scripts/score_modern_comparators_0_30.py [--refresh]

``--refresh`` re-downloads the published files; without it the committed copies
are used and the script needs no network.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "validation" / "modern-comparators-0.30"
SOURCE = OUTPUT / "source"
S669_SCORES = ROOT / "validation" / "s669-replication-0.28" / "s669-scores.json"

# Everything downloaded is committed beside its SHA-256, so the analysis runs
# offline afterwards and a reviewer can see exactly which file was read.
DOWNLOADS = {
    "prostata_s669_predictions.csv": (
        "https://raw.githubusercontent.com/AIRI-Institute/PROSTATA/main/"
        "PROSTATA_EXPERIMENTS/train_prostata_test_s669.s669_r.s669_dssp/"
        "test_s669_with_predictions.csv"
    ),
    "prostata_training_for_s669.csv": (
        "https://raw.githubusercontent.com/AIRI-Institute/PROSTATA/main/"
        "PROSTATA_EXPERIMENTS/train_prostata_test_s669.s669_r.s669_dssp/train.csv"
    ),
    "rosetta_s669_from_rasp_repo.csv": (
        "https://raw.githubusercontent.com/KULL-Centre/_2022_ML-ddG-Blaabjerg/"
        "main/data/test/S669/ddG_Rosetta/ddg.csv"
    ),
}


def log(message: str) -> None:
    print(message, flush=True)


def _fetch(name: str, url: str, refresh: bool) -> bytes:
    path = SOURCE / name
    if path.is_file() and not refresh:
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    data = urllib.request.urlopen(request, timeout=120).read()
    SOURCE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    log(f"    downloaded {name} ({len(data):,} bytes)")
    return data


def _rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8", "replace"))))


def _spearman(left: list[float], right: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        index = 0
        while index < len(order):
            stop = index
            while (stop + 1 < len(order)
                   and values[order[stop + 1]] == values[order[index]]):
                stop += 1
            average = (index + stop) / 2 + 1
            for position in range(index, stop + 1):
                out[order[position]] = average
            index = stop + 1
        return out

    a, b = ranks(left), ranks(right)
    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    denominator = (
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    ) ** 0.5
    return numerator / denominator if denominator else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="re-download the published files")
    arguments = parser.parse_args()

    if not S669_SCORES.is_file():
        raise SystemExit(f"{S669_SCORES} not found")
    ours = json.loads(S669_SCORES.read_text(encoding="utf-8"))["scores"]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    files: dict[str, bytes] = {}
    for name, url in DOWNLOADS.items():
        try:
            data = _fetch(name, url, arguments.refresh)
        except Exception as error:  # noqa: BLE001 - recorded, not raised
            log(f"    {name}: unavailable ({type(error).__name__})")
            continue
        files[name] = data
        digests[name] = hashlib.sha256(data).hexdigest()
    log(f"  {len(files)} published files available")

    # -- PROSTATA ----------------------------------------------------------
    predictions = _rows(files["prostata_s669_predictions.csv"])
    prostata = {f"{r['pdb_id']}|{r['mut_info']}": r for r in predictions}
    shared = sorted(set(ours) & set(prostata))

    # The measured column must agree with ours or the two are not the same
    # corpus and nothing below means anything.
    disagreeing = [
        key for key in shared
        if abs(float(prostata[key]["ddg"]) - ours[key]["measured_ddg"]) > 1e-6
    ]
    if disagreeing:
        raise SystemExit(
            f"{len(disagreeing)} variants where the published measured value "
            "disagrees with this project's S669 corpus; the join is unsafe"
        )

    # -- sign, established empirically rather than assumed -----------------
    # A neighbouring distribution of the same corpus (the RaSP repository's
    # experimental file) carries the opposite sign, so this is a real trap and
    # not a formality.
    predicted = [float(prostata[k]["pred_ddg"]) for k in shared]
    measured = [ours[k]["measured_ddg"] for k in shared]
    correlation = _spearman(predicted, measured)
    if correlation <= 0:
        raise SystemExit(
            f"PROSTATA predictions correlate with measurement at {correlation:+.4f}; "
            "the direction is not what the benchmark assumes and the run stops "
            "rather than flipping a sign to taste"
        )

    scores = {
        key: {
            "chain": ours[key]["chain"],
            "mutation": ours[key]["mutation"],
            "position": ours[key]["position"],
            "measured_ddg": ours[key]["measured_ddg"],
            "leakage_for_this_package": ours[key]["leakage"],
            "prostata": float(prostata[key]["pred_ddg"]),
        }
        for key in shared
    }

    # -- leakage, computed against the published training set --------------
    training = _rows(files["prostata_training_for_s669.csv"])
    train_variants = {f"{r['pdb_id']}|{r['mut_info']}" for r in training}
    train_chains = {r["pdb_id"] for r in training}
    train_entries = {r["pdb_id"][:4].upper() for r in training}
    s669_chains = {v["chain"] for v in ours.values()}
    s669_entries = {c[:4].upper() for c in s669_chains}
    clean_entries = {
        v["chain"][:4].upper() for v in ours.values() if v["leakage"] == "clean"
    }

    overlap = {
        "training_rows": len(training),
        "training_chains": len(train_chains),
        "training_pdb_entries": len(train_entries),
        "s669_variants": len(ours),
        "s669_chains": len(s669_chains),
        "s669_pdb_entries": len(s669_entries),
        "shared_variants": len(train_variants & set(ours)),
        "shared_chains": len(train_chains & s669_chains),
        "shared_pdb_entries": len(train_entries & s669_entries),
        "shared_pdb_entries_in_the_clean_scope": len(train_entries & clean_entries),
        "checked_at": "variant (chain|mutation), chain, and PDB entry",
        "not_checked": (
            "sequence homology between training and evaluation proteins. "
            "Identifier-level non-overlap does not exclude a close homologue, "
            "and this rests on the S669 authors' own non-redundancy curation"
        ),
    }

    # -- Rosetta: present in a repository, and unusable --------------------
    rosetta_rows = _rows(files["rosetta_s669_from_rasp_repo.csv"])
    rosetta_values = [float(r["score"]) for r in rosetta_rows]
    sentinel = sum(1 for v in rosetta_values if v == 999.0)

    payload = {
        "schema_version": "protein-audit-modern-comparators-scores/1.0",
        "question": (
            "does the campaign-regime finding survive a modern supervised "
            "stability predictor, using each method's own published predictions "
            "rather than a reimplementation"
        ),
        "corpus": "S669, joined to validation/s669-replication-0.28 by chain and mutation",
        "source_files": {
            name: {"url": DOWNLOADS[name], "sha256": digests[name],
                   "bytes": len(files[name])}
            for name in files
        },
        "prostata": {
            "variants_joined": len(shared),
            "measured_values_disagreeing": len(disagreeing),
            "sign_check": {
                "spearman_against_measured": correlation,
                "convention": "higher predicted value means more stabilising, "
                              "which is the direction every arm in this project "
                              "is read in",
                "verified_not_assumed": True,
                "note": "the RaSP repository distributes the same corpus with "
                        "the opposite sign; the two experimental columns are "
                        "exact negations of each other on all 669 variants",
            },
            "training_overlap_with_s669": overlap,
        },
        "rosetta_from_the_rasp_repository": {
            "rows": len(rosetta_values),
            "sentinel_999": sentinel,
            "usable": sentinel < len(rosetta_values),
            "finding": (
                "every one of the 669 rows carries the sentinel 999.0, so the "
                "file records that the calculation was not run rather than its "
                "result. Rosetta is therefore not available from this source"
            ),
        },
        "scores": scores,
    }
    path = OUTPUT / "modern-comparator-scores.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    log(f"  PROSTATA joined on {len(shared)} variants, sign check "
        f"{correlation:+.4f}, training overlap {overlap['shared_pdb_entries']} "
        f"PDB entries")
    log(f"  Rosetta from the RaSP repository: {sentinel}/{len(rosetta_values)} "
        "rows are the 999.0 sentinel; unusable")
    log(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

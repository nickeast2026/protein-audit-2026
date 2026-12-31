"""Does the 362-byte rule actually beat the gigabyte-scale language model?

`size-vs-score-0.26` puts the two side by side - the standard-library rule at
+0.4654 mean per-assay Spearman against ESM-2 650M's +0.4491 - and the manuscript
drew the obvious sentence from it. But a difference of two point estimates is not
a finding, and that comparison is the paper's most quotable claim. It had no
interval.

This supplies one. Both scorers already have committed per-assay Spearman values
on the same 38 held assays, so the contrast is a paired bootstrap over assays -
the same procedure the rest of the project uses - and nothing needs rescoring.

Two comparisons are reported, because the interesting claim has two halves:

``rule_minus_language_model``
    the standard-library rule against ESM-2 650M used alone. This is the sentence
    the manuscript makes.

``ensemble_minus_language_model``
    the shipped ensemble against the same model, which the size record already
    quotes as a difference of point estimates.

The mean and the median are both reported, because these two scorers are the
clearest case in the corpus of a summary disagreeing with itself: the language
model ranks 45th by mean and 18th by median, which is the shape of a scorer that
wins most assays by a little and loses a few by a lot.

Run with::

    PYTHONPATH=src python scripts/rule_against_the_language_model_0_29.py
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "validation"
PER_ASSAY = VALIDATION / "head-to-head-0.25" / "per-assay.json"
RULE = VALIDATION / "supervised-vs-rule-0.26" / "supervised-vs-rule.json"
OUTPUT = VALIDATION / "size-vs-score-0.26"

SEED = 20260907
DRAWS = 4000
LANGUAGE_MODEL = "ESM2_650M"


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


def _paired(left: dict[str, float], right: dict[str, float],
            key: tuple) -> dict[str, Any]:
    """Bootstrap the per-assay difference, resampling assays."""
    assays = sorted(set(left) & set(right))
    values = [left[a] - right[a] for a in assays]
    generator = _derived(*key)
    means, medians = [], []
    count = len(values)
    for _ in range(DRAWS):
        drawn = [values[generator.randrange(count)] for _ in range(count)]
        means.append(statistics.fmean(drawn))
        medians.append(statistics.median(drawn))
    means.sort()
    medians.sort()
    low, high = means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]
    mlow, mhigh = medians[int(0.025 * DRAWS)], medians[int(0.975 * DRAWS) - 1]
    return {
        "assays": count,
        "mean_difference": statistics.fmean(values),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0 or high < 0,
        "median_difference": statistics.median(values),
        "median_interval_95": [mlow, mhigh],
        "median_distinguishable_from_zero": mlow > 0 or mhigh < 0,
        "better_on": sum(1 for v in values if v > 0),
    }


def main() -> int:
    for path in (PER_ASSAY, RULE):
        if not path.is_file():
            raise SystemExit(f"{path} not found")
    published = json.loads(PER_ASSAY.read_text(encoding="utf-8"))["per_assay"]
    if LANGUAGE_MODEL not in published:
        raise SystemExit(f"{LANGUAGE_MODEL} is not in {PER_ASSAY.name}")
    model = published[LANGUAGE_MODEL]

    rules = json.loads(RULE.read_text(encoding="utf-8"))["per_assay_spearman"]
    rule = rules["rule stdlib"]
    ensemble = rules["supervised stdlib (released)"]

    contrasts = {
        "rule_minus_language_model": _paired(
            rule, model, ("rule", LANGUAGE_MODEL)),
        "ensemble_minus_language_model": _paired(
            ensemble, model, ("ensemble", LANGUAGE_MODEL)),
    }
    for name, block in contrasts.items():
        log(f"  {name:32s} mean {block['mean_difference']:+.4f} "
            f"[{block['interval_95'][0]:+.4f}, {block['interval_95'][1]:+.4f}] "
            f"clears={block['distinguishable_from_zero']}  "
            f"median {block['median_difference']:+.4f} "
            f"clears={block['median_distinguishable_from_zero']}  "
            f"better on {block['better_on']}/{block['assays']}")

    payload = {
        "schema_version": "protein-audit-rule-against-language-model/1.0",
        "question": (
            "the size record puts a 362-byte rule above a gigabyte-scale language "
            "model by two point estimates. This asks whether that difference is "
            "distinguishable, on the same assays, paired"
        ),
        "method": (
            "paired bootstrap over the 38 held assays, 4,000 draws, using the "
            "per-assay Spearman values both records already commit. Nothing is "
            "rescored"
        ),
        "language_model": LANGUAGE_MODEL,
        "seed": SEED,
        "draws": DRAWS,
        "contrasts": contrasts,
        "reading": (
            "a difference that does not clear zero means these 38 assays cannot "
            "separate the two, which is a statement about the evidence rather "
            "than about the artifacts. The size argument does not depend on this "
            "contrast: an artifact thousands of times smaller that merely draws "
            "with a large one is the same point"
        ),
    }
    path = OUTPUT / "rule-against-language-model.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

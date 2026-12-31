"""Optional local ESM-2 wild-type-marginal variant features.

The adapter contains no downloader and makes no network call. Weights are loaded
only from an explicitly configured local directory, with ``local_files_only``
set, so a machine with no cached model fails with a clear message rather than
reaching for the internet.

Nothing here is imported by the ranking path and no shipped model consumes these
features. They are measured, not adopted: on the 0.24 held split the features are
worth +0.0250 global AUC and +0.0321 mean assay Spearman to the mutation head,
and ESM-2 650M scored zero-shot reaches +0.4466 mean per-assay Spearman across
38 assays against the bundled ensemble's +0.5102. The record is in
``validation/head-iteration-0.24/``. This module exists so that the computation
which produced those numbers lives in the package, under test, instead of in a
scratch directory beside it.

Scoring is the standard wild-type-marginal approximation. One forward pass over
the parent gives a distribution at every position, and a substitution scores

    log p(mutant | wild-type context) - log p(wild type | same context)

summed over the substitutions of a variant. Sequences longer than the model's
window are covered by overlapping windows and each position is read from the
window in which it sits most centrally.

Everything except the forward pass is pure stdlib and deterministic, and is
tested against a synthetic distribution table. The forward pass itself is one
function, :func:`load_local_esm2`, which needs the optional extra::

    pip install protein-audit[esm2]

**The torch path is verified.** It was unexecuted through 0.25.4, which every
result said in its ``verification`` block. Weights were then obtained and the
port rescored all 38 held assays against the reference the original trial
recorded with the real model: 38 of 38 agree, worst absolute difference 1.9e-05
against a 0.01 tolerance. That confirms the one thing a synthetic distribution
table can never check, which is that the tokenizer's vocabulary order matches
the residue order read back here.
"""

from __future__ import annotations

import math
import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
WINDOW = 1022
FEATURE_NAMES = (
    "score", "mean_score", "min_score", "wt_logprob", "entropy", "mutant_rank",
)

# The forward pass was unexecuted through 0.25.4 and is now verified. Weights
# were obtained, the port rescored all 38 assays whose per-assay Spearman the
# original trial recorded with the real model, and it reproduced every one of
# them: worst absolute difference 1.9e-05, against a tolerance of 0.01 chosen to
# be tight enough to catch a tokenizer misalignment. That is the check a
# synthetic distribution table cannot perform, because a stub and the module
# agree on residue ordering by construction.
VERIFICATION = {
    "forward_pass_executed_by_the_authors": True,
    "verified_on": "2026-08-13",
    "how": (
        "scripts/verify_esm2_port_0_25.py rescored all 38 held ProteinGym assays with "
        "facebook/esm2_t33_650M_UR50D and compared against the reference the original "
        "trial recorded with the same model"
    ),
    "assays_agreeing": 38,
    "assays_scored": 38,
    "worst_absolute_difference": 1.8652807974028907e-05,
    "tolerance": 0.01,
    "mean_per_assay_spearman": 0.446647,
    "confirms": (
        "the forward pass, the window schedule, the most-central-window rule and the "
        "alignment between the tokenizer's vocabulary order and the residue order this "
        "module reads back; the last of these is what no synthetic table can check"
    ),
    "still_not_claimed": (
        "that these features are part of any shipped model. Nothing on the ranking path "
        "consumes them, and the +0.0250 AUC they are worth was measured and recorded "
        "rather than adopted"
    ),
    "reference": "validation/esm2-port-0.25/esm2-650M-reference.json",
    "result": "validation/esm2-port-0.25/port-verification.json",
}

# A distribution table maps a 1-based parent position to log-probabilities over
# RESIDUES, in that order. This is the only thing the scorer has to produce, and
# it is what makes every feature below testable without a model.
DistributionTable = Mapping[int, Sequence[float]]
Scorer = Callable[[str], DistributionTable]


def parse_mutations(label: str) -> list[tuple[int, str, str]]:
    """Parse ``A123G`` or ``A123G:C45D`` into ``(position, wild, mutant)``.

    Tokens that are not a substitution are skipped rather than raising, which
    matches the upstream landscape files: they carry insertions and synonymous
    markers that this scoring cannot express.
    """

    parsed: list[tuple[int, str, str]] = []
    for token in str(label).split(":"):
        token = token.strip()
        if len(token) >= 3 and token[1:-1].isdigit():
            parsed.append((int(token[1:-1]), token[0].upper(), token[-1].upper()))
    return parsed


def window_starts(length: int, window: int = WINDOW) -> list[int]:
    """Half-overlapping window starts covering a sequence of ``length``.

    The final window is pinned to the end of the sequence so the last residues
    are never read from a window they sit at the very edge of.
    """

    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, window // 2))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def most_central_window(position: int, length: int, window: int = WINDOW) -> int:
    """Which window start a 1-based position should be read from.

    A residue near the edge of its window has less context on one side, so where
    windows overlap the more central reading wins. Ties keep the earlier window,
    matching the ``<`` comparison in the trial.
    """

    best_start = 0
    best_distance = None
    for start in window_starts(length, window):
        if not start < position <= start + min(window, length - start):
            continue
        centre = start + min(window, length - start) / 2.0
        distance = abs(position - centre)
        if best_distance is None or distance < best_distance:
            best_start, best_distance = start, distance
    return best_start


def _entropy(log_probabilities: Sequence[float]) -> float:
    """Normalised entropy of the distribution restricted to the 20 residues.

    The log-probabilities come from a softmax over the model's full vocabulary,
    so restricting to 20 residues means renormalising. Dividing by ``log(20)``
    puts a uniform position at 1.0 and a certain one at 0.0.
    """

    largest = max(log_probabilities)
    weights = [math.exp(value - largest) for value in log_probabilities]
    total = sum(weights)
    entropy = 0.0
    for weight in weights:
        probability = weight / total
        entropy -= probability * math.log(probability + 1e-12)
    return entropy / math.log(len(log_probabilities))


def variant_features(
    parent: str, label: str, table: DistributionTable
) -> dict[str, float] | None:
    """The six features for one variant, or ``None`` when it cannot be scored.

    Returns ``None`` rather than zeros when a substitution names a residue the
    parent does not have at that position, or a position outside it. A variant
    that silently scores 0.0 is indistinguishable from one the model was neutral
    about, and the trial's cached matrix could not tell those apart.
    """

    parsed = parse_mutations(label)
    if not parsed:
        return None
    deltas: list[float] = []
    natives: list[float] = []
    entropies: list[float] = []
    ranks: list[float] = []
    for position, wild, mutant in parsed:
        row = table.get(position)
        if row is None or not 1 <= position <= len(parent) or parent[position - 1] != wild:
            return None
        if mutant not in RESIDUES or wild not in RESIDUES:
            return None
        if len(row) != len(RESIDUES):
            raise ValueError(
                f"distribution row for position {position} has {len(row)} entries, "
                f"expected {len(RESIDUES)}"
            )
        mutant_logprob = float(row[RESIDUES.index(mutant)])
        native_logprob = float(row[RESIDUES.index(wild)])
        deltas.append(mutant_logprob - native_logprob)
        natives.append(native_logprob)
        entropies.append(_entropy(row))
        better = sum(1 for value in row if float(value) > mutant_logprob)
        ranks.append(1.0 - better / (len(RESIDUES) - 1))
    return {
        "score": sum(deltas),
        "mean_score": sum(deltas) / len(deltas),
        "min_score": min(deltas),
        "wt_logprob": sum(natives) / len(natives),
        "entropy": sum(entropies) / len(entropies),
        "mutant_rank": sum(ranks) / len(ranks),
    }


def score_variants(
    parent: str, labels: Sequence[str], scorer: Scorer
) -> list[dict[str, float] | None]:
    """One forward pass over the parent, then every variant read off the table."""

    if not parent or set(parent) - set(RESIDUES):
        raise ValueError("parent must be a canonical amino-acid sequence")
    table = scorer(parent)
    return [variant_features(parent, label, table) for label in labels]


def load_local_esm2(
    model_path: str | Path, *, threads: int = 1
) -> Scorer:
    """Build a scorer from locally cached ESM-2 weights.

    ``model_path`` is a local directory holding the model, never a hub name: the
    call sets ``local_files_only`` so a missing cache is an error rather than a
    download. ``threads`` defaults to 1 so a run is reproducible rather than
    fast; the trial used every core because it was scoring 600,000 rows.

    This is the only function in the module that needs the optional extra, and
    the only one that is not exercised by the test suite.
    """

    directory = Path(model_path)
    if not directory.is_dir():
        raise ValueError(f"ESM-2 model directory does not exist: {directory}")
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ESM-2 features require the optional 'esm2' dependencies: "
            "install protein-audit[esm2]"
        ) from exc

    resolved = str(directory.resolve())
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(resolved, local_files_only=True)
    model.eval()
    torch.set_num_threads(max(1, int(threads)))
    residue_ids = [tokenizer.convert_tokens_to_ids(residue) for residue in RESIDUES]

    def scorer(parent: str) -> dict[int, list[float]]:
        table: dict[int, list[float]] = {}
        chosen: dict[int, int] = {}
        for start in window_starts(len(parent)):
            chunk = parent[start : start + WINDOW]
            encoded = tokenizer(chunk, return_tensors="pt")
            with torch.no_grad():
                logits = model(**encoded).logits[0]
            log_probabilities = torch.log_softmax(logits, dim=-1)
            for offset in range(len(chunk)):
                position = start + offset + 1
                if chosen.get(position) is not None and chosen[position] != start:
                    continue
                if most_central_window(position, len(parent)) != start:
                    continue
                chosen[position] = start
                row = log_probabilities[offset + 1]
                table[position] = [float(row[index]) for index in residue_ids]
        return table

    return scorer


def esm2_variant_features(
    parent: str,
    labels: Sequence[str],
    model_path: str | Path,
    *,
    threads: int = 1,
) -> dict[str, Any]:
    """Features for every label, with the abstentions counted rather than hidden."""

    results = score_variants(parent, labels, load_local_esm2(model_path, threads=threads))
    scored = sum(1 for item in results if item is not None)
    return {
        "schema_version": "protein-audit-esm2-variant-features/1.1",
        "verification": dict(VERIFICATION),
        "model": DEFAULT_MODEL_NAME,
        "model_path": str(Path(model_path).resolve()),
        "feature_names": list(FEATURE_NAMES),
        "parent_length": len(parent),
        "parent_sha256": hashlib.sha256(parent.encode('ascii')).hexdigest(),
        "variant_count": len(labels),
        "scored_count": scored,
        "abstained_count": len(labels) - scored,
        "features": [
            {"mutation": label, "features": item}
            for label, item in zip(labels, results, strict=True)
        ],
        "claim_limit": (
            "zero-shot language-model marginals over a parent; not an activity, "
            "binding or expression prediction, and not consumed by any shipped "
            "ranking model. The forward pass is verified against the reference; see "
            "the verification block"
        ),
    }

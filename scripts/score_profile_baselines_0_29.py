"""Score the profile baselines, so the analysis reproduces without the profiles.

The MSA profiles are a 4.7 MB untracked intermediate, regenerable from Swiss-Prot
but not in version control. The campaign benchmark handles this by committing
DDGun's per-variant scores and reading them from a table, so the benchmark itself
runs from the repository with nothing but the standard library. This does the
same for the profile baselines.

**The profiles are verified before they are read.** Each one's SHA-256 is in the
committed manifest, and a profile that does not match is a different alignment -
which would silently produce different scores rather than fail. A regenerated
profile that disagrees with the manifest stops the run.

All three pseudocounts are scored and committed together, so the sensitivity
check in the analysis needs the profiles no more than the primary result does.

Run with::

    PYTHONPATH=src python scripts/score_profile_baselines_0_29.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "validation" / "campaign-retrospective-0.27"
PROFILES = CAMPAIGN / "ddgun-profiles"
MANIFEST = PROFILES / "profile-manifest.json"
DDGUN_SCORES = CAMPAIGN / "ddgun-scores.json"
OUTPUT = ROOT / "validation" / "profile-baselines-0.29"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PSEUDOCOUNTS = (0.001, 0.01, 0.05)
ARMS = ("profile_consensus", "profile_wt_rarity", "profile_site_entropy")


def log(message: str) -> None:
    print(message, flush=True)


def _verified_profile(accession: str, expected: str) -> Path:
    path = PROFILES / f"{accession}.profile"
    if not path.is_file():
        raise SystemExit(
            f"{path} is missing; regenerate with "
            "scripts/build_ddgun_profiles_0_27.py (needs pyhmmer and Swiss-Prot)"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(
            f"{path} does not match the committed manifest ({digest} against "
            f"{expected}); a different alignment would score differently without "
            "failing, so this stops rather than continuing"
        )
    return path


def _read_profile(path: Path) -> dict[int, dict[str, Any]]:
    """One column per position: renormalised frequencies over the 20 residues.

    The profiles are weighted frequencies over the whole alignment, so a column
    where most sequences have no residue sums well below one - the N-terminal
    columns of a typical profile sum to 0.03. Renormalising over the twenty amino
    acids makes each column a distribution over what is actually aligned there,
    which is what a frequency argument needs. A column with no residue mass at
    all yields nothing rather than a uniform guess.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split()
    index = {aa: header.index(aa) for aa in AMINO_ACIDS}
    seq_at = header.index("SEQ")
    columns: dict[int, dict[str, Any]] = {}
    for line in lines[1:]:
        fields = line.split()
        if len(fields) <= seq_at:
            continue
        raw = {aa: float(fields[index[aa]]) for aa in AMINO_ACIDS}
        mass = sum(raw.values())
        columns[int(fields[0])] = {
            "wild_type": fields[seq_at],
            "frequencies": (
                {aa: value / mass for aa, value in raw.items()} if mass > 0 else None
            ),
        }
    return columns


def _arm_values(
    frequencies: dict[str, float], wild: str, mutant: str, alpha: float
) -> dict[str, float]:
    smoothed = {
        aa: (value + alpha) / (1.0 + 20.0 * alpha)
        for aa, value in frequencies.items()
    }
    return {
        "profile_consensus": math.log(smoothed[mutant] / smoothed[wild]),
        "profile_wt_rarity": -smoothed[wild],
        "profile_site_entropy": -sum(
            value * math.log(value) for value in smoothed.values() if value > 0
        ),
    }


def main() -> int:
    for path in (MANIFEST, DDGUN_SCORES):
        if not path.is_file():
            raise SystemExit(f"{path} not found")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["parents"]
    variants = json.loads(DDGUN_SCORES.read_text(encoding="utf-8"))["scores"]

    cache: dict[str, dict[int, dict[str, Any]]] = {}
    scores: dict[str, dict[str, dict[str, float]]] = {
        str(alpha): {} for alpha in PSEUDOCOUNTS
    }
    abstained = {"no_profile": 0, "no_column": 0, "no_mass": 0, "wild_type_mismatch": 0}

    for key, entry in sorted(variants.items()):
        accession = entry["accession"]
        if accession not in cache:
            record = manifest.get(accession)
            if record is None:
                abstained["no_profile"] += 1
                continue
            cache[accession] = _read_profile(
                _verified_profile(accession, record["sha256"])
            )
        column = cache[accession].get(int(entry["position"]))
        if column is None:
            abstained["no_column"] += 1
            continue
        # The same guard the DDGun run used: a position that does not carry the
        # wild-type residue is a mapping error, and a mapping error does not
        # raise - it scores the wrong site and returns a plausible number.
        if column["wild_type"] != entry["source_aa"]:
            abstained["wild_type_mismatch"] += 1
            continue
        if column["frequencies"] is None:
            abstained["no_mass"] += 1
            continue
        for alpha in PSEUDOCOUNTS:
            scores[str(alpha)][key] = _arm_values(
                column["frequencies"], entry["source_aa"], entry["target_aa"], alpha
            )

    scored = len(scores[str(PSEUDOCOUNTS[1])])
    log(f"  verified {len(cache)} profiles against the manifest")
    log(f"  scored {scored} variants at {len(PSEUDOCOUNTS)} pseudocounts")
    log(f"  abstained: {abstained}")

    payload = {
        "schema_version": "protein-audit-profile-baseline-scores/1.0",
        "method": {
            "name": "independent-site profile baselines",
            "profiles": "the profiles built for the DDGun run, verified by SHA-256 "
                        "against ddgun-profiles/profile-manifest.json",
            "normalisation": "renormalised over the twenty amino acids per column",
            "arms": {
                # Cited by bibliographic detail rather than DOI: these were
                # written offline and an unverified DOI is worse than none,
                # because it looks checkable and sends a reader somewhere else.
                "profile_consensus": "log f(mutant)/f(wild type) - consensus design, "
                                     "Steipe, Schiller, Pluckthun and Steinbacher, "
                                     "J Mol Biol 240:188-192 (1994); Lehmann and "
                                     "Wyss, Curr Opin Biotechnol 12:371-375 (2001)",
                "profile_wt_rarity": "minus the wild-type frequency",
                "profile_site_entropy": "Shannon entropy of the column",
            },
            "direction": "higher is more likely stabilising, as every arm in the "
                         "campaign benchmark is read",
        },
        "variants_scored": scored,
        "abstentions": abstained,
        "pseudocounts": list(PSEUDOCOUNTS),
        "scores_by_pseudocount": scores,
    }
    path = OUTPUT / "profile-baseline-scores.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

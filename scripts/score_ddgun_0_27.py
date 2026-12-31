"""Score every campaign variant with DDGun, once, into a committed table.

DDGun is a published, untrained ΔΔG predictor and the only comparator in this
project measured in the campaign regime. It is also an unmaintained 2021 package
that needs two compatibility shims and a pandas/biopython stack, none of which
belongs anywhere near this package's stdlib-only runtime. So it runs here, once,
and writes a plain JSON table of per-variant predictions that the benchmark
reads with nothing but ``json``.

Three things this has to get right, and each is checked rather than assumed.

**Position convention.** ``ddgun.parse_aa_change`` returns a *zero-based*
position, while ``Profile`` is indexed from one and the scoring functions read
``prof.at[pos, residue]``. Passing the parsed position straight through reads the
neighbouring residue's column and silently returns a different number - on a
synthetic one-hot profile, +1.733 against the correct -2.802, opposite in sign.
Positions are therefore passed one-based, and every call asserts that the
profile's own ``SEQ`` column at that position holds the wild-type residue.

**Sign convention.** DDGun predicts the free energy *of unfolding*, so positive
means stabilising; the FireProtDB column here uses the opposite convention, where
negative is stabilising. That is read off the authors' documentation, whose
worked example prints +0.3 as "Increase" and -0.6 as "Decrease". Reading is not
checking, so the relationship is also measured on parents outside the held split
- data this package's own heads already trained on, so it costs no held
information - and the run fails if the observed sign contradicts the documented
one.

**Profile depth.** These profiles come from Swiss-Prot rather than the UniClust30
the published method uses. Shallow profiles would weaken DDGun and so flatter
this package, which is the wrong direction for a bias. Agreement is therefore
reported split by profile depth, so a reader can see whether the comparison is
depth-limited.

Run with::

    PYTHONPATH=src python scripts/score_ddgun_0_27.py

It needs the ``ddgun`` extra; the runtime does not, and the benchmark reads only
this script's output.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RECORD = ROOT / "validation" / "campaign-retrospective-0.27"
PROFILES = RECORD / "ddgun-profiles"
OUTPUT = RECORD / "ddgun-scores.json"

# From the authors' worked example: +0.3 prints as "Increase", -0.6 as
# "Decrease". DDGun is a free energy of unfolding, so a positive prediction is a
# stabilising one.
DDGUN_POSITIVE_IS_STABILISING = True
# FireProtDB's delta_delta_g column is the other way round, so a correct wiring
# must show DDGun anti-correlated with the measured value.
EXPECTED_SIGN_AGAINST_DELTA_DELTA_G = -1
SHALLOW_PROFILE = 25


def log(message: str) -> None:
    print(message, flush=True)


def _install_pkg_resources_shim() -> None:
    """Supply the one pkg_resources function ddgun uses.

    ``ddgun.ddgun`` imports ``pkg_resources.resource_filename`` at module scope
    to find its own aaindex data files, with a comment from the author saying
    importlib.resources is what they wanted but could not get working. Modern
    setuptools no longer installs pkg_resources by default, and pinning an older
    one drags in vendored dependencies that are not reliably present. So the
    three lines the author wanted are supplied here instead of pinning anything.
    """
    try:
        import pkg_resources  # noqa: F401

        return
    except Exception:  # noqa: BLE001 - a partial import leaves a broken module
        sys.modules.pop("pkg_resources", None)
    import types
    from importlib import resources

    module = types.ModuleType("pkg_resources")
    module.resource_filename = lambda package, name: str(
        resources.files(package).joinpath(name)
    )
    sys.modules["pkg_resources"] = module


def _import_ddgun():
    """Import DDGun through the two shims its age requires."""
    import Bio.PDB.Polypeptide as polypeptide

    if not hasattr(polypeptide, "three_to_one"):
        # Removed in Biopython 1.80; ddgun.funcs_3d still imports it at module
        # scope even though only the structure method uses it.
        from Bio.PDB.Polypeptide import protein_letters_3to1

        polypeptide.three_to_one = lambda residue: protein_letters_3to1[residue.upper()]
    _install_pkg_resources_shim()
    from ddgun.ddgun import ddgun_seq
    from ddgun.profile import Profile

    return ddgun_seq, Profile


def _tied_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None
    a, b = _tied_ranks(left), _tied_ranks(right)
    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    spread_a = sum((x - mean_a) ** 2 for x in a) ** 0.5
    spread_b = sum((y - mean_b) ** 2 for y in b) ** 0.5
    return numerator / (spread_a * spread_b) if spread_a and spread_b else None


def _padded(profile, Profile):
    """Zero rows outside the sequence, so DDGun's window arithmetic works.

    ``potential1`` builds its neighbour window as
    ``range(max(0, p - 2), min(len(prof), p + 3))``, which is zero-based
    arithmetic applied to a one-based index. At position 1 it asks for row 0 and
    raises; at the last position it stops one row short and silently scores the
    wrong window - unpadded, the final two positions of a symmetric test profile
    both returned the value belonging to the last one.

    Adding zero rows at 0 and beyond the end makes both ends behave: an absent
    neighbour contributes nothing, which is the intended meaning, and the window
    becomes symmetric again. Interior positions are untouched - verified
    bit-identical before and after padding.
    """
    import pandas

    table = profile.profile
    length = int(table.index.max())
    blank = {column: 0.0 for column in table.columns}
    if "SEQ" in table.columns:
        blank["SEQ"] = "-"
    extra = pandas.DataFrame(
        [blank, blank, blank], index=pandas.Index([0, length + 1, length + 2], name="POS")
    )
    padded = Profile()
    padded.profile = pandas.concat([table, extra]).sort_index()
    return padded


class _Substitution:
    """What ``extract_SEQscores1`` reads off its first argument."""

    def __init__(self, aa_from: str, aa_to: str, aa_pos: int) -> None:
        self.aa_from, self.aa_to, self.aa_pos = aa_from, aa_to, aa_pos


def main() -> int:
    manifest_path = PROFILES / "profile-manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(
            f"{manifest_path} not found; run scripts/build_ddgun_profiles_0_27.py"
        )
    ddgun_seq, Profile = _import_ddgun()
    import campaign_retrospective_0_27 as benchmark

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = benchmark._load_rows()
    splits = benchmark._family_splits(rows)

    variants: dict[str, dict[str, Any]] = {}
    for endpoint in benchmark.ENDPOINTS:
        for campaign in benchmark._campaigns(rows, splits, endpoint):
            if not benchmark._eligible(campaign, "all", 10):
                continue
            for variant in campaign["variants"]:
                key = f"{campaign['accession']}|{variant['mutation']}"
                variants.setdefault(key, {
                    "accession": campaign["accession"],
                    "mutation": variant["mutation"],
                    "source_aa": variant["source_aa"],
                    "target_aa": variant["target_aa"],
                    "position": int(variant["mutation"][1:-1]),
                    "split": "held" if campaign["split"] == "test" else "not_held",
                })
                variants[key].setdefault("measured", {})[endpoint] = variant["value"]

    log(f"  {len(variants)} distinct variants on {len(manifest['parents'])} parents")

    profiles: dict[str, Any] = {}
    scores: dict[str, Any] = {}
    skipped: dict[str, int] = {}
    for key, variant in sorted(variants.items()):
        accession = variant["accession"]
        if accession not in profiles:
            path = PROFILES / f"{accession}.profile"
            if not path.is_file():
                skipped["no_profile"] = skipped.get("no_profile", 0) + 1
                continue
            loaded = Profile(str(path))
            profiles[accession] = (loaded, _padded(loaded, Profile))
        table_source, profile = profiles[accession]
        position = variant["position"]
        table = table_source.profile
        if position not in table.index:
            skipped["position_outside_profile"] = (
                skipped.get("position_outside_profile", 0) + 1
            )
            continue
        # The guard that makes the one-based convention verifiable rather than
        # assumed: the profile's own sequence column must hold the wild type.
        if str(table.at[position, "SEQ"]) != variant["source_aa"]:
            skipped["wild_type_mismatch"] = skipped.get("wild_type_mismatch", 0) + 1
            continue
        substitution = _Substitution(
            variant["source_aa"], variant["target_aa"], position
        )
        scores[key] = {
            **{k: v for k, v in variant.items() if k != "measured"},
            "ddgun_seq": float(ddgun_seq(substitution, profile)),
            "measured": variant["measured"],
            "profile_depth": manifest["parents"][accession]["sequences_in_profile"],
        }

    log(f"  scored {len(scores)}; skipped {skipped or 'nothing'}")

    # --- the sign check, on parents outside the held split -------------------
    check = [
        entry for entry in scores.values()
        if entry["split"] == "not_held" and "delta_delta_g" in entry["measured"]
    ]
    observed = _spearman(
        [entry["ddgun_seq"] for entry in check],
        [entry["measured"]["delta_delta_g"] for entry in check],
    )
    if observed is None:
        raise SystemExit("not enough non-held variants to verify the sign")
    agrees = (observed < 0) == (EXPECTED_SIGN_AGAINST_DELTA_DELTA_G < 0)
    log(f"  sign check on {len(check)} non-held variants: Spearman "
        f"{observed:+.4f} against measured delta-delta-G "
        f"({'as documented' if agrees else 'CONTRADICTS the documentation'})")
    if not agrees:
        raise SystemExit(
            "DDGun's observed sign contradicts its documentation; the wiring is "
            "wrong and every downstream comparison would be inverted"
        )

    depths = [entry["profile_depth"] for entry in check]
    shallow = [e for e in check if e["profile_depth"] < SHALLOW_PROFILE]
    deep = [e for e in check if e["profile_depth"] >= SHALLOW_PROFILE]
    sensitivity = {
        "shallow": {
            "threshold": SHALLOW_PROFILE,
            "variants": len(shallow),
            "spearman": _spearman(
                [e["ddgun_seq"] for e in shallow],
                [e["measured"]["delta_delta_g"] for e in shallow],
            ),
        },
        "deep": {
            "variants": len(deep),
            "spearman": _spearman(
                [e["ddgun_seq"] for e in deep],
                [e["measured"]["delta_delta_g"] for e in deep],
            ),
        },
    }
    for name, entry in sensitivity.items():
        value = entry["spearman"]
        log(f"    {name:8s} profiles: {entry['variants']:>4d} variants, Spearman "
            f"{value:+.4f}" if value is not None else f"    {name}: too few")

    payload = {
        "schema_version": "protein-audit-ddgun-scores/1.0",
        "method": {
            "name": "DDGun (sequence)",
            "citation": "Montanucci et al., BMC Bioinformatics 2019, "
                        "doi:10.1186/s12859-019-2923-1",
            "package": "ddgun 0.0.2 (PyPI, MIT)",
            "profiles": "phmmer against Swiss-Prot; see ddgun-profiles/",
        },
        "conventions": {
            "ddgun_output": "free energy of unfolding; positive is stabilising",
            "fireprotdb_delta_delta_g": "negative is stabilising",
            "expected_sign_against_delta_delta_g": EXPECTED_SIGN_AGAINST_DELTA_DELTA_G,
            "position_passed_to_ddgun": (
                "one-based. parse_aa_change returns zero-based, but Profile is "
                "indexed from one; every call asserts the profile SEQ column "
                "holds the wild-type residue at that position"
            ),
        },
        "sign_check": {
            "scope": "parents outside the held split only",
            "variants": len(check),
            "spearman_against_delta_delta_g": observed,
            "agrees_with_documentation": agrees,
        },
        "profile_depth_sensitivity": sensitivity,
        "profile_depth": {
            "minimum": min(depths), "maximum": max(depths),
            "median": statistics.median(depths),
        },
        "skipped": skipped,
        "scores": scores,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

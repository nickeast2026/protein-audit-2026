"""Generate the modern-comparator record from its payloads.

Six tables, none of them typed. The same reason the supplementary's tables are
generated: a table nobody can proofread after a rerun should not be maintained by
hand.

Run with::

    PYTHONPATH=src python scripts/build_modern_comparator_record.py [--check]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "validation" / "modern-comparators-0.30"
TARGET = RECORD / "MODERN_COMPARATORS.md"

MINUS = "−"
LABEL = {
    "prostata": "PROSTATA", "ddgun_seq": "DDGun",
    "mutation_stability": "Protein Audit ΔΔG head",
    "mutation_fitness": "Protein Audit fitness head",
    "blosum62": "BLOSUM62", "hydrophobicity_shift": "hydrophobicity conservatism",
    "random_baseline": "random (self-check)",
}
ORDER = ("prostata", "ddgun_seq", "mutation_fitness", "mutation_stability",
         "blosum62", "hydrophobicity_shift", "random_baseline")


def log(message: str) -> None:
    print(message, flush=True)


def signed(value: float, places: int = 3) -> str:
    return f"{value:+.{places}f}".replace("-", MINUS)


def estimate(block: dict[str, Any]) -> str:
    text = (f"{signed(block['mean'])} "
            f"[{signed(block['interval_95'][0])}, {signed(block['interval_95'][1])}]")
    return f"**{text}**" if block["distinguishable_from_zero"] else text


def build() -> str:
    analysis = json.loads((RECORD / "modern-comparators.json").read_text("utf-8"))
    provenance = json.loads((RECORD / "comparator-provenance.json").read_text("utf-8"))
    scores = json.loads((RECORD / "modern-comparator-scores.json").read_text("utf-8"))
    clean = analysis["scopes"]["clean"]
    overlap = scores["prostata"]["training_overlap_with_s669"]
    rosetta = scores["rosetta_from_the_rasp_repository"]
    out: list[str] = []
    add = out.append

    add("# A modern supervised predictor does not beat DDGun here either\n")
    add("`scripts/score_modern_comparators_0_30.py` and")
    add("`scripts/modern_comparators_0_30.py` — S669, the existing replication")
    add("corpus, statistics imported from the campaign benchmark, 4,000 draws")
    add("clustered by structure.\n")
    add("The manuscript's likeliest reviewer objection is that its campaign-regime")
    add("finding was established against one untrained comparator and no modern")
    add("supervised stability predictor. This is the attempt to answer that, and the")
    add("first thing it has to say is that **it does not close the objection**: one")
    add("of four priority comparators could be evaluated, on one corpus, at seven")
    add("leakage-clean campaigns.\n")
    add("What it does establish is that the finding survives its one available")
    add("modern test.\n")

    # -- Table A ---------------------------------------------------------
    add("## Table A — what could and could not be run\n")
    add("| Method | Year | Inputs | Structure | Alignment | Status | Leakage |")
    add("|---|---|---|:--:|:--:|---|:--:|")
    for entry in provenance["comparators"]:
        if entry["status"] == "not attempted":
            add(f"| {entry['name']} | — | — | — | — | not attempted | — |")
            continue
        add(
            f"| {entry['name']} | {entry.get('year', '—')} | "
            f"{entry.get('inputs', '—')} | "
            f"{'yes' if entry.get('structure_required') else 'no'} | "
            f"{'yes' if entry.get('alignment_required') else 'no'} | "
            f"{entry['status']} | "
            f"{entry.get('leakage_class', entry.get('would_be_leakage_class_if_run', '—'))} |"
        )
    add("")
    add("ThermoMPNN and RaSP publish test sets and weights but no per-variant")
    add("predictions; ACDC-NN publishes neither. All three need PyTorch, which needs")
    add("more disk than was available and was outside the brief. Rosetta appears in")
    add("the RaSP repository as a column over all 669 S669 variants, and **every one")
    add(f"of the {rosetta['sentinel_999']} rows is the sentinel 999.0** — the file records that the")
    add("calculation was not run rather than its result.\n")

    # -- leakage ---------------------------------------------------------
    add("## The leakage check, computed rather than accepted\n")
    add("PROSTATA ships the training set used for its own S669 experiment, so the")
    add("overlap could be measured instead of read about.\n")
    add("| Level | Training | S669 | Shared |")
    add("|---|---:|---:|---:|")
    add(f"| variants | {overlap['training_rows']:,} | {overlap['s669_variants']} "
        f"| **{overlap['shared_variants']}** |")
    add(f"| chains | {overlap['training_chains']} | {overlap['s669_chains']} "
        f"| **{overlap['shared_chains']}** |")
    add(f"| PDB entries | {overlap['training_pdb_entries']} | "
        f"{overlap['s669_pdb_entries']} | **{overlap['shared_pdb_entries']}** |")
    add("")
    add("Empty at every level, so PROSTATA is **class A, leakage-clean**, on evidence")
    add("rather than on the authors' word. That does not exclude a close sequence")
    add("homologue: identifier-level non-overlap is not redundancy control, and the")
    add("rest rests on the S669 authors' curation.\n")
    add("**The sign was verified, not assumed.** PROSTATA's predictions correlate")
    add(f"with measurement at Spearman "
        f"{scores['prostata']['sign_check']['spearman_against_measured']:+.4f}, so higher means more")
    add("stabilising, which is this project's convention throughout. The trap is")
    add("real: the RaSP repository distributes the same corpus with its experimental")
    add("column negated, exactly, on all 669 variants.\n")

    # -- Table B ---------------------------------------------------------
    add("## Table B — coverage\n")
    add("| Method | Scope | Campaigns complete | Campaigns in scope |")
    add("|---|---|---:|---:|")
    for scope in ("clean", "clean_and_held", "all"):
        block = analysis["scopes"][scope]
        for arm in ("prostata", "ddgun_seq", "mutation_stability"):
            cover = block["coverage"][arm]
            add(f"| {LABEL[arm]} | `{scope}` | {cover['campaigns_complete']} "
                f"| {cover['campaigns_in_scope']} |")
    add("")
    add("Every arm scores every campaign completely, so no paired contrast below is")
    add("computed across different populations.\n")

    # -- Table C ---------------------------------------------------------
    add("## Table C — primary leakage-clean scope\n")
    add(f"S669 `clean`: {clean['campaigns']} campaigns · {clean['chains']} chains · "
        f"{clean['variants']} variants · base rate {clean['base_rate']:.3f}. Bold")
    add("means the interval excludes zero.\n")
    add("| Method | AUC | AUC − 0.5 | Enrichment over chance |")
    add("|---|---:|---:|---:|")
    for arm in ORDER:
        if arm not in clean["arms"]:
            continue
        values = clean["arms"][arm]
        add(f"| {LABEL[arm]} | {values['auc']:.3f} | "
            f"{estimate(values['auc_over_chance'])} | "
            f"{estimate(values['enrichment_over_chance'])} |")
    add("")

    # -- Tables D and E --------------------------------------------------
    for reference, letter, title in (
        ("ddgun_seq", "D", "paired against DDGun"),
        ("mutation_stability", "E", "paired against the Protein Audit ΔΔG head"),
    ):
        add(f"## Table {letter} — {title}\n")
        add("Positive favours PROSTATA.\n")
        add("| Scope | Campaigns paired | ΔAUC | Δ enrichment |")
        add("|---|---:|---:|---:|")
        for scope in ("clean", "clean_and_held", "all"):
            block = analysis["scopes"][scope]["contrasts"][f"prostata_minus_{reference}"]
            auc, enrich = block["auc_over_chance"], block["enrichment_over_chance"]
            add(f"| `{scope}` | {auc['campaigns_paired']} | {estimate(auc)} "
                f"| {estimate(enrich)} |")
        add("")

    # -- reading ---------------------------------------------------------
    contrast = clean["contrasts"]["prostata_minus_ddgun_seq"]
    against_us = clean["contrasts"]["prostata_minus_mutation_stability"]
    add("## What this says\n")
    add("**A 2023 transformer is not distinguishable from DDGun in this regime.**")
    add(f"On the leakage-clean scope PROSTATA minus DDGun is")
    add(f"{estimate(contrast['auc_over_chance'])} on AUC and")
    add(f"{estimate(contrast['enrichment_over_chance'])} on top-quartile")
    add("enrichment. Neither excludes zero, on either metric, and the same holds on")
    add("both wider scopes. Seven campaigns cannot separate them — which is a")
    add("statement about the evidence as much as about the methods — but nothing")
    add("here shows the modern supervised method ahead.\n")
    add("**It does clearly beat this project's own head, on AUC only.** PROSTATA")
    add(f"minus the Protein Audit ΔΔG head is {estimate(against_us['auc_over_chance'])}")
    add("on AUC, which excludes zero, and")
    add(f"{estimate(against_us['enrichment_over_chance'])} on enrichment, which does")
    add("not. That is the manuscript's own metric-disagreement finding appearing")
    add("again, in a comparison it did not contain: a modern method is clearly")
    add("better at ordering the whole list and not distinguishably better at")
    add("choosing the top of it.\n")
    add("**What it cannot settle.** " + analysis["what_this_cannot_answer"] + ".\n")
    add("## Reproduce with\n")
    add("```bash")
    add("PYTHONPATH=src python scripts/score_modern_comparators_0_30.py")
    add("PYTHONPATH=src python scripts/modern_comparators_0_30.py")
    add("PYTHONPATH=src python scripts/build_modern_comparator_record.py")
    add("```\n")
    add("The published files are committed under `source/` with their SHA-256, so")
    add("only the first step ever needs a network, and only with `--refresh`. The")
    add("analysis aborts unless the reference arms reproduce the committed S669")
    add(f"replication exactly; they do, to "
        f"{analysis['reproduces_the_s669_replication']['worst_absolute_difference']:.1e} over "
        f"{analysis['reproduces_the_s669_replication']['compared']} statistics.")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    text = build()
    if arguments.check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else ""
        if current != text:
            raise SystemExit(f"{TARGET.name} is out of date; rebuild it")
        log(f"  {TARGET.name} matches its payloads")
        return 0
    TARGET.write_text(text, encoding="utf-8")
    log(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One entry point that regenerates, or verifies, every committed 0.24 result.

The 0.24 work produced eight result directories from eight separate scripts. Any
one of them is reproducible on its own, but there was no single place that says
what exists, what produced it, what it costs to rebuild, and whether the
committed copy still matches what the code produces today. For a tool whose
argument is its audit trail, that gap matters more than another decimal place.

Three modes:

``--list``
    What exists, what builds it, and roughly how long that takes.
``--verify``
    Re-run only the cheap stages and compare against the committed outputs.
    Reports drift without rebuilding anything expensive.
``--run``
    Rebuild. ``--only`` selects stages; ``--include-slow`` is required for the
    stages measured in tens of minutes, so a full rebuild is never accidental.

Stages that need assets this repository deliberately does not ship -- the ESM-2
features, which need 2.5 GB of downloaded weights -- are listed, marked, and
skipped with their reason rather than failing.

Run with::

    PYTHONPATH=src python scripts/reproduce_0_24.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).parents[1]


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    outputs: tuple[str, ...]
    minutes: int
    summary: str
    slow: bool = False
    requires: str | None = None


STAGES: tuple[Stage, ...] = (
    Stage(
        "split-audit", "audit_split_integrity_0_24.py",
        ("validation/split-audit-0.24/SPLIT_AUDIT.md",
         "validation/split-audit-0.24/split-audit.json"),
        35, "cross-split sequence similarity for every trained head", slow=True,
    ),
    Stage(
        "plate-policy", "benchmark_plate_policies_0_24.py",
        ("validation/plate-policy-benchmark-0.24/PLATE_POLICY_BENCHMARK.md",
         "validation/plate-policy-benchmark-0.24/benchmark-results.json"),
        50, "plate policies against random, BLOSUM62, a single head and rank_profile",
        slow=True,
    ),
    Stage(
        "plate-assembly", "plate_assembly_ablation_0_24.py",
        ("validation/plate-assembly-0.24/PLATE_ASSEMBLY.md",),
        8, "does the 48/24/24 assembly stage earn its place",
    ),
    Stage(
        "multi-family-assembly", "multi_family_assembly_0_24.py",
        ("validation/multi-family-assembly-0.24/MULTI_FAMILY_ASSEMBLY.md",),
        4, "family-aware allocation on 38 genuine families with real outcomes",
    ),
    Stage(
        "evolution-cluster-retrain", "retrain_evolution_cluster_disjoint_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/evolution/evolution-cluster-retrain.json",),
        3, "released evolution ensemble refitted on cluster-disjoint splits",
    ),
    Stage(
        "developability-splits", "cluster_developability_splits_0_24.py",
        ("validation/split-audit-0.24/developability-splits.json",
         "validation/split-audit-0.24/esol-cluster-split-manifest.json",
         "validation/split-audit-0.24/meltome-human-cluster-split-manifest.json"),
        5, "exact cross-split leakage for eSOL and Meltome by clustering, not sampling",
        requires="MMseqs2 (the pure-Python fallback cannot cluster 12,648 sequences)",
    ),
    Stage(
        "remaining-heads-splits", "cluster_remaining_heads_0_24.py",
        ("validation/split-audit-0.24/remaining-heads-splits.json",),
        8, "exact leakage for the five heads that kept their published splits",
        requires="MMseqs2 (the pure-Python fallback cannot cluster 53,676 sequences)",
    ),
    Stage(
        "prospective-97-leakage", "prospective_97_leakage_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "prospective-97-leakage.json",),
        4, "is the 97-construct set the SGC release gates rest on actually held",
        requires="MMseqs2 (the pure-Python fallback cannot cluster 64,807 sequences)",
    ),
    Stage(
        "leaked-head-impact", "leaked_head_impact_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "leaked-head-impact.json",),
        6, "does that leakage inflate the published AUCs, decomposed without retraining",
    ),
    Stage(
        "prospective-97-clean", "prospective_97_clean_auc_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "prospective-97-clean-auc.json",),
        2, "the SGC release gate re-scored with related constructs removed",
    ),
    Stage(
        "esol-trainer-leakage", "esol_trainer_split_leakage_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "esol-trainer-split-leakage.json",),
        1, "leakage in the eSOL split the trainer actually uses, not the audit's",
    ),
    Stage(
        "controlled-developability", "controlled_developability_retrain_0_24.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "controlled-comparison.json",),
        3, "released against cluster-disjoint developability heads on shared rows",
    ),
    Stage(
        "within-plate-signal", "within_plate_signal_0_24.py",
        ("validation/within-plate-0.24/within-plate-signal.json",),
        9, "is the flat within-plate ordering range restriction or missing signal",
    ),
    Stage(
        "within-plate-ordering", "within_plate_ordering_0_24.py",
        ("validation/within-plate-0.24/within-plate-ordering.json",),
        7, "does any selection-time ordering of the purchased 96 beat the shipped one",
    ),
    Stage(
        "second-round", "second_round_validation_0_24.py",
        ("validation/second-round-0.24/second-round-validation.json",),
        11, "ordering the unassayed remainder from wells already run, and its abstentions",
    ),
    Stage(
        "second-round-evidence", "second_round_evidence_0_25.py",
        ("validation/second-round-0.25/second-round-evidence.json",),
        12, "second-round ordering over 456 cases on 38 assays, not five landscapes",
    ),
    Stage(
        "sgc-toronto-spread", "sgc_toronto_refit_spread_0_25.py",
        ("validation/cluster-disjoint-retrain-0.24/developability/"
         "sgc-toronto-refit-spread.json",),
        30, "sixty cluster-disjoint refits, discharging the 48-row flag", slow=True,
    ),
    Stage(
        "second-round-full-corpus", "second_round_full_corpus_0_25.py",
        ("validation/second-round-0.25/second-round-full-corpus.json",),
        75, "second-round ordering across 214 assays, not 38", slow=True,
        requires="the 1.9 GB ProteinGym score archive (fetch_proteingym_scores_0_25.py)",
    ),
    Stage(
        "second-round-calibration", "second_round_calibration_0_25.py",
        ("validation/second-round-0.25/calibration-analysis.json",),
        1, "can the second-round estimate be corrected, or does it carry no signal",
    ),
    Stage(
        "head-to-head-complete", "head_to_head_0_25.py",
        ("validation/head-to-head-0.25/head-to-head.json",),
        6, "97 published scorers on all 38 held assays, complete archive",
        requires="the 1.9 GB ProteinGym score archive (fetch_proteingym_scores_0_25.py)",
    ),
    Stage(
        "head-to-head-stability", "head_to_head_stability_0_25.py",
        ("validation/head-to-head-0.25/rank-stability.json",),
        1, "is the top of that table a real ordering or a coin flip",
    ),
    Stage(
        "zero-shot-blend", "zero_shot_blend_0_25.py",
        ("validation/zero-shot-blend-0.25/zero-shot-blend.json",),
        1, "a zero-shot ranker from the ESM-2 and MSA components already shipped",
        requires="the ESM-2 feature file (an external development asset)",
    ),
    Stage(
        "zero-shot-developed", "zero_shot_developed_0_25.py",
        ("validation/zero-shot-blend-0.25/zero-shot-developed.json",),
        8, "a blend developed on 148 sibling assays, evaluated once on the 38",
        requires="the ESM-2 feature files (external development assets)",
    ),
    Stage(
        "label-convention", "label_convention_0_27.py",
        ("validation/label-convention-0.27/label-convention.json",),
        2, "which prospective label rule, and does any conclusion depend on it",
    ),
    Stage(
        "rp3net-gap", "rp3net_gap_0_27.py",
        ("validation/rp3net-gap-0.27/rp3net-gap.json",),
        2, "is RP3Net actually ahead, and where",
    ),
    Stage(
        "foldindex-discrimination", "foldindex_discrimination_0_26.py",
        ("validation/foldindex-discrimination-0.26/foldindex-discrimination.json",),
        1, "does FoldIndex add anything over the hydrophobicity delta shipped",
    ),
    Stage(
        "propka-discrimination", "propka_discrimination_0_26.py",
        ("validation/propka-discrimination-0.26/propka-discrimination.json",),
        2, "does pKa evidence beat the burial proxy already shipped",
        requires="the propka extra and the ProteinGym AF2 structure archive",
    ),
    Stage(
        "stockholm-ablation", "stockholm_ablation_0_26.py",
        ("validation/stockholm-ablation-0.26/stockholm-ablation.json",),
        2, "does the chance-level SGC Stockholm head earn its ensemble place",
    ),
    Stage(
        "additivity", "additivity_check_0_26.py",
        ("validation/additivity-0.26/additivity.json",),
        1, "is the multi-site score the mean of its singles, and is the biology",
    ),
    Stage(
        "size-vs-score", "size_vs_score_0_26.py",
        ("validation/size-vs-score-0.26/size-vs-score.json",),
        1, "measured artifact size beside measured score",
        requires="the locally cached ESM-2 650M weights",
    ),
    Stage(
        "esm2-worth-it", "esm2_worth_it_0_26.py",
        ("validation/esm2-worth-it-0.26/esm2-worth-it.json",),
        2, "whether the ESM-2 extra changes the plate a user buys, and at what depth",
    ),
    Stage(
        "within-plate-ordering-38", "within_plate_ordering_0_26.py",
        ("validation/within-plate-0.26/within-plate-ordering.json",),
        2, "re-tests the five-landscape within-plate conclusion on 38 assays",
        requires="the ESM-2 feature files (external development assets)",
    ),
    Stage(
        "supervised-vs-rule", "supervised_vs_zero_shot_0_26.py",
        ("validation/supervised-vs-rule-0.26/supervised-vs-rule.json",),
        3, "whether the trained ranker beats a rule once ESM-2 is off the table",
        requires="the ESM-2 feature files (external development assets)",
    ),
    Stage(
        "supervision-ablation", "supervision_ablation_0_25.py",
        ("validation/supervision-ablation-0.25/supervision-ablation.json",),
        15, "what the sibling-assay supervision the published scorers lack is worth",
    ),
    Stage(
        "regime-census", "regime_census_0_24.py",
        ("validation/regime-census-0.24/REGIME_CENSUS.md",),
        5, "how often conservation points the wrong way, across 214 assays",
    ),
    Stage(
        "spearman", "spearman_comparison_0_24.py",
        ("validation/spearman-comparison-0.24/SPEARMAN_COMPARISON.md",),
        6, "per-assay Spearman for every bundled ranker including Protein-Sol",
    ),
    Stage(
        "head-to-head", "head_to_head_0_24.py",
        ("validation/head-to-head-0.24/HEAD_TO_HEAD.md",),
        3, "against 97 published scorers on identical held rows",
    ),
    Stage(
        "gap-diagnosis", "gap_diagnosis_0_24.py",
        ("validation/gap-diagnosis-0.24/gap-diagnosis.json",),
        4, "where the remaining AUC is, and which model family is complementary",
    ),
    Stage(
        "enrichment-reconciliation", "reconcile_enrichment_0_24.py",
        ("validation/enrichment-reconciliation-0.24/reconciliation.json",),
        12, "why the plate harness and the 0.23 comparator disagreed",
    ),
    Stage(
        "esm2-port-verification", "verify_esm2_port_0_25.py",
        ("validation/esm2-port-0.25/port-verification.json",),
        60, "does the ESM-2 port reproduce the trial it was written from", slow=True,
        requires="the esm2 extra and locally cached ESM-2 650M weights (--model-dir)",
    ),
    Stage(
        "ranking-parse-profile", "profile_ranking_parse_0_27.py",
        ("validation/ranking-parse-profile-0.27/RANKING_PARSE_PROFILE.md",
         "validation/ranking-parse-profile-0.27/ranking-parse-profile.json"),
        6, "what the per-row JSON parse in the ranking loop costs at two scales",
        slow=True,
    ),
    Stage(
        "instability-index", "verify_instability_index.py",
        ("validation/instability-index-0.28/INSTABILITY_INDEX.md",
         "validation/instability-index-0.28/instability-verification.json"),
        1, "the instability index against an independent implementation",
        requires="biopython, a development dependency only",
    ),
    Stage(
        "blend-decision", "blend_decision_0_28.py",
        ("validation/blend-preregistration-0.28/BLEND_DECISION.md",
         "validation/blend-preregistration-0.28/blend-decision.json"),
        2, "the pre-registered decision on whether DDGun joins the ranking",
    ),
    Stage(
        "s669-scores", "build_s669_scores_0_28.py",
        ("validation/s669-replication-0.28/s669-scores.json",),
        4, "S669 scored by every arm, for the second-corpus replication",
        requires="the ddgun and profiles extras, Swiss-Prot and RCSB fetches",
    ),
    Stage(
        "s669-replication", "replicate_s669_0_28.py",
        ("validation/s669-replication-0.28/S669_REPLICATION.md",
         "validation/s669-replication-0.28/s669-replication.json"),
        1, "does DDGun still beat this package outside FireProtDB",
    ),
    Stage(
        "held-set-accounting", "audit_held_set_use_0_27.py",
        ("validation/held-set-accounting-0.27/FIREPROTDB_HELD_ACCOUNTING.md",
         "validation/held-set-accounting-0.27/fireprotdb-held-accounting.json"),
        1, "every use of a held split, and which shipped decisions used one",
    ),
    Stage(
        "structure-mapping", "build_structure_mapping_0_27.py",
        ("validation/campaign-retrospective-0.27/structure-mapping.json",),
        4, "campaign variant positions mapped onto experimental structure residues",
        requires="one-time RCSB fetches into assets/structures",
    ),
    Stage(
        "ddgun-profiles", "build_ddgun_profiles_0_27.py",
        ("validation/campaign-retrospective-0.27/ddgun-profiles/profile-manifest.json",),
        3, "MSA profiles for the campaign parents, which DDGun cannot run without",
        requires="the profiles extra (pyhmmer) and a local Swiss-Prot copy",
    ),
    Stage(
        "ddgun-scores", "score_ddgun_0_27.py",
        ("validation/campaign-retrospective-0.27/ddgun-scores.json",),
        2, "DDGun predictions for every campaign variant, scored once",
        requires="the ddgun extra and the profiles from the previous stage",
    ),
    Stage(
        "ddgun3d-scores", "score_ddgun3d_0_27.py",
        ("validation/campaign-retrospective-0.27/ddgun3d-scores.json",),
        6, "DDGun3D predictions, as published and with its indexing corrected",
        requires="the ddgun extra, the structure mapping and the structures",
    ),
    Stage(
        "campaign-retrospective", "campaign_retrospective_0_27.py",
        ("validation/campaign-retrospective-0.27/CAMPAIGN_RETROSPECTIVE.md",
         "validation/campaign-retrospective-0.27/campaign-retrospective.json"),
        3, "does anything rank inside a set a published study already chose to build",
        requires="the prepared FireProtDB/ProTherm table (a development asset)",
    ),
    Stage(
        "head-iteration", "iterate_mutation_head_0_24.py",
        ("validation/head-iteration-0.24/HEAD_ITERATION.md",),
        45, "twenty-one variants of the mutation head", slow=True,
        requires="the ESM-2 feature arrays for all three splits (PROTEIN_AUDIT_ESM_FEATURES)",
    ),
)


from esm2_assets import have_features, have_weights


def log(message: str) -> None:
    print(message, flush=True)


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]



# Files under this tree are generated during development and are far too large to
# commit; every one is excluded by .gitignore. A stage whose script reads one can
# only run where that stage was originally produced.
# The directory name as the scripts spell it. They build the path from separate
# Path components - ROOT / "validation" / "major-upgrade-0.23" / ... - so the
# joined form never appears in the source and matching on it silently matched
# nothing. That is the bug this comment exists to stop being reintroduced.
DEVELOPMENT_TREE = "major-upgrade-0.23"
DEVELOPMENT_ASSETS = (
    "validation/major-upgrade-0.23/evolution/feature-cache.npz",
    "validation/major-upgrade-0.23/evolution/test-predictions.csv.gz",
    "validation/major-upgrade-0.23/baseline/test-predictions.csv.gz",
)


def _missing_development_assets(stage: Stage) -> str:
    """What a stage's own script says it needs, and this checkout does not have."""

    script = ROOT / "scripts" / stage.script
    if not script.is_file():
        return ""
    source = script.read_text(encoding="utf-8", errors="ignore")
    if DEVELOPMENT_TREE not in source:
        return ""
    absent = []
    for asset in DEVELOPMENT_ASSETS:
        path = Path(asset)
        # Both the filename and its parent, because two of the assets share a
        # filename and differ only by directory.
        mentioned = path.name in source and f'"{path.parent.name}"' in source
        if mentioned and not (ROOT / asset).is_file():
            absent.append(asset)
    if not absent:
        return ""
    return f"{', '.join(absent)} (development assets, not shipped)"


def _available(stage: Stage) -> tuple[bool, str]:
    if stage.name in {
        "developability-splits", "remaining-heads-splits", "prospective-97-leakage",
    }:
        from protein_audit.clustering import mmseqs_executable

        if mmseqs_executable() is None:
            return False, f"needs {stage.requires}"
        return True, ""
    if stage.name in {"head-to-head-complete", "second-round-full-corpus"}:
        archive = ROOT / "validation" / "major-upgrade-0.23" / "comparators" / (
            "zero_shot_substitutions_scores.zip")
        if not archive.is_file() or archive.stat().st_size < 1_900_000_000:
            return False, f"needs {stage.requires}"
        return True, ""
    if stage.name == "esm2-port-verification":
        # Needs an argument this driver cannot supply - a --model-dir - so it is
        # always listed and never auto-run. Its record carries the exact
        # invocation instead.
        return False, f"needs {stage.requires}"
    if stage.name == "size-vs-score":
        if not have_weights():
            return False, f"needs {stage.requires}"
        return True, ""
    if stage.name in {
        "head-iteration", "zero-shot-blend", "zero-shot-developed",
        "supervised-vs-rule", "within-plate-ordering-38",
    }:
        splits = (
            ("train", "valid", "test") if stage.name == "head-iteration" else ("test",)
        )
        if not have_features(*splits):
            return False, f"needs {stage.requires}"
    # Derived rather than enumerated. Twice in this file's history a hand-kept set
    # of stage names missed a stage and turned a missing external asset into a
    # traceback partway through a run, so what a stage needs is read from what its
    # script actually references. validation/major-upgrade-0.23 is a 2.9 GB
    # development tree - a 1.1 GB feature cache, a 1.8 GB comparator archive and
    # the prediction dumps - that no release ships and no checkout contains.
    missing = _missing_development_assets(stage)
    if missing:
        return False, f"needs {missing}"
    return True, ""


def command(stage: Stage) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / stage.script)]


def do_list() -> int:
    log(f"{'stage':28s}{'~min':>6s}  {'status':22s}outputs")
    total = 0
    for stage in STAGES:
        ok, reason = _available(stage)
        present = all((ROOT / item).exists() for item in stage.outputs)
        status = "committed" if present else "MISSING"
        if not ok:
            status = "skipped"
        total += stage.minutes
        log(f"{stage.name:28s}{stage.minutes:>6d}  {status:22s}{stage.outputs[0]}")
        if not ok:
            log(f"{'':36s}{reason}")
        for extra in stage.outputs[1:]:
            log(f"{'':36s}{extra}")
    log("")
    log(f"full rebuild is roughly {total} minutes; --run without --include-slow "
        f"does the {sum(1 for s in STAGES if not s.slow)} quick stages only")
    return 0


def do_verify(only: list[str]) -> int:
    """Re-run the cheap stages and report whether committed outputs still match."""

    before = {
        stage.name: {item: _digest(ROOT / item) for item in stage.outputs}
        for stage in STAGES
    }
    drifted: list[str] = []
    checked = 0
    for stage in STAGES:
        if stage.slow or (only and stage.name not in only):
            continue
        ok, reason = _available(stage)
        if not ok:
            log(f"  {stage.name:28s} skipped, {reason}")
            continue
        log(f"  {stage.name:28s} re-running ({stage.minutes} min budget)")
        result = subprocess.run(command(stage), cwd=ROOT, capture_output=True, text=True)
        if result.returncode != 0:
            log(f"    FAILED: {result.stderr.strip().splitlines()[-1:] or result.stdout[-200:]}")
            drifted.append(stage.name)
            continue
        checked += 1
        for item in stage.outputs:
            if _digest(ROOT / item) != before[stage.name][item]:
                log(f"    DRIFT: {item} differs from the committed copy")
                drifted.append(f"{stage.name}:{item}")
    log("")
    if drifted:
        log(f"{len(drifted)} drifted: " + ", ".join(drifted))
        log("a committed result no longer matches what the code produces")
        return 1
    log(f"{checked} cheap stages re-ran and every committed output still matches")
    return 0


def do_run(only: list[str], include_slow: bool) -> int:
    selected = [s for s in STAGES if not only or s.name in only]
    if not selected:
        raise SystemExit("no stage matched --only")
    failures: list[str] = []
    for stage in selected:
        if stage.slow and not include_slow:
            log(f"  {stage.name:28s} skipped, needs --include-slow ({stage.minutes} min)")
            continue
        ok, reason = _available(stage)
        if not ok:
            log(f"  {stage.name:28s} skipped, {reason}")
            continue
        log(f"  {stage.name:28s} running")
        started = time.perf_counter()
        result = subprocess.run(command(stage), cwd=ROOT)
        elapsed = time.perf_counter() - started
        if result.returncode != 0:
            log(f"    FAILED after {elapsed:,.0f}s")
            failures.append(stage.name)
        else:
            log(f"    done in {elapsed:,.0f}s")
    if failures:
        log("failed: " + ", ".join(failures))
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated stage names")
    parser.add_argument("--include-slow", action="store_true")
    options = parser.parse_args()
    if options.list:
        return do_list()
    if options.verify:
        return do_verify([n.strip() for n in options.only.split(",") if n.strip()])
    return do_run(
        [n.strip() for n in options.only.split(",") if n.strip()], options.include_slow
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for fully offline audit runs."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import __version__
from .analysis import analyze_records
from .models import AuditConfig, PanelConfig
from .reporting import write_bundle
from .selection import select_panel
from .sequence import SequenceValidationError, read_fasta
from .validation import OutcomeValidationError, parse_objective, parse_outcomes_csv, validate_selection


def _fixed_position(value: str) -> tuple[int, str]:
    try:
        position_text, residue = value.split(":", maxsplit=1)
        position = int(position_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fixed positions use POSITION:RESIDUE, for example 42:D") from exc
    residue = residue.upper()
    if position < 1 or len(residue) != 1:
        raise argparse.ArgumentTypeError("fixed positions use a positive 1-based position and one residue")
    return position, residue


def _objective(value: str) -> tuple[str, str]:
    try:
        return parse_objective(value)
    except OutcomeValidationError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _plate_endpoint(value: str) -> tuple[str, str, str | None]:
    from .plate_outcomes import parse_endpoint_spec
    try:
        return parse_endpoint_spec(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _optional_count(value: str) -> int | None:
    if value.strip().lower() in {"none", "unlimited"}:
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use a non-negative integer or 'none'") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("use a non-negative integer or 'none'")
    return parsed


def _adaptive_count(value: str) -> int | None | str:
    if value.strip().lower() == "auto":
        return "auto"
    return _optional_count(value)


def _add_audit_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference", type=Path, help="single-record FASTA used for mutation mapping")
    parser.add_argument(
        "--reference-bundle",
        type=Path,
        help="validated local .pa-reference.json bundle; replaces separate reference/function/structure inputs",
    )
    parser.add_argument("--ph", type=float, default=7.0)
    parser.add_argument("--allow-ambiguous", action="store_true")
    parser.add_argument("--panel-size", type=int, default=24)
    parser.add_argument("--cluster-identity", type=float, default=0.90)
    parser.add_argument("--max-high-findings", type=int)
    parser.add_argument("--max-medium-findings", type=int)
    parser.add_argument("--fixed-position", action="append", default=[], type=_fixed_position)
    parser.add_argument(
        "--netsolp-model",
        type=Path,
        help=(
            "local NetSolP ESM12 ONNX file, or a directory containing all five "
            "official quantized checkpoints; no model is downloaded automatically"
        ),
    )
    parser.add_argument(
        "--miniprotein-stability-model", type=Path,
        help="optional replacement for the bundled compact 43--50 residue stability model",
    )
    parser.add_argument(
        "--mutation-stability-model", type=Path,
        help="optional replacement for the bundled FireProtDB single-substitution model",
    )
    parser.add_argument(
        "--mutation-fitness-model", type=Path,
        help="optional replacement for the bundled ProteinGym cross-assay substitution-tolerance model",
    )
    parser.add_argument(
        "--mutation-assay-temperature-c", type=float,
        help="optional assay temperature used by the condition-aware mutation model",
    )
    parser.add_argument(
        "--structure-mutation-results", type=Path,
        help="local JSON/CSV/TSV of precomputed structure-model mutation effects, exact-hash validated",
    )
    parser.add_argument(
        "--structure-fitness-model", type=Path,
        help="optional replacement for the bundled structure-aware ProteinGym substitution model",
    )
    parser.add_argument("--pfam-hmm", type=Path, help="local Pfam-A.hmm database; never downloaded automatically")
    parser.add_argument("--pfam-metadata", type=Path, help="optional small Pfam-A.hmm.dat(.gz) metadata file")
    parser.add_argument("--hmmscan", type=Path, help="local HMMER hmmscan executable")
    parser.add_argument(
        "--interpro-tsv",
        type=Path,
        help="local InterProScan TSV results; imported and sequence-validated without network access",
    )
    parser.add_argument(
        "--evidence-database", type=Path,
        help="local Protein Audit SQLite database of sequence-linked experimental measurements",
    )
    parser.add_argument(
        "--function-library", "--function-pack", dest="function_library",
        type=Path,
        help="local Protein Audit function-library or integrity-checked function-pack JSON",
    )
    parser.add_argument(
        "--functional-annotations",
        type=Path,
        help="local Protein Audit functional-reference JSON (schema 1.0)",
    )
    parser.add_argument("--structure", type=Path, help="local reference structure in PDB or mmCIF format")
    parser.add_argument(
        "--structure-kind",
        choices=["auto", "experimental", "alphafold"],
        default="auto",
    )
    parser.add_argument("--structure-chain", help="PDB chain identifier; best matching chain is used by default")
    parser.add_argument(
        "--ligand-context", type=Path,
        help="local declared ligand/contact-shell JSON; used only as objective-specific evidence",
    )
    parser.add_argument("--evolution-profile", type=Path, help="local compact evolutionary profile for this reference")
    parser.add_argument("--evolution-fitness-model", type=Path, help="optional evolution-aware shortlist model override")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="protein-audit", description="Offline protein design campaign auditing")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)
    analyze = subcommands.add_parser("analyze", help="analyze FASTA candidates and produce an offline audit bundle")
    analyze.add_argument("fasta", type=Path)
    analyze.add_argument("--output", type=Path, default=Path("protein-audit-output"))
    _add_audit_options(analyze)
    validate = subcommands.add_parser(
        "validate",
        help="compare panel selection with local experimental outcomes",
    )
    validate.add_argument("fasta", type=Path)
    validate.add_argument("outcomes", type=Path, help="CSV containing sequence_id and numeric outcomes")
    validate.add_argument(
        "--outcome",
        action="append",
        required=True,
        type=_objective,
        metavar="COLUMN:max|min",
    )
    validate.add_argument("--output", type=Path, default=Path("protein-audit-validation"))
    _add_audit_options(validate)
    calibrate = subcommands.add_parser(
        "calibrate-outcomes",
        help="learn a transparent same-context predictor-to-outcome calibration from completed experiments",
    )
    calibrate.add_argument("summary", type=Path, help="summary.csv from the original screen")
    calibrate.add_argument("outcomes", type=Path, help="CSV with sequence_id and the measured outcome")
    calibrate.add_argument("--predictor", required=True, help="numeric summary.csv column to calibrate")
    calibrate.add_argument("--outcome", required=True, type=_objective, metavar="COLUMN:max|min")
    calibrate.add_argument("--context", required=True, help="assay, host and protocol context for transport checks")
    calibrate.add_argument("--bins", type=int, default=5)
    calibrate.add_argument("--output", type=Path, required=True)
    campaign_model = subcommands.add_parser(
        "train-campaign-model",
        help="learn a same-construct mutation-to-outcome model from one measured campaign",
    )
    campaign_model.add_argument("input", type=Path, help="CSV or CSV.GZ with sequence and outcome columns")
    campaign_model.add_argument("--sequence-column", default="sequence")
    campaign_model.add_argument("--sequence-id-column", default="sequence_id")
    campaign_model.add_argument("--fasta", type=Path, help="FASTA supplying sequences when the table contains sequence IDs")
    campaign_model.add_argument("--outcome", required=True, type=_objective, metavar="COLUMN:max|min")
    campaign_model.add_argument("--context", required=True, help="assay, host and protocol context")
    campaign_model.add_argument("--split-column", default="set")
    campaign_model.add_argument("--validation-column", default="validation")
    campaign_model.add_argument("--output", type=Path, required=True)
    plate_outcomes = subcommands.add_parser(
        "import-plate-outcomes",
        help="validate replicated plate measurements while keeping endpoints separate",
    )
    plate_outcomes.add_argument("input", type=Path, help="CSV with sequence_id and measured endpoints")
    plate_outcomes.add_argument("--summary", type=Path, required=True, help="summary.csv from the source campaign")
    plate_outcomes.add_argument(
        "--endpoint", type=_plate_endpoint, action="append", required=True,
        metavar="COLUMN:max[:UNIT]",
        help="endpoint, beneficial direction and optional unit; repeat for multiple endpoints",
    )
    plate_outcomes.add_argument("--context", required=True, help="expression host, assay and protocol context")
    plate_outcomes.add_argument("--output", type=Path, required=True)
    serve_parser = subcommands.add_parser(
        "serve",
        help="run the local-only browser interface",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.add_argument("--max-upload-mb", type=int, default=10)
    serve_parser.add_argument(
        "--netsolp-model",
        type=Path,
        help="local NetSolP ESM12 ONNX file or five-checkpoint model directory",
    )
    serve_parser.add_argument("--pfam-hmm", type=Path, help="local Pfam-A.hmm database")
    serve_parser.add_argument("--pfam-metadata", type=Path, help="optional local Pfam-A.hmm.dat(.gz)")
    serve_parser.add_argument("--hmmscan", type=Path, help="local HMMER hmmscan executable")
    serve_parser.add_argument("--function-library", "--function-pack", dest="function_library", type=Path, help="local function-library or function-pack JSON")
    function_library = subcommands.add_parser(
        "build-function-library",
        help="combine curated functional-reference JSON files into a targeted local sequence library",
    )
    function_library.add_argument("inputs", nargs="+", type=Path)
    function_library.add_argument("--output", type=Path, required=True)
    function_pack = subcommands.add_parser(
        "build-function-pack",
        help="build an integrity-checked, reusable function pack from functional JSON or reference bundles",
    )
    function_pack.add_argument("inputs", nargs="+", type=Path)
    function_pack.add_argument("--name", required=True)
    function_pack.add_argument("--description", default="")
    function_pack.add_argument("--output", type=Path, required=True)
    evolution_profile = subcommands.add_parser(
        "build-evolution-profile",
        help="compile one local A2M alignment into a compact shortlist profile",
    )
    evolution_profile.add_argument("msa", type=Path)
    evolution_profile.add_argument("--output", type=Path, required=True)
    evolution_profile.add_argument("--start", type=int, default=1, help="1-based position of the A2M query start")
    evolution_profile.add_argument("--source-label", default="user_supplied_local_a2m")
    esm2_features = subcommands.add_parser(
        "esm2-variant-features",
        help="score variants with locally cached ESM-2 weights (optional extra)",
    )
    esm2_features.add_argument("parent", type=Path, help="FASTA holding the parent sequence")
    esm2_features.add_argument(
        "--mutations", type=Path, required=True,
        help="text file of substitution labels, one per line, e.g. A123G or A12G:C45D",
    )
    esm2_features.add_argument(
        "--model-dir", type=Path, required=True,
        help="local directory of cached ESM-2 weights; never downloaded",
    )
    esm2_features.add_argument("--output", type=Path, required=True)
    esm2_features.add_argument(
        "--threads", type=int, default=1,
        help="torch thread count; 1 by default so a run is reproducible",
    )
    next_round = subcommands.add_parser(
        "order-next-round",
        help="order unassayed candidates using outcomes from wells already run",
    )
    next_round.add_argument(
        "candidates", type=Path,
        help="ranked.csv or summary.csv holding every candidate and its evidence",
    )
    next_round.add_argument(
        "--outcomes", type=Path, required=True,
        help="plate-outcomes.csv written by import-plate-outcomes",
    )
    next_round.add_argument(
        "--endpoint", required=True,
        help="measured column to learn from, as COLUMN:max or COLUMN:min",
    )
    next_round.add_argument("--output", type=Path, required=True)
    benchmark = subcommands.add_parser(
        "benchmark-function",
        help="evaluate a function pack against labeled local FASTA sequences",
    )
    benchmark.add_argument("fasta", type=Path)
    benchmark.add_argument("expectations", type=Path, help="CSV with sequence_id and expected_entry_id")
    benchmark.add_argument("--function-pack", type=Path, required=True)
    benchmark.add_argument("--pfam-hmm", type=Path)
    benchmark.add_argument("--pfam-metadata", type=Path)
    benchmark.add_argument("--hmmscan", type=Path)
    benchmark.add_argument("--output", type=Path, default=Path("protein-audit-function-benchmark"))
    screen = subcommands.add_parser(
        "screen",
        help="memory-bounded audit of large unlabeled FASTA collections into JSONL and CSV",
    )
    screen.add_argument("fasta", type=Path, nargs="?", help="FASTA input; omit when using --campaign-manifest")
    screen.add_argument(
        "--campaign-manifest", type=Path,
        help="multi-source/backbone campaign manifest with optional per-source parents and structures",
    )
    screen.add_argument("--output", type=Path, default=Path("protein-audit-screen"))
    screen.add_argument("--ph", type=float, default=7.0)
    screen.add_argument("--allow-ambiguous", action="store_true")
    screen.add_argument(
        "--reference", type=Path,
        help="optional single parent/reference FASTA for mutation effects; unrelated regions remain reference-free",
    )
    screen.add_argument("--netsolp-model", type=Path)
    screen.add_argument("--miniprotein-stability-model", type=Path)
    screen.add_argument("--developability-model", type=Path, help="optional override for the bundled compact prescreen model")
    screen.add_argument("--mutation-stability-model", type=Path)
    screen.add_argument("--mutation-fitness-model", type=Path)
    screen.add_argument("--mutation-assay-temperature-c", type=float)
    screen.add_argument("--structure-mutation-results", type=Path)
    screen.add_argument("--structure-fitness-model", type=Path)
    screen.add_argument(
        "--structure", type=Path,
        help="local parent/reference PDB or mmCIF used for structure-aware mutation ranking",
    )
    screen.add_argument(
        "--structure-kind", choices=["auto", "experimental", "alphafold"], default="auto",
    )
    screen.add_argument("--structure-chain", help="parent structure chain; best match is the default")
    screen.add_argument("--ligand-context", type=Path, help="declared ligand/contact-shell JSON")
    screen.add_argument("--evolution-profile", type=Path, help="compact local evolutionary profile for the supplied parent")
    screen.add_argument("--evolution-fitness-model", type=Path)
    screen.add_argument("--pfam-hmm", type=Path)
    screen.add_argument("--pfam-metadata", type=Path)
    screen.add_argument("--hmmscan", type=Path)
    screen.add_argument("--interpro-tsv", type=Path, help="local InterProScan TSV results")
    screen.add_argument("--evidence-database", type=Path, help="local experimental evidence SQLite database")
    screen.add_argument("--function-pack", "--function-library", dest="function_library", type=Path)
    screen.add_argument(
        "--outcome-calibration", type=Path,
        help="same-context calibration pack created by calibrate-outcomes",
    )
    screen.add_argument(
        "--sequence-outcome-model", type=Path,
        help="same-campaign fixed-construct model created by train-campaign-model",
    )
    screen.add_argument(
        "--rank-profile",
        choices=["first-plate", "balanced", "developability", "enzyme-preservation", "cytosolic-expression", "secreted-expression", "mutation-improvement", "folding-stability", "mutation-stability", "learned-outcome"],
        default="first-plate",
        help="transparent goal-specific ordering used to build the purchase plate",
    )
    screen.add_argument(
        "--objective",
        choices=["general-exploratory", "enzyme-activity-preservation", "ligand-binding", "stability", "soluble-production", "interface-design", "mutation-library", "de-novo-library"],
        default="general-exploratory",
        help="scientific campaign objective; controls which evidence is declared active versus informational",
    )
    screen.add_argument(
        "--first-plate-goal",
        choices=["balanced", "activity", "expression", "folding-stability", "function-preservation", "binding"],
        default=None,
        help="first-plate evidence precedence; defaults to the matching --objective policy",
    )
    screen.add_argument(
        "--first-plate-planning", choices=["adaptive", "fixed"], default="adaptive",
        help="adapt allocation and sequence-family cap to the observed library, or retain fixed configured values",
    )
    screen.add_argument(
        "--candidate-metadata", type=Path,
        help="optional CSV of upstream design/structure scores keyed by sequence_id",
    )
    screen.add_argument("--candidate-metadata-id-column", default="sequence_id")
    screen.add_argument(
        "--design-objective", action="append", type=_objective, default=[],
        metavar="COLUMN:max|min",
        help="first-plate upstream objective and beneficial direction; repeat for multiple objectives",
    )
    screen.add_argument("--plate-size", type=int, default=96, help="number of wells per plate, maximum 96")
    screen.add_argument(
        "--plates", type=int, default=1,
        help="number of purchase plates to build from the globally ranked campaign",
    )
    screen.add_argument(
        "--control-id", action="append", default=[],
        help="reserve a plate role for this eligible sequence identifier; repeat for multiple controls",
    )
    screen.add_argument(
        "--uncertainty-slots", type=int,
        help="override adaptive coverage-learning slots with an explicit count",
    )
    screen.add_argument(
        "--plate-strategy", choices=["family-aware", "rank-only"], default="family-aware",
        help="family-aware reserves family coverage and learning roles; rank-only preserves the legacy greedy policy",
    )
    screen.add_argument(
        "--portfolio-policy",
        choices=["pure-exploitation", "balanced", "exploration-heavy"],
        default="balanced",
        help="plate-level exploration preset; explicit slot arguments override the preset",
    )
    screen.add_argument(
        "--family-diversity-slots", type=int,
        help="override adaptive family-diversity slots with an explicit count",
    )
    screen.add_argument(
        "--family-identity", type=float, default=0.50,
        help="minimum whole-sequence similarity used for campaign sequence-family assignment",
    )
    screen.add_argument(
        "--family-candidate-limit", type=int, default=200,
        help="maximum indexed representative candidates verified per family assignment",
    )
    screen.add_argument(
        "--maximum-per-sequence-family", type=_adaptive_count, default="auto", metavar="N|auto|none",
        help="adaptive sequence-family cap; supply an integer to override or none to disable",
    )
    screen.add_argument(
        "--maximum-per-family", type=int,
        help="cap selected candidates sharing the same non-empty predicted family/function label",
    )
    screen.add_argument("--maximum-per-backbone", type=int, help="cap selected candidates from one declared backbone")
    screen.add_argument("--maximum-per-source", type=int, help="cap selected candidates from one declared design/source run")
    screen.add_argument("--minimum-per-backbone", type=int, default=0, help="reserve up to this many diversity-qualified wells per declared backbone")
    screen.add_argument(
        "--production-context",
        choices=["unspecified", "ecoli-cytosolic", "ecoli-periplasmic", "secreted", "membrane"],
        default="unspecified",
        help="intended production route; affects compatibility ordering but is not an automatic hard gate",
    )
    screen.add_argument("--diversity-identity", type=float, default=0.90)
    screen.add_argument(
        "--relax-diversity-to-fill",
        action="store_true",
        help="explicitly admit redundant candidates when needed to fill the requested plate",
    )
    screen.add_argument("--min-length", type=int)
    screen.add_argument(
        "--restrict-positions",
        help=(
            "only screen candidates whose substitutions all fall on these "
            "reference positions: a comma-separated list, or the path to a "
            "ligand-context JSON whose contact and first-shell residues are used. "
            "Requires --reference"
        ),
    )
    screen.add_argument("--max-length", type=int)
    screen.add_argument("--max-high-findings", type=_optional_count, default=0, metavar="N|none")
    screen.add_argument("--max-medium-findings", type=_optional_count, metavar="N|none")
    screen.add_argument("--require-function-evidence", action="store_true")
    screen.add_argument("--require-domain-evidence", action="store_true")
    screen.add_argument(
        "--signal-policy", choices=["any", "require", "exclude"], default="any",
        help="explicit signal gate; the built-in heuristic is triage evidence, not SignalP",
    )
    screen.add_argument(
        "--results-format", choices=["jsonl.gz", "jsonl", "none"], default="jsonl.gz",
        help="complete audit output; use none for summary/ranking/plate only",
    )
    screen.add_argument(
        "--progress-every", type=int, default=100,
        help="print progress after this many sequences; use 0 to disable",
    )
    screen.add_argument(
        "--cheap-shortlist", type=int,
        help="stream the raw library through a cheap disk-backed stage and fully audit only this many candidates",
    )
    screen.add_argument(
        "--prefilter-profile", choices=["general", "soluble-production"], default="general",
        help="declared cheap-stage allocation policy",
    )
    screen.add_argument(
        "--workers", type=int, default=1,
        help="bounded parallel analysis workers; output order remains deterministic",
    )
    screen.add_argument(
        "--resume", action="store_true",
        help="checkpoint and resume a summary-only screen after interruption; requires --results-format none",
    )
    screen.add_argument(
        "--checkpoint-every", type=int, default=1000,
        help="commit resumable progress after this many candidates",
    )
    assets = subcommands.add_parser("assets", help="inspect or explicitly prepare optional local scientific assets")
    asset_commands = assets.add_subparsers(dest="asset_command", required=True)
    asset_commands.add_parser("plan", help="show the storage-light Pfam asset plan")
    asset_status = asset_commands.add_parser("status", help="check whether local Pfam assets are ready")
    asset_status.add_argument("--pfam-hmm", type=Path)
    asset_status.add_argument("--hmmscan", type=Path)
    asset_status.add_argument("--hmmpress", type=Path)
    prepare_pfam = asset_commands.add_parser("prepare-pfam", help="expand and index a user-supplied Pfam-A.hmm.gz")
    prepare_pfam.add_argument("archive", type=Path)
    prepare_pfam.add_argument("--output-dir", type=Path, required=True)
    prepare_pfam.add_argument("--hmmpress", type=Path)
    prepare_pfam.add_argument("--sha256")
    evidence_db = subcommands.add_parser(
        "evidence-db", help="build, extend and inspect a local sequence-linked experimental database"
    )
    evidence_commands = evidence_db.add_subparsers(dest="evidence_command", required=True)
    evidence_build = evidence_commands.add_parser(
        "build", help="build from local UniProt FASTA/TSV exports and optional eSOL tables"
    )
    evidence_build.add_argument("--output", type=Path, required=True)
    evidence_build.add_argument("--uniprot-fasta", type=Path, action="append", default=[])
    evidence_build.add_argument("--uniprot-tsv", type=Path, action="append", default=[])
    evidence_build.add_argument("--esol-quant", type=Path)
    evidence_build.add_argument("--esol-unquant", type=Path)
    evidence_build.add_argument("--append", action="store_true")
    evidence_stats = evidence_commands.add_parser("stats", help="show database coverage and measurement counts")
    evidence_stats.add_argument("database", type=Path)
    evidence_import = evidence_commands.add_parser("import-csv", help="import long-form experimental measurements")
    evidence_import.add_argument("database", type=Path)
    evidence_import.add_argument("input", type=Path)
    evidence_import.add_argument("--source-id", required=True)
    evidence_import.add_argument("--title", required=True)
    evidence_import.add_argument("--url", required=True)
    evidence_import.add_argument("--license", required=True)
    evidence_import.add_argument("--citation", required=True)
    evidence_brenda = evidence_commands.add_parser(
        "import-brenda", help="stream accession-linked kinetics from a locally licensed BRENDA JSON, JSON.GZ or JSON.ZIP archive"
    )
    evidence_brenda.add_argument("database", type=Path)
    evidence_brenda.add_argument("input", type=Path)
    evidence_brenda.add_argument("--source-id", default="brenda_local")
    evidence_brenda.add_argument("--max-records", type=int)
    evidence_sabio = evidence_commands.add_parser(
        "import-sabio", help="import a local SABIO-RK customizable TSV export"
    )
    evidence_sabio.add_argument("database", type=Path)
    evidence_sabio.add_argument("input", type=Path)
    evidence_sabio.add_argument("--source-id", default="sabio_rk_local")
    evidence_sabio.add_argument("--max-records", type=int)
    evidence_proteingym = evidence_commands.add_parser(
        "import-proteingym", help="import one local ProteinGym DMS assay CSV"
    )
    evidence_proteingym.add_argument("database", type=Path)
    evidence_proteingym.add_argument("input", type=Path)
    evidence_proteingym.add_argument("--assay-id", required=True)
    evidence_proteingym.add_argument("--citation", required=True)
    evidence_proteingym.add_argument("--source-id")
    evidence_proteingym.add_argument("--max-records", type=int)
    import_uniprot = subcommands.add_parser(
        "import-uniprot",
        help="convert one locally exported UniProtKB JSON entry into functional-reference JSON",
    )
    import_uniprot.add_argument("input", type=Path)
    import_uniprot.add_argument("--output", type=Path, required=True)
    build_reference = subcommands.add_parser(
        "build-reference",
        help="validate a reference FASTA and optional annotations/structure into one local JSON bundle",
    )
    build_reference.add_argument("reference", type=Path, help="single-record reference FASTA")
    build_reference.add_argument("--functional-annotations", type=Path)
    build_reference.add_argument("--structure", type=Path, help="local reference PDB or mmCIF")
    build_reference.add_argument(
        "--structure-kind",
        choices=["auto", "experimental", "alphafold"],
        default="auto",
    )
    build_reference.add_argument("--structure-chain")
    build_reference.add_argument("--mcsa-curated", type=Path, help="optional local M-CSA curated CSV")
    build_reference.add_argument("--pdb-id", help="PDB identifier corresponding to --structure for M-CSA mapping")
    build_reference.add_argument("--output", type=Path, required=True, help="output .pa-reference.json")
    assisted = subcommands.add_parser("assisted", help="score substitution candidates with local v11 assets")
    assisted.add_argument("fasta", type=Path)
    assisted.add_argument("--reference", type=Path, required=True)
    assisted.add_argument("--structure", type=Path, required=True)
    assisted.add_argument("--alignment", type=Path, required=True)
    assisted.add_argument("--alignment-weights", type=Path)
    assisted.add_argument("--models", type=Path, required=True)
    assisted.add_argument("--endpoint", choices=("activity", "binding", "expression", "stability", "organismal_fitness"), default="activity")
    esm_input = assisted.add_mutually_exclusive_group(required=True)
    esm_input.add_argument("--esm-cache", type=Path)
    esm_input.add_argument("--esm-model-dir", type=Path)
    assisted.add_argument("--output", type=Path, required=True)
    serve_parser.add_argument("--assisted-model-dir", type=Path, help="local reconstructed v11 estimator directory")
    serve_parser.add_argument("--esm2-model-dir", type=Path, help="optional local ESM-2 weights for the Assisted form")
    return parser


def _resolve_restricted_positions(value: str | None) -> frozenset[int] | None:
    """A position list, or a ligand-context manifest to read one out of.

    Accepting the manifest matters more than the convenience: a pocket derived
    from a docking is already written in that format, and asking a user to
    retype forty residue numbers into a flag is asking for a transcription
    error in the one input that decides what gets bought.
    """

    if not value:
        return None
    candidate = Path(value)
    if candidate.is_file():
        payload = json.loads(candidate.read_text(encoding="utf-8-sig"))
        positions: set[int] = set()
        for key in ("contact_residues", "first_shell_residues"):
            for item in payload.get(key, []):
                number = item.get("position") if isinstance(item, dict) else item
                try:
                    positions.add(int(number))
                except (TypeError, ValueError):
                    continue
        if not positions:
            raise SystemExit(
                f"{candidate} declares no contact or first-shell residues"
            )
        return frozenset(positions)
    positions = set()
    for token in str(value).replace(",", " ").split():
        try:
            positions.add(int(token))
        except ValueError:
            raise SystemExit(
                f"--restrict-positions: {token!r} is neither a position nor a file"
            ) from None
    if not positions:
        raise SystemExit("--restrict-positions was given no positions")
    return frozenset(positions)



def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "assisted":
        try:
            from .assisted import evaluate, write_results
            cache = json.loads(args.esm_cache.read_text()) if args.esm_cache else None
            weights = [float(x) for x in args.alignment_weights.read_text().split()] if args.alignment_weights else None
            result = evaluate(args.fasta.read_text(), args.reference.read_text(), args.structure.read_text(),
                              args.alignment.read_text(), args.models, endpoint=args.endpoint, esm_cache=cache,
                              esm_model_dir=args.esm_model_dir, alignment_weights=weights)
            write_results(result, args.output)
            print(f"Scored {result['scored_count']} of {result['candidate_count']} candidates")
            return 0
        except ImportError as exc:
            print(f"Assisted dependencies are unavailable. Install protein-audit[assisted]. {exc}", file=sys.stderr)
            return 2
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.command == "build-evolution-profile":
        try:
            import gzip
            from .evolution import build_weighted_profile, iter_a2m_sequences

            if args.start < 1:
                raise ValueError("--start must be a positive 1-based position")
            with args.msa.open("r", encoding="utf-8") as handle:
                profile = build_weighted_profile(
                    iter_a2m_sequences(handle),
                    full_sequence_start=args.start,
                    source={"kind": args.source_label, "path": args.msa.name},
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            encoded = json.dumps(profile, indent=2, sort_keys=True) + "\n"
            if args.output.suffix.lower() == ".gz":
                with gzip.open(args.output, "wt", encoding="utf-8") as output:
                    output.write(encoded)
            else:
                args.output.write_text(encoded, encoding="utf-8")
            print(json.dumps({
                "output": str(args.output.resolve()),
                "homologue_count": profile["sequence_count"],
                "effective_sequence_count": profile["effective_sequence_count"],
                "position_coverage": profile["sequence_coverage"],
            }, indent=2, sort_keys=True))
            return 0
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "esm2-variant-features":
        try:
            from .esm2 import esm2_variant_features

            records = list(read_fasta(args.parent))
            if len(records) != 1:
                raise ValueError(
                    f"parent FASTA must hold exactly one sequence, found {len(records)}"
                )
            labels = [
                line.strip()
                for line in args.mutations.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not labels:
                raise ValueError("no mutation labels found")
            payload = esm2_variant_features(
                records[0].sequence.upper(), labels, args.model_dir, threads=args.threads,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps({
                "output": str(args.output.resolve()),
                "variant_count": payload["variant_count"],
                "scored_count": payload["scored_count"],
                "abstained_count": payload["abstained_count"],
                "forward_pass_verified_by_the_authors": (
                    payload["verification"]["forward_pass_executed_by_the_authors"]
                ),
                "how_to_discharge_this": payload["verification"]["how_to_discharge_this"],
            }, indent=2, sort_keys=True))
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "order-next-round":
        try:
            from .plate_outcomes import parse_endpoint_spec
            from .second_round import order_next_round

            column, direction, _ = parse_endpoint_spec(args.endpoint)
            with args.candidates.open(encoding="utf-8-sig", newline="") as handle:
                candidates = list(csv.DictReader(handle))
            if not candidates or "sequence_id" not in candidates[0]:
                raise ValueError("candidate CSV must contain sequence_id")
            with args.outcomes.open(encoding="utf-8-sig", newline="") as handle:
                outcome_rows = list(csv.DictReader(handle))
            if not outcome_rows or column not in outcome_rows[0]:
                raise ValueError(f"outcomes CSV has no column {column!r}")
            outcomes: dict[str, float] = {}
            for row in outcome_rows:
                raw = str(row.get(column) or "").strip()
                if raw:
                    outcomes[str(row["sequence_id"])] = float(raw)
            if not outcomes:
                raise ValueError(f"no numeric values in outcomes column {column!r}")
            measured = [row for row in candidates if str(row["sequence_id"]) in outcomes]
            remaining = [row for row in candidates if str(row["sequence_id"]) not in outcomes]
            payload = order_next_round(
                measured, remaining, outcomes=outcomes,
                direction=direction, endpoint_column=column,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            summary = {
                "output": str(args.output.resolve()),
                "status": payload["status"],
                "measured_wells": payload["measured_wells"],
                "candidates_to_order": payload["candidates_to_order"],
            }
            if payload.get("validation"):
                summary["nested_out_of_fold_spearman"] = round(
                    payload["validation"]["nested_out_of_fold_spearman"], 6
                )
            if payload.get("fit_quality"):
                summary["fit_interval_95"] = [
                    round(payload["fit_quality"]["interval_95"]["p2_5"], 6),
                    round(payload["fit_quality"]["interval_95"]["p97_5"], 6),
                ]
            if payload.get("reason"):
                summary["reason"] = payload["reason"]
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if payload["status"] in {
                "ordered", "unvalidated", "unsupported",
            } else 2
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "import-plate-outcomes":
        try:
            from .plate_outcomes import import_plate_outcomes

            outcome = import_plate_outcomes(
                args.input, args.summary, args.output,
                endpoints=args.endpoint, context=args.context,
            )
            print(json.dumps({
                **outcome,
                "csv": str(outcome["csv"].resolve()),
                "json": str(outcome["json"].resolve()),
            }, indent=2, sort_keys=True))
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "calibrate-outcomes":
        try:
            from .calibration import build_outcome_calibration

            outcome_column, direction = args.outcome
            calibration = build_outcome_calibration(
                args.summary, args.outcomes, predictor=args.predictor,
                outcome=outcome_column, direction=direction, context=args.context,
                bin_count=args.bins,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(calibration, indent=2, sort_keys=True) + "\n",
                encoding="utf-8", newline="",
            )
            print(f"Outcome calibration: {args.output.resolve()}")
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "train-campaign-model":
        try:
            from .campaign_model import train_campaign_model

            outcome_column, direction = args.outcome
            model = train_campaign_model(
                args.input, args.output,
                sequence_column=args.sequence_column,
                outcome_column=outcome_column,
                direction=direction,
                context=args.context,
                split_column=args.split_column,
                validation_column=args.validation_column,
                fasta_path=args.fasta,
                sequence_id_column=args.sequence_id_column,
            )
            print(json.dumps({
                "model": str(args.output.resolve()),
                "split_counts": model["split_counts"],
                "held_out_test_metrics": model["held_out_test_metrics"],
                "claim_limit": model["claim_limit"],
            }, indent=2, sort_keys=True))
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "evidence-db":
        try:
            from .evidence_db import (
                connect_evidence_database, database_stats, import_esol_tables,
                import_brenda_json, import_measurements_csv, import_proteingym_csv,
                import_sabio_tsv, import_uniprot_dataset, initialize_evidence_database,
            )

            if args.evidence_command == "stats":
                with connect_evidence_database(args.database) as database:
                    print(json.dumps(database_stats(database), indent=2, sort_keys=True))
                return 0
            if args.evidence_command == "import-csv":
                with connect_evidence_database(args.database, writable=True) as database:
                    initialize_evidence_database(database)
                    outcome = import_measurements_csv(
                        database, args.input, source_id=args.source_id, title=args.title,
                        url=args.url, license_text=args.license, citation=args.citation,
                    )
                    outcome["database"] = str(args.database.resolve())
                    outcome["database_stats"] = database_stats(database)
                    print(json.dumps(outcome, indent=2, sort_keys=True))
                return 0
            if args.evidence_command in {"import-brenda", "import-sabio", "import-proteingym"}:
                with connect_evidence_database(args.database, writable=True) as database:
                    initialize_evidence_database(database)
                    if args.evidence_command == "import-brenda":
                        outcome = import_brenda_json(
                            database, args.input, source_id=args.source_id,
                            max_records=args.max_records,
                        )
                    elif args.evidence_command == "import-sabio":
                        outcome = import_sabio_tsv(
                            database, args.input, source_id=args.source_id,
                            max_records=args.max_records,
                        )
                    else:
                        outcome = import_proteingym_csv(
                            database, args.input, assay_id=args.assay_id,
                            citation=args.citation, source_id=args.source_id,
                            max_records=args.max_records,
                        )
                    outcome["database"] = str(args.database.resolve())
                    outcome["database_stats"] = database_stats(database)
                    print(json.dumps(outcome, indent=2, sort_keys=True))
                return 0
            if args.output.exists() and not args.append:
                raise ValueError(f"output already exists; use --append to extend it: {args.output}")
            if len(args.uniprot_fasta) != len(args.uniprot_tsv):
                raise ValueError("provide one --uniprot-tsv for every --uniprot-fasta")
            if not args.uniprot_fasta and not args.esol_quant:
                raise ValueError("provide at least one UniProt FASTA/TSV pair or --esol-quant")
            with connect_evidence_database(args.output, writable=True) as database:
                initialize_evidence_database(database)
                imports: list[dict[str, object]] = []
                for index, (fasta, annotations) in enumerate(
                    zip(args.uniprot_fasta, args.uniprot_tsv, strict=True), start=1
                ):
                    imports.append({
                        "source": str(fasta),
                        **import_uniprot_dataset(
                            database, fasta, annotations, source_id=f"uniprot_local_{index}"
                        ),
                    })
                if args.esol_quant:
                    imports.append({
                        "source": str(args.esol_quant),
                        **import_esol_tables(database, args.esol_quant, args.esol_unquant),
                    })
                print(json.dumps({
                    "database": str(args.output.resolve()), "imports": imports,
                    "database_stats": database_stats(database),
                }, indent=2, sort_keys=True))
            return 0
        except (OSError, RuntimeError, ValueError, sqlite3.DatabaseError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "screen":
        try:
            from .screening import screen_fasta

            if args.structure and not args.reference:
                raise ValueError("--structure on a large screen requires --reference for exact parent mapping")

            config = AuditConfig(
                ph=args.ph,
                allow_ambiguous=args.allow_ambiguous,
                netsolp_model_path=str(args.netsolp_model) if args.netsolp_model else None,
                miniprotein_stability_model_path=(
                    str(args.miniprotein_stability_model) if args.miniprotein_stability_model else None
                ),
                developability_model_path=(
                    str(args.developability_model) if args.developability_model else None
                ),
                mutation_stability_model_path=(
                    str(args.mutation_stability_model) if args.mutation_stability_model else None
                ),
                mutation_fitness_model_path=(
                    str(args.mutation_fitness_model) if args.mutation_fitness_model else None
                ),
                mutation_assay_temperature_c=args.mutation_assay_temperature_c,
                structure_mutation_results_path=(
                    str(args.structure_mutation_results) if args.structure_mutation_results else None
                ),
                structure_fitness_model_path=(
                    str(args.structure_fitness_model) if args.structure_fitness_model else None
                ),
                structure_path=str(args.structure) if args.structure else None,
                structure_kind=args.structure_kind,
                structure_chain=args.structure_chain,
                ligand_context_path=str(args.ligand_context) if args.ligand_context else None,
                evolution_profile_path=str(args.evolution_profile) if args.evolution_profile else None,
                evolution_fitness_model_path=str(args.evolution_fitness_model) if args.evolution_fitness_model else None,
                pfam_hmm_path=str(args.pfam_hmm) if args.pfam_hmm else None,
                pfam_metadata_path=str(args.pfam_metadata) if args.pfam_metadata else None,
                hmmscan_path=str(args.hmmscan) if args.hmmscan else None,
                interpro_tsv_path=str(args.interpro_tsv) if args.interpro_tsv else None,
                evidence_database_path=str(args.evidence_database) if args.evidence_database else None,
                function_library_path=str(args.function_library) if args.function_library else None,
            )
            if bool(args.fasta) == bool(args.campaign_manifest):
                raise ValueError("provide exactly one FASTA input or --campaign-manifest")
            prepared_campaign = None
            if args.campaign_manifest:
                from .campaign_manifest import prepare_campaign_manifest
                prepared_campaign = prepare_campaign_manifest(
                    args.campaign_manifest, args.output, base_config=config
                )
            screen_input = prepared_campaign.fasta if prepared_campaign is not None else args.fasta
            prefilter_report = None
            prefilter_path = None
            if args.cheap_shortlist:
                from .prefilter import prefilter_fasta
                prefilter_path = Path(args.output) / ".rich-shortlist.fasta"
                prefilter_report = prefilter_fasta(
                    screen_input,
                    prefilter_path,
                    shortlist_size=args.cheap_shortlist,
                    profile=args.prefilter_profile,
                    allow_ambiguous=args.allow_ambiguous,
                    progress=(lambda count, identifier: print(
                        f"Cheap stage processed {count} sequences; latest={identifier}"
                    )),
                    progress_every=max(args.progress_every, 100_000) if args.progress_every else 0,
                )
                (Path(args.output) / "prefilter-report.json").write_text(
                    json.dumps(prefilter_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                screen_input = prefilter_path
            from .campaign import CampaignConfig

            total_capacity = args.plate_size * args.plates
            effective_planning = args.first_plate_planning
            if args.rank_profile != "first-plate" or args.plate_strategy == "rank-only":
                effective_planning = "fixed"
            if args.plate_strategy == "family-aware" and effective_planning == "fixed":
                non_control_capacity = max(0, total_capacity - len(args.control_id))
                family_diversity_slots = (
                    args.family_diversity_slots
                    if args.family_diversity_slots is not None
                    else min(24, total_capacity // 4, non_control_capacity)
                )
                uncertainty_slots = (
                    args.uncertainty_slots
                    if args.uncertainty_slots is not None
                    else min(
                        24 if args.rank_profile == "first-plate" else 12,
                        total_capacity // (4 if args.rank_profile == "first-plate" else 8),
                        max(0, non_control_capacity - family_diversity_slots),
                    )
                )
            elif args.plate_strategy == "family-aware":
                family_diversity_slots = args.family_diversity_slots or 0
                uncertainty_slots = args.uncertainty_slots or 0
            else:
                family_diversity_slots = args.family_diversity_slots or 0
                uncertainty_slots = args.uncertainty_slots or 0
            if args.uncertainty_slots is None:
                if args.portfolio_policy == "pure-exploitation":
                    uncertainty_slots = 0
                elif args.portfolio_policy == "exploration-heavy":
                    # This is a reviewable preset, not a claim that one-third is
                    # universally optimal. Adaptive planning and explicit slot
                    # overrides remain available.
                    uncertainty_slots = min(
                        max(1, total_capacity // 3),
                        max(0, total_capacity - len(args.control_id) - family_diversity_slots),
                    )
            family_cap_overridden = args.maximum_per_sequence_family != "auto"
            maximum_per_sequence_family = (
                6
                if args.maximum_per_sequence_family == "auto" and effective_planning == "fixed"
                else None
                if args.maximum_per_sequence_family == "auto"
                else args.maximum_per_sequence_family
            )
            objective_goal = {
                "general-exploratory": "balanced",
                "enzyme-activity-preservation": "activity",
                "ligand-binding": "binding",
                "stability": "folding-stability",
                "soluble-production": "expression",
                "interface-design": "binding",
                "mutation-library": "balanced",
                "de-novo-library": "balanced",
            }[args.objective]
            effective_first_plate_goal = (
                (args.first_plate_goal or objective_goal)
                if args.rank_profile == "first-plate"
                else "balanced"
            )
            campaign_config = CampaignConfig(
                rank_profile=args.rank_profile,
                portfolio_policy=args.portfolio_policy,
                campaign_objective=args.objective,
                plate_size=args.plate_size,
                plate_count=args.plates,
                diversity_identity=args.diversity_identity,
                relax_diversity_to_fill=args.relax_diversity_to_fill,
                minimum_length=args.min_length,
                maximum_length=args.max_length,
                maximum_high_findings=args.max_high_findings,
                maximum_medium_findings=args.max_medium_findings,
                require_function_evidence=args.require_function_evidence,
                require_domain_evidence=args.require_domain_evidence,
                require_signal=(
                    True if args.signal_policy == "require"
                    else False if args.signal_policy == "exclude"
                    else None
                ),
                production_context=args.production_context,
                control_ids=tuple(args.control_id),
                uncertainty_slots=uncertainty_slots,
                family_diversity_slots=family_diversity_slots,
                family_identity=args.family_identity,
                family_candidate_limit=args.family_candidate_limit,
                maximum_per_sequence_family=maximum_per_sequence_family,
                maximum_per_family=args.maximum_per_family,
                maximum_per_backbone=args.maximum_per_backbone,
                maximum_per_source=args.maximum_per_source,
                minimum_per_backbone=args.minimum_per_backbone,
                outcome_calibration_path=(
                    str(args.outcome_calibration) if args.outcome_calibration else None
                ),
                sequence_outcome_model_path=(
                    str(args.sequence_outcome_model) if args.sequence_outcome_model else None
                ),
                candidate_metadata_path=(
                    str(args.candidate_metadata)
                    if args.candidate_metadata
                    else str(prepared_campaign.provenance)
                    if prepared_campaign is not None and args.design_objective
                    else None
                ),
                candidate_metadata_id_column=args.candidate_metadata_id_column,
                first_plate_objectives=tuple(args.design_objective),
                first_plate_goal=effective_first_plate_goal,
                first_plate_planning=effective_planning,
                first_plate_family_slots_overridden=args.family_diversity_slots is not None,
                first_plate_coverage_slots_overridden=(
                    args.uncertainty_slots is not None
                    or args.portfolio_policy != "balanced"
                ),
                first_plate_family_cap_overridden=family_cap_overridden,
            )
            screen_reference = None
            if args.reference and prepared_campaign is not None:
                raise ValueError("manifest backbones/sources define references; do not also use --reference")
            if args.reference:
                reference_records = read_fasta(args.reference, allow_ambiguous=args.allow_ambiguous)
                if len(reference_records) != 1:
                    raise SequenceValidationError("reference FASTA must contain exactly one record")
                screen_reference = reference_records[0]
            restrict_positions = _resolve_restricted_positions(args.restrict_positions)
            if restrict_positions:
                print(
                    f"Restricting to {len(restrict_positions)} reference "
                    f"positions; candidates mutated elsewhere are not analyzed."
                )
            outcome = screen_fasta(
                screen_input,
                args.output,
                config=config,
                reference=screen_reference,
                campaign_config=campaign_config,
                results_format=args.results_format,
                progress_every=args.progress_every,
                progress=lambda count, identifier: print(f"Processed {count} sequences; latest={identifier}"),
                workers=args.workers,
                resume=args.resume,
                checkpoint_every=args.checkpoint_every,
                restrict_positions=restrict_positions,
                context_resolver=(
                    prepared_campaign.context_resolver if prepared_campaign is not None else None
                ),
                portfolio_resolver=(
                    prepared_campaign.portfolio_resolver if prepared_campaign is not None else None
                ),
            )
            from .campaign_manifest import write_marginal_explanations
            if prepared_campaign is not None:
                from .campaign_manifest import enrich_campaign_csv
                for output_key in ("summary", "ranked", "plate"):
                    output_path = outcome.get(output_key)
                    if output_path:
                        enrich_campaign_csv(Path(output_path), prepared_campaign.provenance)
                run_manifest = json.loads(Path(outcome["manifest"]).read_text(encoding="utf-8"))
                run_manifest["multi_source_campaign"] = prepared_campaign.audit
                run_manifest["outputs"]["campaign_provenance"] = prepared_campaign.provenance.name
                Path(outcome["manifest"]).write_text(
                    json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                prepared_campaign.fasta.unlink(missing_ok=True)
            explanations = Path(args.output) / "selection-explanations.csv"
            write_marginal_explanations(Path(outcome["ranked"]), explanations)
            run_manifest = json.loads(Path(outcome["manifest"]).read_text(encoding="utf-8"))
            run_manifest["outputs"]["selection_explanations"] = explanations.name
            Path(outcome["manifest"]).write_text(
                json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if prefilter_report is not None:
                run_manifest_path = Path(outcome["manifest"])
                run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
                run_manifest["hierarchical_prefilter"] = prefilter_report
                run_manifest["outputs"]["prefilter_report"] = "prefilter-report.json"
                run_manifest_path.write_text(
                    json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                if prefilter_path is not None:
                    prefilter_path.unlink(missing_ok=True)
            print(
                f"Screened {outcome['sequence_count']} unknown sequences "
                f"({outcome['residue_count']} residues) with bounded result memory."
            )
            print(f"Summary: {outcome['summary'].resolve()}")
            if outcome["results"]:
                print(f"Complete results: {outcome['results'].resolve()}")
            print(f"Ranked campaign: {outcome['ranked'].resolve()}")
            if outcome.get("first_plate_plan_summary"):
                print(f"First-plate plan: {outcome['first_plate_plan_summary'].resolve()}")
            print(
                f"Purchase plate: {outcome['plate'].resolve()} "
                f"({outcome['selected_count']} candidates)"
            )
            return 0
        except (OSError, RuntimeError, SequenceValidationError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "benchmark-function":
        try:
            from .benchmark import (
                benchmark_function_pack, load_pack, parse_function_expectations,
                write_function_benchmark,
            )

            records = read_fasta(args.fasta)
            expectations = parse_function_expectations(args.expectations.read_text(encoding="utf-8-sig"))
            result = benchmark_function_pack(
                records,
                expectations,
                load_pack(args.function_pack),
                pfam_hmm_path=str(args.pfam_hmm) if args.pfam_hmm else None,
                pfam_metadata_path=str(args.pfam_metadata) if args.pfam_metadata else None,
                hmmscan_path=str(args.hmmscan) if args.hmmscan else None,
            )
            paths = write_function_benchmark(args.output, result)
            identification = result["function_identification"]
            print(
                f"Function benchmark: {result['sequence_count']} sequences; "
                f"top-1={identification['top1_accuracy']}; top-5={identification['top5_recall']}; "
                f"negative rejection={identification['negative_rejection_rate']}."
            )
            print(f"Report: {paths['html'].resolve()}")
            return 0
        except (OSError, RuntimeError, SequenceValidationError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "build-function-pack":
        try:
            from .function_pack import build_function_pack, function_pack_json

            named_inputs = [
                (str(path), path.read_text(encoding="utf-8-sig"))
                for path in args.inputs
            ]
            pack = build_function_pack(named_inputs, name=args.name, description=args.description)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(function_pack_json(pack), encoding="utf-8", newline="")
            print(f"Function pack: {args.output.resolve()} ({pack['entry_count']} entries)")
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "assets":
        try:
            from .assets import PFAM_ASSET_PLAN, pfam_asset_status, prepare_pfam_archive

            if args.asset_command == "plan":
                print(json.dumps(PFAM_ASSET_PLAN, indent=2, sort_keys=True))
            elif args.asset_command == "status":
                print(json.dumps(pfam_asset_status(
                    str(args.pfam_hmm) if args.pfam_hmm else None,
                    hmmscan_path=str(args.hmmscan) if args.hmmscan else None,
                    hmmpress_path=str(args.hmmpress) if args.hmmpress else None,
                ), indent=2, sort_keys=True))
            else:
                print(json.dumps(prepare_pfam_archive(
                    args.archive,
                    args.output_dir,
                    hmmpress_path=str(args.hmmpress) if args.hmmpress else None,
                    expected_sha256=args.sha256,
                ), indent=2, sort_keys=True))
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "build-function-library":
        try:
            from .functional import load_functional_asset
            from .sequence_function import build_function_library, function_library_json

            loaded = [
                load_functional_asset(str(path), None)
                for path in args.inputs
            ]
            library = build_function_library([item for item in loaded if item is not None])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(function_library_json(library), encoding="utf-8", newline="")
            print(f"Function library: {args.output.resolve()} ({library['entry_count']} entries)")
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "build-reference":
        try:
            from .reference_bundle import build_reference_bundle, reference_bundle_json

            functional_text = (
                args.functional_annotations.read_text(encoding="utf-8-sig")
                if args.functional_annotations else None
            )
            structure_text = args.structure.read_text(encoding="utf-8-sig") if args.structure else None
            mcsa_report = None
            if args.mcsa_curated:
                if not functional_text or not structure_text or not args.pdb_id:
                    raise ValueError(
                        "--mcsa-curated requires --functional-annotations, --structure and --pdb-id"
                    )
                from .functional import load_functional_asset
                from .mcsa import enrich_functional_asset_with_mcsa

                functional_asset = load_functional_asset(None, functional_text)
                functional_asset, mcsa_report = enrich_functional_asset_with_mcsa(
                    functional_asset,
                    structure_text,
                    args.mcsa_curated.read_text(encoding="utf-8-sig"),
                    pdb_id=args.pdb_id,
                    structure_chain=args.structure_chain,
                )
                functional_text = json.dumps(functional_asset, indent=2, sort_keys=True) + "\n"
            bundle = build_reference_bundle(
                args.reference.read_text(encoding="utf-8-sig"),
                functional_annotations_text=functional_text,
                structure_text=structure_text,
                structure_kind=args.structure_kind,
                structure_chain=args.structure_chain,
                source_names={
                    "reference": str(args.reference),
                    "functional_annotations": str(args.functional_annotations) if args.functional_annotations else "",
                    "structure": str(args.structure) if args.structure else "",
                },
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(reference_bundle_json(bundle), encoding="utf-8", newline="")
            validation = (bundle.get("structure") or {}).get("validation")
            print(f"Reference bundle: {args.output.resolve()}")
            print(
                "Included: reference"
                f"; functional annotations={'yes' if functional_text else 'no'}"
                f"; structure={'yes' if structure_text else 'no'}"
            )
            if validation:
                print(
                    f"Structure mapping: {validation['mapped_coverage']:.1%} coverage; "
                    f"{validation['mapped_identity']:.1%} identity."
                )
            if mcsa_report:
                print(
                    f"M-CSA mapping: {mcsa_report['sites_added']} sites; "
                    f"{mcsa_report['mapped_residues']} residues mapped; "
                    f"{len(mcsa_report['unmapped_residues'])} residues skipped."
                )
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "import-uniprot":
        try:
            from .uniprot import convert_uniprot_json_text

            converted = convert_uniprot_json_text(args.input.read_text(encoding="utf-8-sig"))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(converted, encoding="utf-8", newline="")
            print(f"Functional reference: {args.output.resolve()}")
            return 0
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.command == "serve":
        try:
            if not 1 <= args.port <= 65535:
                raise ValueError("port must be between 1 and 65535")
            if args.max_upload_mb < 1:
                raise ValueError("max-upload-mb must be positive")
            from .web import serve

            serve(
                args.host,
                args.port,
                args.max_upload_mb * 1024 * 1024,
                netsolp_model_path=str(args.netsolp_model) if args.netsolp_model else None,
                pfam_hmm_path=str(args.pfam_hmm) if args.pfam_hmm else None,
                pfam_metadata_path=str(args.pfam_metadata) if args.pfam_metadata else None,
                hmmscan_path=str(args.hmmscan) if args.hmmscan else None,
                function_library_path=str(args.function_library) if args.function_library else None,
                assisted_model_path=str(args.assisted_model_dir) if args.assisted_model_dir else None,
                esm2_model_path=str(args.esm2_model_dir) if args.esm2_model_dir else None,
            )
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    try:
        bundled_reference = None
        if args.reference_bundle:
            if args.reference or args.functional_annotations or args.structure or args.structure_chain:
                raise ValueError(
                    "--reference-bundle cannot be combined with --reference, --functional-annotations, "
                    "--structure or --structure-chain"
                )
            from .reference_bundle import load_reference_bundle

            bundled_reference = load_reference_bundle(args.reference_bundle)
        audit_config = AuditConfig(
            ph=args.ph,
            allow_ambiguous=args.allow_ambiguous,
            netsolp_model_path=str(args.netsolp_model) if args.netsolp_model else None,
            miniprotein_stability_model_path=(
                str(args.miniprotein_stability_model) if args.miniprotein_stability_model else None
            ),
            mutation_stability_model_path=(
                str(args.mutation_stability_model) if args.mutation_stability_model else None
            ),
            mutation_fitness_model_path=(
                str(args.mutation_fitness_model) if args.mutation_fitness_model else None
            ),
            mutation_assay_temperature_c=args.mutation_assay_temperature_c,
            structure_mutation_results_path=(
                str(args.structure_mutation_results) if args.structure_mutation_results else None
            ),
            structure_fitness_model_path=(
                str(args.structure_fitness_model) if args.structure_fitness_model else None
            ),
            pfam_hmm_path=str(args.pfam_hmm) if args.pfam_hmm else None,
            pfam_metadata_path=str(args.pfam_metadata) if args.pfam_metadata else None,
            hmmscan_path=str(args.hmmscan) if args.hmmscan else None,
            interpro_tsv_path=str(args.interpro_tsv) if args.interpro_tsv else None,
            evidence_database_path=str(args.evidence_database) if args.evidence_database else None,
            function_library_path=str(args.function_library) if args.function_library else None,
            reference_bundle_path=str(args.reference_bundle) if args.reference_bundle else None,
            functional_annotations_path=(
                str(args.functional_annotations) if args.functional_annotations else None
            ),
            functional_annotations_data=(
                bundled_reference.functional_annotations_data if bundled_reference else None
            ),
            structure_path=str(args.structure) if args.structure else None,
            structure_data=bundled_reference.structure_data if bundled_reference else None,
            structure_kind=(bundled_reference.structure_kind if bundled_reference else args.structure_kind),
            structure_chain=(bundled_reference.structure_chain if bundled_reference else args.structure_chain),
            ligand_context_path=str(args.ligand_context) if args.ligand_context else None,
            evolution_profile_path=str(args.evolution_profile) if args.evolution_profile else None,
            evolution_fitness_model_path=str(args.evolution_fitness_model) if args.evolution_fitness_model else None,
        )
        records = read_fasta(args.fasta, allow_ambiguous=args.allow_ambiguous)
        reference = bundled_reference.reference if bundled_reference else None
        if args.reference and bundled_reference is None:
            reference_records = read_fasta(args.reference, allow_ambiguous=args.allow_ambiguous)
            if len(reference_records) != 1:
                raise SequenceValidationError("reference FASTA must contain exactly one record")
            reference = reference_records[0]
        results = analyze_records(records, config=audit_config, reference=reference)
        panel_config = PanelConfig(
            size=args.panel_size,
            cluster_identity=args.cluster_identity,
            maximum_high_findings=args.max_high_findings,
            maximum_medium_findings=args.max_medium_findings,
            fixed_positions=dict(args.fixed_position),
        )
        selection = select_panel(results, panel_config)
        paths = write_bundle(
            args.output,
            results,
            audit_config=audit_config,
            panel_config=panel_config,
            selection=selection,
        )
        if args.command == "validate":
            objectives = dict(args.outcome)
            if len(objectives) != len(args.outcome):
                raise OutcomeValidationError("each outcome column may be specified only once")
            outcome_rows = parse_outcomes_csv(args.outcomes.read_text(encoding="utf-8-sig"))
            validation = validate_selection(results, selection, outcome_rows, objectives)
            validation_path = args.output / "validation.json"
            validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True), encoding="utf-8")
            print(
                f"Validated {len(selection.selected_ids)} selected candidates against "
                f"{validation['matched_sequence_count']} matched outcome rows."
            )
            print(f"Validation: {validation_path.resolve()}")
            return 0
    except (OSError, RuntimeError, SequenceValidationError, OutcomeValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Analyzed {len(records)} sequences; selected {len(selection.selected_ids)} candidates.")
    print(f"Report: {paths['report'].resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

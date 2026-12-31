"""Optional offline Pfam/HMMER adapter with threshold-crossing counterfactuals."""

from __future__ import annotations

import gzip
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .models import Annotation, Finding, MetricResult, SequenceRecord


def parse_pfam_hmm_metadata(path: str | Path) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] = {}
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("NAME  "):
                current["name"] = line[6:].strip()
            elif line.startswith("ACC   "):
                current["accession"] = line[6:].strip().split(".", 1)[0]
            elif line.startswith("DESC  "):
                current["description"] = line[6:].strip()
            elif line.startswith("GA    "):
                values = line[6:].replace(";", "").split()
                if len(values) >= 2:
                    current["sequence_ga"] = float(values[0])
                    current["domain_ga"] = float(values[1])
            elif line == "//":
                accession = current.get("accession")
                if accession:
                    metadata[accession] = current
                current = {}
    if not metadata:
        raise ValueError("Pfam HMM file contains no parseable ACC/GA records")
    return metadata


def parse_pfam_dat_metadata(path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse the small Pfam-A.hmm.dat(.gz) companion metadata file."""
    metadata: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] = {}
    source = Path(path)
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    with opener(source, "rt", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("#=GF ID"):
                current["name"] = line[7:].strip()
            elif line.startswith("#=GF AC"):
                current["accession"] = line[7:].strip().rstrip(";").split(".", 1)[0]
            elif line.startswith("#=GF DE"):
                current["description"] = line[7:].strip()
            elif line.startswith("#=GF GA"):
                values = line[7:].replace(";", "").split()
                if len(values) >= 2:
                    current["sequence_ga"] = float(values[0])
                    current["domain_ga"] = float(values[1])
            elif line.startswith("#=GF TP"):
                current["model_type"] = line[7:].strip()
            elif line.startswith("#=GF ML"):
                value = line[7:].strip()
                current["model_length"] = int(value) if value.isdigit() else value
            elif line.startswith("#=GF CL"):
                current["clan"] = line[7:].strip().rstrip(";")
            elif line.startswith("#=GF CC"):
                current.setdefault("comments", []).append(line[7:].strip())
            elif line == "//":
                accession = current.get("accession")
                if accession:
                    if current.get("comments"):
                        current["comment"] = " ".join(current.pop("comments"))
                    metadata[accession] = current
                current = {}
    if not metadata:
        raise ValueError("Pfam metadata file contains no parseable family records")
    return metadata


def parse_domtbl(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=22)
        if len(fields) < 22:
            raise ValueError("invalid HMMER domtblout row")
        accession = fields[1].split(".", 1)[0] if fields[1] != "-" else fields[0]
        hits.append(
            {
                "target_name": fields[0],
                "accession": accession,
                "query_name": fields[3],
                "full_evalue": float(fields[6]),
                "full_score": float(fields[7]),
                "domain_conditional_evalue": float(fields[11]),
                "domain_independent_evalue": float(fields[12]),
                "domain_score": float(fields[13]),
                "hmm_from": int(fields[15]),
                "hmm_to": int(fields[16]),
                "alignment_from": int(fields[17]),
                "alignment_to": int(fields[18]),
                "envelope_from": int(fields[19]),
                "envelope_to": int(fields[20]),
                "accuracy": float(fields[21]),
                "description": fields[22] if len(fields) > 22 else "",
            }
        )
    return hits


def _run_hmmscan(
    sequences: dict[str, str],
    pfam_hmm_path: str,
    hmmscan_path: str | None,
) -> list[dict[str, Any]]:
    executable = hmmscan_path or shutil.which("hmmscan")
    if not executable:
        raise RuntimeError("Pfam analysis requires a local hmmscan executable; pass --hmmscan")
    hmm_path = Path(pfam_hmm_path)
    if not hmm_path.is_file():
        raise ValueError(f"Pfam HMM file does not exist: {hmm_path}")
    with tempfile.TemporaryDirectory(prefix="protein-audit-pfam-") as directory:
        fasta_path = Path(directory) / "queries.fasta"
        output_path = Path(directory) / "domains.domtbl"
        fasta_path.write_text(
            "".join(f">{name}\n{sequence}\n" for name, sequence in sequences.items()),
            encoding="utf-8",
        )
        completed = subprocess.run(
            [
                str(executable), "--noali", "-E", "10", "--domE", "10",
                "--domtblout", str(output_path), str(hmm_path), str(fasta_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "unknown hmmscan error"
            raise RuntimeError(f"local hmmscan failed: {message}")
        return parse_domtbl(output_path.read_text(encoding="utf-8"))


def classify_pfam_hits(
    hits: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    classified: list[dict[str, Any]] = []
    for hit in hits:
        model = metadata.get(hit["accession"])
        if not model or "sequence_ga" not in model or "domain_ga" not in model:
            continue
        accepted = (
            hit["full_score"] >= model["sequence_ga"]
            and hit["domain_score"] >= model["domain_ga"]
        )
        classified.append(
            {
                **hit,
                "name": model.get("name", hit["target_name"]),
                "model_description": model.get("description", hit["description"]),
                "sequence_ga": model["sequence_ga"],
                "domain_ga": model["domain_ga"],
                "domain_margin_bits": round(hit["domain_score"] - model["domain_ga"], 3),
                "status": "accepted" if accepted else "below_gathering_threshold",
            }
        )
    return classified


def counterfactual_crossings(
    candidate_hits: list[dict[str, Any]],
    reversion_hits: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    crossings: list[dict[str, Any]] = []
    for mutation, reverted in reversion_hits.items():
        for reverted_hit in reverted:
            if reverted_hit["status"] != "accepted":
                continue
            candidates = [
                hit for hit in candidate_hits
                if hit["accession"] == reverted_hit["accession"]
                and not (
                    hit["alignment_to"] < reverted_hit["alignment_from"]
                    or hit["alignment_from"] > reverted_hit["alignment_to"]
                )
            ]
            if candidates and any(hit["status"] == "accepted" for hit in candidates):
                continue
            candidate_hit = max(candidates, key=lambda item: item["domain_score"], default=None)
            crossings.append(
                {
                    "mutation_reverted": mutation,
                    "accession": reverted_hit["accession"],
                    "name": reverted_hit["name"],
                    "candidate_domain_score": candidate_hit["domain_score"] if candidate_hit else None,
                    "reverted_domain_score": reverted_hit["domain_score"],
                    "domain_ga": reverted_hit["domain_ga"],
                    "alignment_from": reverted_hit["alignment_from"],
                    "alignment_to": reverted_hit["alignment_to"],
                }
            )
    return crossings


def pfam_evidence(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    comparison: dict[str, Any] | None,
    *,
    pfam_hmm_path: str | None,
    pfam_metadata_path: str | None = None,
    hmmscan_path: str | None = None,
) -> tuple[list[MetricResult], list[Annotation], list[Finding]]:
    if not pfam_hmm_path:
        return [], [], []
    sequences = {"candidate": record.sequence}
    reversion_labels: dict[str, str] = {}
    if reference and comparison:
        sequences["reference"] = reference.sequence
        for index, mutation in enumerate(comparison["mutations"]):
            if mutation["kind"] != "substitution" or mutation["query_position"] is None:
                continue
            chars = list(record.sequence)
            chars[mutation["query_position"] - 1] = mutation["reference_residue"]
            query_name = f"revert_{index}"
            sequences[query_name] = "".join(chars)
            reversion_labels[query_name] = mutation["label"]
    metadata = parse_pfam_hmm_metadata(pfam_hmm_path)
    if pfam_metadata_path:
        companion = parse_pfam_dat_metadata(pfam_metadata_path)
        for accession, details in companion.items():
            if accession in metadata:
                metadata[accession] = {**metadata[accession], **details}
    all_hits = classify_pfam_hits(
        _run_hmmscan(sequences, pfam_hmm_path, hmmscan_path),
        metadata,
    )
    by_query: dict[str, list[dict[str, Any]]] = {
        name: [hit for hit in all_hits if hit["query_name"] == name]
        for name in sequences
    }
    candidate_hits = by_query["candidate"]
    crossings = counterfactual_crossings(
        candidate_hits,
        {reversion_labels[name]: by_query[name] for name in reversion_labels},
    )
    annotations: list[Annotation] = []
    findings: list[Finding] = []
    for hit in candidate_hits:
        if hit["status"] != "accepted":
            continue
        annotations.append(
            Annotation(
                annotation_id="domain.pfam",
                category="Pfam domain",
                label=f"{hit['name']} ({hit['accession']})",
                description=(
                    f"Local HMMER match passes the Pfam gathering thresholds by "
                    f"{hit['domain_margin_bits']:+.3f} domain bits."
                ),
                start=hit["alignment_from"],
                end=hit["alignment_to"],
                matched_sequence=record.sequence[hit["alignment_from"] - 1:hit["alignment_to"]],
                confidence="high",
                evidence_level="Pfam gathering-threshold match",
                details=hit,
                citation_keys=("pfam_current", "pfam_manual"),
            )
        )
    for crossing in crossings:
        mutation = next(
            item for item in comparison["mutations"] if item["label"] == crossing["mutation_reverted"]
        )
        annotations.append(
            Annotation(
                annotation_id="domain.pfam_single_reversion_threshold",
                category="borderline Pfam domain",
                label=f"Single reversion restores {crossing['name']} threshold",
                description=(
                    f"Reverting {crossing['mutation_reverted']} raises the domain score from "
                    f"{crossing['candidate_domain_score']} to {crossing['reverted_domain_score']} bits, "
                    f"crossing the {crossing['domain_ga']} bit gathering threshold."
                ),
                start=mutation["query_position"],
                end=mutation["query_position"],
                matched_sequence=mutation["query_residue"],
                confidence="medium",
                evidence_level="single-mutation counterfactual HMM rescan",
                details=crossing,
            )
        )
        findings.append(
            Finding(
                rule_id="function.pfam_threshold_crossing",
                category="functional_integrity",
                severity="medium",
                title="Mutation changes a Pfam threshold call",
                description=(
                    f"The {crossing['name']} model becomes accepted when {crossing['mutation_reverted']} is reverted. "
                    "This supports a domain-integrity concern, not proof of lost function."
                ),
                start=mutation["query_position"],
                end=mutation["query_position"],
                matched_sequence=mutation["query_residue"],
                evidence_level="single-mutation counterfactual HMM rescan",
            )
        )
    metric = MetricResult(
        metric_id="pfam_domain_analysis",
        label="Local Pfam domain analysis",
        value={
            "accepted_hits": [hit for hit in candidate_hits if hit["status"] == "accepted"],
            "reported_below_threshold_hits": [
                hit for hit in candidate_hits
                if hit["status"] != "accepted" and hit["domain_margin_bits"] >= -5.0
            ],
            "single_reversion_threshold_crossings": crossings,
        },
        unit=None,
        method="local hmmscan plus Pfam model-specific sequence/domain gathering thresholds",
        applicability="domain-family evidence; a threshold crossing is not a direct activity measurement",
        evidence_level="profile-HMM sequence analysis",
        citation_keys=("pfam_current", "pfam_manual"),
        notes="Below-threshold hits are shown only within an exploratory 5-bit window and are never called domains.",
    )
    return [metric], annotations, findings

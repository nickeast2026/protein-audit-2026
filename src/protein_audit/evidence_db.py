"""Compact, local database for sequence-linked experimental protein evidence.

The database deliberately stores measurements, conditions and provenance separately.
It never turns unlike assays into a universal activity or expression score.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sqlite3
import statistics
import zipfile
from contextlib import closing
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from .models import MetricResult, SequenceRecord
from .sequence import iter_fasta, normalize_sequence, validate_sequence


DATABASE_SCHEMA_VERSION = "1.2"
_GENE_RE = re.compile(r"(?:^|\s)GN=([^\s]+)")
_TAXON_RE = re.compile(r"(?:^|\s)OX=(\d+)")
_ORGANISM_RE = re.compile(r"(?:^|\s)OS=(.*?)(?:\s+OX=|$)")


def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_evidence_database(path: str | Path, *, writable: bool = False) -> sqlite3.Connection:
    source = Path(path).resolve()
    if not writable and not source.is_file():
        raise ValueError(f"evidence database does not exist: {source}")
    if writable:
        source.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(source)
    else:
        connection = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_evidence_database(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY, value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY, title TEXT NOT NULL, version TEXT,
            url TEXT NOT NULL, license TEXT NOT NULL, citation TEXT NOT NULL,
            accessed_at TEXT NOT NULL, input_sha256 TEXT, notes TEXT
        );
        CREATE TABLE IF NOT EXISTS sequences (
            sequence_pk INTEGER PRIMARY KEY, sequence_sha256 TEXT UNIQUE NOT NULL,
            sequence TEXT UNIQUE NOT NULL, length INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS identifiers (
            sequence_pk INTEGER NOT NULL REFERENCES sequences(sequence_pk) ON DELETE CASCADE,
            namespace TEXT NOT NULL, accession TEXT NOT NULL, preferred INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(namespace, accession)
        );
        CREATE INDEX IF NOT EXISTS identifier_sequence ON identifiers(sequence_pk);
        CREATE TABLE IF NOT EXISTS protein_annotations (
            sequence_pk INTEGER PRIMARY KEY REFERENCES sequences(sequence_pk) ON DELETE CASCADE,
            organism TEXT, taxon_id INTEGER, gene TEXT, protein_name TEXT,
            subcellular_location TEXT, function_text TEXT, ec_numbers TEXT
        );
        CREATE TABLE IF NOT EXISTS families (
            family_pk INTEGER PRIMARY KEY, namespace TEXT NOT NULL,
            accession TEXT NOT NULL, name TEXT, description TEXT,
            UNIQUE(namespace, accession)
        );
        CREATE TABLE IF NOT EXISTS family_memberships (
            sequence_pk INTEGER NOT NULL REFERENCES sequences(sequence_pk) ON DELETE CASCADE,
            family_pk INTEGER NOT NULL REFERENCES families(family_pk) ON DELETE CASCADE,
            start INTEGER, end INTEGER, evidence TEXT NOT NULL,
            source_id TEXT REFERENCES sources(source_id),
            PRIMARY KEY(sequence_pk, family_pk, start, end)
        );
        CREATE INDEX IF NOT EXISTS membership_family ON family_memberships(family_pk);
        CREATE TABLE IF NOT EXISTS measurements (
            measurement_pk INTEGER PRIMARY KEY,
            sequence_pk INTEGER REFERENCES sequences(sequence_pk) ON DELETE CASCADE,
            source_id TEXT NOT NULL REFERENCES sources(source_id),
            source_record_id TEXT NOT NULL, property_type TEXT NOT NULL,
            value_real REAL, value_text TEXT, unit TEXT, relation TEXT NOT NULL DEFAULT '=',
            assay_system TEXT NOT NULL, expression_host TEXT, compartment TEXT,
            construct_text TEXT, temperature_c REAL, ph REAL, conditions_json TEXT NOT NULL,
            replicate TEXT, quality_flag TEXT NOT NULL DEFAULT 'reported',
            sequence_linkage TEXT NOT NULL DEFAULT 'exact_sequence'
                CHECK(sequence_linkage IN ('exact_sequence','accession_record')),
            UNIQUE(sequence_pk, source_id, source_record_id, property_type, replicate)
        );
        CREATE INDEX IF NOT EXISTS measurement_sequence ON measurements(sequence_pk);
        CREATE INDEX IF NOT EXISTS measurement_property ON measurements(property_type);
        CREATE TABLE IF NOT EXISTS unmapped_records (
            source_id TEXT NOT NULL REFERENCES sources(source_id),
            source_record_id TEXT NOT NULL, reason TEXT NOT NULL, record_json TEXT NOT NULL,
            PRIMARY KEY(source_id, source_record_id)
        );
        """
    )
    connection.execute(
        "INSERT OR REPLACE INTO metadata VALUES ('schema_version', ?)",
        (DATABASE_SCHEMA_VERSION,),
    )
    connection.execute(
        "INSERT OR REPLACE INTO metadata VALUES ('created_or_updated_utc', ?)",
        (datetime.now(UTC).isoformat(),),
    )
    connection.commit()


def add_source(
    connection: sqlite3.Connection, *, source_id: str, title: str, url: str,
    license_text: str, citation: str, path: Path | None = None,
    version: str = "", notes: str = "",
) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (source_id, title, version, url, license_text, citation,
         datetime.now(UTC).date().isoformat(), _sha256_bytes(path) if path else None, notes),
    )


def _upsert_sequence(connection: sqlite3.Connection, sequence: str) -> int:
    digest = hashlib.sha256(sequence.encode("ascii")).hexdigest()
    connection.execute(
        "INSERT OR IGNORE INTO sequences(sequence_sha256, sequence, length) VALUES (?, ?, ?)",
        (digest, sequence, len(sequence)),
    )
    row = connection.execute(
        "SELECT sequence_pk FROM sequences WHERE sequence_sha256 = ?", (digest,)
    ).fetchone()
    if row is None:
        raise RuntimeError("failed to insert sequence")
    return int(row[0])


def _add_identifier(
    connection: sqlite3.Connection, sequence_pk: int, namespace: str,
    accession: str | None, preferred: bool = False,
) -> None:
    value = (accession or "").strip()
    if not value:
        return
    existing = connection.execute(
        "SELECT sequence_pk FROM identifiers WHERE namespace = ? AND accession = ?",
        (namespace, value),
    ).fetchone()
    if existing is not None and int(existing[0]) != sequence_pk:
        return
    connection.execute(
        "INSERT OR REPLACE INTO identifiers VALUES (?, ?, ?, ?)",
        (sequence_pk, namespace, value, int(preferred)),
    )


def _add_family(
    connection: sqlite3.Connection, sequence_pk: int, namespace: str,
    accession: str, *, name: str = "", source_id: str,
    evidence: str = "imported annotation", start: int | None = None, end: int | None = None,
) -> None:
    cleaned = accession.strip().split(".")[0]
    if not cleaned:
        return
    connection.execute(
        "INSERT OR IGNORE INTO families(namespace, accession, name) VALUES (?, ?, ?)",
        (namespace, cleaned, name.strip() or None),
    )
    family_pk = connection.execute(
        "SELECT family_pk FROM families WHERE namespace = ? AND accession = ?",
        (namespace, cleaned),
    ).fetchone()[0]
    connection.execute(
        "INSERT OR IGNORE INTO family_memberships VALUES (?, ?, ?, ?, ?, ?)",
        (sequence_pk, family_pk, start, end, evidence, source_id),
    )


def _read_uniprot_annotations(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "Entry" not in reader.fieldnames:
            raise ValueError(f"UniProt TSV is missing the Entry column: {path}")
        return {str(row["Entry"]).strip(): dict(row) for row in reader if row.get("Entry")}


def import_uniprot_dataset(
    connection: sqlite3.Connection, fasta_path: str | Path,
    annotations_path: str | Path | None = None, *, source_id: str,
) -> dict[str, int]:
    fasta = Path(fasta_path)
    annotations = _read_uniprot_annotations(Path(annotations_path)) if annotations_path else {}
    add_source(
        connection, source_id=source_id, title="UniProtKB local export",
        version="local export", url="https://www.uniprot.org/",
        license_text="CC BY 4.0", citation="The UniProt Consortium (2025)", path=fasta,
        notes="Sequence and annotation rows supplied locally; no runtime network access.",
    )
    sequence_count = family_count = 0
    for record in iter_fasta(fasta, allow_ambiguous=True, check_duplicates=False):
        parts = record.identifier.split("|")
        accession = parts[1] if len(parts) >= 3 else record.identifier
        entry_name = parts[2] if len(parts) >= 3 else ""
        sequence_pk = _upsert_sequence(connection, record.sequence)
        _add_identifier(connection, sequence_pk, "uniprot", accession, True)
        _add_identifier(connection, sequence_pk, "uniprot_entry", entry_name)
        gene_match = _GENE_RE.search(" " + record.description)
        gene = gene_match.group(1) if gene_match else ""
        taxon_match = _TAXON_RE.search(" " + record.description)
        taxon_id = int(taxon_match.group(1)) if taxon_match else None
        organism_match = _ORGANISM_RE.search(" " + record.description)
        organism = organism_match.group(1).strip() if organism_match else ""
        _add_identifier(connection, sequence_pk, "gene", gene)
        if taxon_id:
            _add_identifier(connection, sequence_pk, f"gene:{taxon_id}", gene)
        row = annotations.get(accession, {})
        protein_name = row.get("Protein names", "")
        location = row.get("Subcellular location [CC]", "")
        connection.execute(
            """INSERT INTO protein_annotations(sequence_pk, organism, taxon_id, gene, protein_name, subcellular_location)
               VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(sequence_pk) DO UPDATE SET
               organism=COALESCE(NULLIF(excluded.organism,''), protein_annotations.organism),
               taxon_id=COALESCE(excluded.taxon_id, protein_annotations.taxon_id),
               gene=COALESCE(NULLIF(excluded.gene,''), protein_annotations.gene),
               protein_name=COALESCE(NULLIF(excluded.protein_name,''), protein_annotations.protein_name),
               subcellular_location=COALESCE(NULLIF(excluded.subcellular_location,''), protein_annotations.subcellular_location)""",
            (sequence_pk, organism, taxon_id, gene, protein_name, location),
        )
        for pfam in re.split(r"[;,]", row.get("Pfam", "")):
            if pfam.strip():
                _add_family(connection, sequence_pk, "Pfam", pfam, source_id=source_id)
                family_count += 1
        sequence_count += 1
    connection.commit()
    return {"sequences_processed": sequence_count, "family_memberships_processed": family_count}


def _identifier_candidates(row: dict[str, str]) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    for namespace, column in (
        ("ecocyc", "JW_ID"), ("ecocyc", "Locustag K-12"),
        ("gene", "Locustag MG1655"), ("gene", "Gene name K-12"),
        ("gene", "Locus name K-12"),
    ):
        value = (row.get(column) or "").strip()
        if value:
            values.append((namespace, value))
    synonyms = (row.get("Synonyms of locus names K-12") or "").split("-!-")
    values.extend(("gene", item.strip()) for item in synonyms if item.strip())
    return values


def _match_sequence_pk(connection: sqlite3.Connection, row: dict[str, str]) -> int | None:
    # Use ordered identifier tiers. Synonyms must not veto a unique canonical-gene
    # match merely because the same short synonym belongs to another protein.
    primary = [
        (row.get("Gene name K-12") or "").strip(),
        (row.get("Locus name K-12") or "").strip(),
        (row.get("Locustag MG1655") or "").strip(),
    ]
    tiers = [
        [("gene:83333", value) for value in primary if value],
        [("gene", value) for value in primary if value],
        [
            ("gene:83333", item.strip())
            for item in (row.get("Synonyms of locus names K-12") or "").split("-!-")
            if item.strip()
        ],
    ]
    for candidates in tiers:
        matches = {
            int(hit[0])
            for namespace, accession in candidates
            for hit in connection.execute(
                "SELECT sequence_pk FROM identifiers WHERE namespace=? AND accession=?",
                (namespace, accession),
            ).fetchall()
        }
        if len(matches) == 1:
            return next(iter(matches))
        if len(matches) > 1:
            return None
    return None


def import_esol_tables(
    connection: sqlite3.Connection, quant_path: str | Path,
    unquant_path: str | Path | None = None, *, source_id: str = "esol_niwa_2009",
) -> dict[str, int]:
    quant = Path(quant_path)
    add_source(
        connection, source_id=source_id,
        title="eSOL E. coli protein solubility and yield dataset",
        version="Niwa 2009 downloadable table",
        url="https://www.tanpaku.org/tp-esol/download.php?lang=en",
        license_text="Public download; attribution requested; redistribution terms not stated",
        citation="Niwa et al., PNAS 2009, doi:10.1073/pnas.0811922106", path=quant,
        notes="PURE cell-free translation, chaperone-free, single protocol. Kept outside the wheel pending clarified redistribution terms.",
    )
    mapped = unmapped = measurements = 0
    with quant.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"JW_ID", "Solubility(%)", "yield_new(uM)", "yield_new(ug/ml)"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("eSOL quantitative table has unexpected columns")
        for row in reader:
            record_id = (row.get("JW_ID") or "").strip()
            sequence_pk = _match_sequence_pk(connection, row)
            if sequence_pk is None:
                connection.execute(
                    "INSERT OR REPLACE INTO unmapped_records VALUES (?, ?, ?, ?)",
                    (source_id, record_id, "no unique local sequence identifier match", json.dumps(row, sort_keys=True)),
                )
                unmapped += 1
                continue
            for namespace, accession in _identifier_candidates(row):
                _add_identifier(connection, sequence_pk, namespace, accession)
                if namespace == "gene":
                    _add_identifier(connection, sequence_pk, "gene:83333", accession)
            common = (
                sequence_pk, source_id, record_id,
                "PURE system cell-free translation followed by centrifugation",
                "cell-free E. coli translation machinery", "soluble supernatant",
                "full-length native ORF; no affinity tag reported in source table",
                json.dumps({
                    "chaperones": "none added", "source_table": quant.name,
                    "gene_product": (row.get("Gene product description") or "").strip(),
                    "cell_location": (row.get("Cell location") or "").strip(),
                }, sort_keys=True),
            )
            for property_type, column, unit in (
                ("soluble_fraction", "Solubility(%)", "%"),
                ("soluble_yield", "yield_new(uM)", "uM"),
                ("soluble_yield_mass", "yield_new(ug/ml)", "ug/mL"),
            ):
                raw = (row.get(column) or "").strip()
                if not raw:
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                connection.execute(
                    """INSERT OR REPLACE INTO measurements(
                       sequence_pk,source_id,source_record_id,property_type,value_real,unit,
                       assay_system,expression_host,compartment,construct_text,conditions_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (common[0], common[1], common[2], property_type, value, unit,
                     common[3], common[4], common[5], common[6], common[7]),
                )
                measurements += 1
            mapped += 1
    if unquant_path:
        unquant = Path(unquant_path)
        with unquant.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                record_id = (row.get("JW_ID") or "").strip()
                if _match_sequence_pk(connection, row) is None:
                    connection.execute(
                        "INSERT OR REPLACE INTO unmapped_records VALUES (?, ?, ?, ?)",
                        (source_id, record_id, "reported as not quantified; no unique sequence match", json.dumps(row, sort_keys=True)),
                    )
    connection.commit()
    return {"mapped_records": mapped, "unmapped_records": unmapped, "measurements": measurements}


def import_measurements_csv(
    connection: sqlite3.Connection, path: str | Path, *, source_id: str,
    title: str, url: str, license_text: str, citation: str,
) -> dict[str, int]:
    """Import user/literature measurements using the documented long-form schema."""
    source = Path(path)
    add_source(connection, source_id=source_id, title=title, url=url,
               license_text=license_text, citation=citation, path=source)
    imported = unmapped = 0
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"source_record_id", "property_type", "assay_system"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("measurement CSV requires source_record_id, property_type and assay_system")
        for row in reader:
            sequence_pk: int | None = None
            sequence_linkage = "exact_sequence"
            if (row.get("sequence") or "").strip():
                sequence = normalize_sequence(row["sequence"])
                validate_sequence(sequence, allow_ambiguous=True)
                sequence_pk = _upsert_sequence(connection, sequence)
            elif (row.get("sequence_accession") or "").strip():
                sequence_linkage = "accession_record"
                hit = connection.execute(
                    "SELECT sequence_pk FROM identifiers WHERE namespace=? AND accession=?",
                    ((row.get("sequence_namespace") or "uniprot").strip(), row["sequence_accession"].strip()),
                ).fetchone()
                sequence_pk = int(hit[0]) if hit else None
            if sequence_pk is None:
                connection.execute(
                    "INSERT OR REPLACE INTO unmapped_records VALUES (?, ?, ?, ?)",
                    (source_id, row["source_record_id"], "sequence or known accession required", json.dumps(row, sort_keys=True)),
                )
                unmapped += 1
                continue
            value_real = float(row["value"]) if (row.get("value") or "").strip() else None
            conditions = {
                key[10:]: value for key, value in row.items()
                if key.startswith("condition_") and (value or "").strip()
            }
            connection.execute(
                """INSERT OR REPLACE INTO measurements(
                   sequence_pk,source_id,source_record_id,property_type,value_real,value_text,unit,
                   relation,assay_system,expression_host,compartment,construct_text,temperature_c,ph,
                   conditions_json,replicate,quality_flag,sequence_linkage)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sequence_pk, source_id, row["source_record_id"], row["property_type"],
                 value_real, row.get("value_text") or None, row.get("unit") or None,
                 row.get("relation") or "=", row["assay_system"], row.get("expression_host") or None,
                 row.get("compartment") or None, row.get("construct_text") or None,
                 float(row["temperature_c"]) if (row.get("temperature_c") or "").strip() else None,
                 float(row["ph"]) if (row.get("ph") or "").strip() else None,
                 json.dumps(conditions, sort_keys=True), row.get("replicate") or None,
                 row.get("quality_flag") or "reported", sequence_linkage),
            )
            for family in (row.get("pfam_accessions") or "").split(";"):
                if family.strip():
                    _add_family(connection, sequence_pk, "Pfam", family, source_id=source_id,
                                evidence="user-imported family annotation")
            imported += 1
    connection.commit()
    return {"measurements_imported": imported, "unmapped_records": unmapped}


def _accession_sequence_pks(
    connection: sqlite3.Connection, accessions: Iterable[str], namespace: str = "uniprot"
) -> set[int]:
    values: set[int] = set()
    for accession in accessions:
        cleaned = accession.strip()
        if not cleaned:
            continue
        hit = connection.execute(
            "SELECT sequence_pk FROM identifiers WHERE namespace=? AND accession=?",
            (namespace, cleaned),
        ).fetchone()
        if hit:
            values.add(int(hit[0]))
    return values


def _insert_measurement(
    connection: sqlite3.Connection, *, sequence_pk: int, source_id: str,
    source_record_id: str, property_type: str, value_real: float | None,
    value_text: str | None, unit: str | None, assay_system: str,
    conditions: dict[str, Any], relation: str = "=", expression_host: str | None = None,
    compartment: str | None = None, construct_text: str | None = None,
    temperature_c: float | None = None, ph: float | None = None,
    replicate: str | None = None, quality_flag: str = "reported",
    sequence_linkage: str = "exact_sequence",
) -> None:
    connection.execute(
        """INSERT OR REPLACE INTO measurements(
           sequence_pk,source_id,source_record_id,property_type,value_real,value_text,unit,
           relation,assay_system,expression_host,compartment,construct_text,temperature_c,ph,
           conditions_json,replicate,quality_flag,sequence_linkage)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (sequence_pk, source_id, source_record_id, property_type, value_real, value_text,
         unit, relation, assay_system, expression_host, compartment, construct_text,
         temperature_c, ph, json.dumps(conditions, sort_keys=True, ensure_ascii=False),
         replicate, quality_flag, sequence_linkage),
    )


_BRENDA_NUMERIC_FIELDS = {
    "turnover_number": ("turnover_number", "1/s"),
    "km_value": ("michaelis_constant", "mM"),
    "specific_activity": ("specific_activity", "umol/min/mg"),
    "temperature_optimum": ("temperature_optimum", "degC"),
    "ph_optimum": ("ph_optimum", "pH"),
    "ki_value": ("inhibition_constant", "mM"),
    "ic50": ("ic50", "mM"),
    "kcat_km": ("catalytic_efficiency", "1/(mM*s)"),
}


def _numeric_value(item: dict[str, Any]) -> tuple[float | None, str | None, str]:
    relation = str(item.get("relation") or "=")
    for key in ("value", "num_value", "numeric_value", "mean"):
        raw = item.get(key)
        if isinstance(raw, (int, float)):
            return float(raw), None, relation
        if isinstance(raw, str):
            match = re.fullmatch(r"\s*([<>]=?)?\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*", raw)
            if match:
                return float(match.group(2)), None, match.group(1) or relation
    low = item.get("min_value", item.get("minimum"))
    high = item.get("max_value", item.get("maximum"))
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        return None, f"{low}-{high}", "range"
    return None, str(item.get("value") or "") or None, relation


def _brenda_linked_accessions(entry: dict[str, Any], item: dict[str, Any]) -> list[str]:
    protein_table = entry.get("proteins") or {}
    raw_refs = item.get("proteins", item.get("protein", item.get("protein_ids", [])))
    if isinstance(raw_refs, (str, int)):
        refs = [str(raw_refs)]
    elif isinstance(raw_refs, list):
        refs = [str(value) for value in raw_refs]
    else:
        refs = []
    accessions: list[str] = []
    for ref in refs:
        rows = protein_table.get(ref, []) if isinstance(protein_table, dict) else []
        if isinstance(rows, dict):
            rows = [rows]
        for protein in rows:
            if not isinstance(protein, dict):
                continue
            if str(protein.get("source") or "").lower() != "uniprot":
                continue
            raw_accessions = protein.get("accessions") or []
            accessions.extend(str(value) for value in raw_accessions)
    # Some exports attach accessions directly to a measurement.
    direct = item.get("accessions", item.get("uniprot", []))
    if isinstance(direct, str):
        accessions.extend(re.split(r"[;,\s]+", direct))
    elif isinstance(direct, list):
        accessions.extend(str(value) for value in direct)
    return list(dict.fromkeys(value for value in accessions if value))


@contextmanager
def _brenda_text(path: Path):
    """Open plain, gzip or zip BRENDA JSON without extracting the archive."""
    suffix = path.suffix.lower()
    if suffix == ".zip":
        archive = zipfile.ZipFile(path)
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".json"))
        if len(names) != 1:
            archive.close()
            raise ValueError("BRENDA zip archive must contain exactly one JSON file")
        binary = archive.open(names[0])
        import io
        text = io.TextIOWrapper(binary, encoding="utf-8-sig")
        try:
            yield text
        finally:
            text.close()
            archive.close()
    elif suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig") as handle:
            yield handle
    else:
        with path.open(encoding="utf-8-sig") as handle:
            yield handle


def _iter_brenda_entries(path: Path):
    """Yield metadata then one EC entry at a time from the top-level data object."""
    decoder = json.JSONDecoder()
    with _brenda_text(path) as handle:
        buffer = ""
        match = None
        while match is None:
            chunk = handle.read(65536)
            if not chunk:
                raise ValueError("BRENDA JSON requires a top-level data object")
            buffer += chunk
            match = re.search(r'"data"\s*:\s*\{', buffer)
            if len(buffer) > 4 * 1024 * 1024 and match is None:
                raise ValueError("BRENDA JSON data object was not found near the document start")
        prefix = buffer[: match.start()]
        release_match = re.search(r'"release"\s*:\s*"([^"]+)"', prefix)
        yield None, {"release": release_match.group(1) if release_match else "unknown"}
        buffer = buffer[match.end():]
        while True:
            buffer = buffer.lstrip()
            while not buffer:
                chunk = handle.read(65536)
                if not chunk:
                    raise ValueError("truncated BRENDA data object")
                buffer += chunk
                buffer = buffer.lstrip()
            if buffer.startswith("}"):
                return
            if buffer.startswith(","):
                buffer = buffer[1:].lstrip()

            while True:
                try:
                    key, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError as exc:
                    chunk = handle.read(65536)
                    if not chunk:
                        raise ValueError("truncated BRENDA EC-number key") from exc
                    buffer += chunk
            buffer = buffer[end:].lstrip()
            while not buffer:
                chunk = handle.read(65536)
                if not chunk:
                    raise ValueError("truncated BRENDA entry")
                buffer += chunk
                buffer = buffer.lstrip()
            if not buffer.startswith(":"):
                raise ValueError("invalid BRENDA data-object separator")
            buffer = buffer[1:].lstrip()
            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError as exc:
                    chunk = handle.read(65536)
                    if not chunk:
                        raise ValueError(f"truncated BRENDA entry {key}") from exc
                    buffer += chunk
            yield str(key), value
            buffer = buffer[end:]


def import_brenda_json(
    connection: sqlite3.Connection, path: str | Path, *,
    source_id: str = "brenda_local", max_records: int | None = None,
) -> dict[str, int]:
    """Import sequence-linked numeric BRENDA JSON records from a user-licensed download.

    The full BRENDA file is intentionally not downloaded or bundled. Only measurements
    linked to UniProt accessions already present in this database are retained.
    """
    source = Path(path)
    entries = _iter_brenda_entries(source)
    _, metadata = next(entries)
    release = str(metadata.get("release") or "unknown")
    add_source(
        connection, source_id=source_id, title="BRENDA enzyme database local JSON",
        version=release, url="https://www.brenda-enzymes.org/download.php",
        license_text="CC BY 4.0; user must accept the BRENDA download terms",
        citation="Chang et al., BRENDA, Nucleic Acids Research", path=source,
        notes="User-supplied local file; only accession-linked numeric fields imported.",
    )
    imported = examined = unmapped = 0
    stop = False
    for ec_number, entry in entries:
        if not isinstance(entry, dict):
            continue
        for field, (property_type, default_unit) in _BRENDA_NUMERIC_FIELDS.items():
            for index, item in enumerate(entry.get(field) or []):
                if not isinstance(item, dict):
                    continue
                examined += 1
                accessions = _brenda_linked_accessions(entry, item)
                sequence_pks = _accession_sequence_pks(connection, accessions)
                record_id = f"{ec_number}:{field}:{index}"
                if not sequence_pks:
                    unmapped += 1
                    continue
                value_real, value_text, relation = _numeric_value(item)
                conditions = {
                    "ec_number": ec_number,
                    "enzyme_name": entry.get("name"),
                    "substrate_or_ligand": item.get("substrate", item.get("ligand", item.get("compound"))),
                    "organism_refs": item.get("organisms"),
                    "reference_refs": item.get("references"),
                    "comment": item.get("comment"),
                    "source_accessions": accessions,
                }
                for sequence_pk in sequence_pks:
                    _insert_measurement(
                        connection, sequence_pk=sequence_pk, source_id=source_id,
                        source_record_id=record_id, property_type=property_type,
                        value_real=value_real, value_text=value_text,
                        unit=str(item.get("unit") or default_unit),
                        assay_system=f"BRENDA curated {field}; EC {ec_number}",
                        conditions=conditions,
                        sequence_linkage="accession_record",
                    )
                    imported += 1
                    if max_records is not None and imported >= max_records:
                        stop = True
                        break
                if stop:
                    break
            if stop:
                break
        if stop:
            break
    connection.commit()
    return {"records_examined": examined, "measurements_imported": imported, "unmapped_records": unmapped}


_SABIO_PARAMETER_RE = re.compile(
    r"(?P<kind>kcat\s*/\s*Km|kcat|Km|Ki|IC50|Vmax)\s*[:=]\s*"
    r"(?P<value>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>[^;|,]*)",
    re.IGNORECASE,
)


def _first_value(row: dict[str, str], *names: str) -> str:
    lowered = {str(key).strip().lower(): str(value or "").strip() for key, value in row.items()}
    return next((lowered[name.lower()] for name in names if lowered.get(name.lower())), "")


def import_sabio_tsv(
    connection: sqlite3.Connection, path: str | Path, *,
    source_id: str = "sabio_rk_local", max_records: int | None = None,
) -> dict[str, int]:
    """Import a local SABIO-RK customizable TSV export; no web call is made."""
    source = Path(path)
    add_source(
        connection, source_id=source_id, title="SABIO-RK local kinetic-law export",
        url="https://sabiork.h-its.org/", license_text="Source terms apply; user-supplied export",
        citation="Wittig et al., SABIO-RK, Nucleic Acids Research", path=source,
        notes="Imported from local customizable TSV; kinetic parameters remain assay-specific.",
    )
    imported = unmapped = rows_examined = 0
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError("SABIO-RK TSV is missing a header")
        for row_number, row in enumerate(reader, start=1):
            rows_examined += 1
            entry_id = _first_value(row, "EntryID", "SabioReactionID", "KineticLawID") or str(row_number)
            accession_text = _first_value(row, "UniprotID", "UniProtKB_AC", "UniProt accession")
            sequence_pks = _accession_sequence_pks(connection, re.split(r"[;,|\s]+", accession_text))
            if not sequence_pks:
                unmapped += 1
                continue
            kind = _first_value(row, "Parameter Type", "ParameterType")
            value_text = _first_value(row, "Parameter Start Value", "Parameter Value", "Value")
            unit = _first_value(row, "Parameter Unit", "Unit")
            parameters: list[tuple[str, float, str]] = []
            if kind and value_text:
                try:
                    parameters.append((kind, float(value_text), unit))
                except ValueError:
                    pass
            if not parameters:
                for match in _SABIO_PARAMETER_RE.finditer(_first_value(row, "Parameter", "Parameters")):
                    parameters.append((match.group("kind"), float(match.group("value")), match.group("unit").strip()))
            for parameter_index, (parameter, value, parameter_unit) in enumerate(parameters):
                normalized = parameter.lower().replace(" ", "")
                property_type = {
                    "kcat": "turnover_number", "km": "michaelis_constant",
                    "ki": "inhibition_constant", "ic50": "ic50",
                    "kcat/km": "catalytic_efficiency", "vmax": "maximum_velocity",
                }.get(normalized, "kinetic_parameter")
                conditions = {
                    "organism": _first_value(row, "Organism"),
                    "ec_number": _first_value(row, "ECNumber"),
                    "reaction": _first_value(row, "ReactionEquation", "Reaction"),
                    "substrate": _first_value(row, "Substrate"),
                    "publication": _first_value(row, "PubMedID", "Publication"),
                    "raw_parameter_type": parameter,
                }
                for sequence_pk in sequence_pks:
                    _insert_measurement(
                        connection, sequence_pk=sequence_pk, source_id=source_id,
                        source_record_id=f"{entry_id}:{parameter_index}", property_type=property_type,
                        value_real=value, value_text=None, unit=parameter_unit or None,
                        assay_system=f"SABIO-RK kinetic law {entry_id}", conditions=conditions,
                        temperature_c=float(_first_value(row, "Temperature")) if _first_value(row, "Temperature").replace(".", "", 1).isdigit() else None,
                        ph=float(_first_value(row, "pH")) if _first_value(row, "pH").replace(".", "", 1).isdigit() else None,
                        sequence_linkage="accession_record",
                    )
                    imported += 1
                    if max_records is not None and imported >= max_records:
                        connection.commit()
                        return {"rows_examined": rows_examined, "measurements_imported": imported, "unmapped_rows": unmapped}
    connection.commit()
    return {"rows_examined": rows_examined, "measurements_imported": imported, "unmapped_rows": unmapped}


def import_proteingym_csv(
    connection: sqlite3.Connection, path: str | Path, *, assay_id: str,
    citation: str, source_id: str | None = None, max_records: int | None = None,
) -> dict[str, int]:
    """Import one local ProteinGym DMS assay without downloading the 1 GB corpus."""
    source = Path(path)
    source_id = source_id or f"proteingym_{re.sub(r'[^A-Za-z0-9_.-]+', '_', assay_id)}"
    add_source(
        connection, source_id=source_id, title=f"ProteinGym DMS assay: {assay_id}",
        version="local assay file", url="https://github.com/OATML-Markslab/ProteinGym",
        license_text="MIT project license; underlying assay attribution also required",
        citation=citation, path=source,
        notes="DMS_score direction is normalized so higher means better within this assay; scores are not comparable across assays.",
    )
    imported = invalid = 0
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"mutated_sequence", "DMS_score"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("ProteinGym CSV requires mutated_sequence and DMS_score columns")
        for row_number, row in enumerate(reader, start=1):
            try:
                sequence = normalize_sequence(row["mutated_sequence"])
                validate_sequence(sequence, allow_ambiguous=True)
                score = float(row["DMS_score"])
            except (ValueError, TypeError):
                invalid += 1
                continue
            sequence_pk = _upsert_sequence(connection, sequence)
            mutant = (row.get("mutant") or row.get("mutant_index") or str(row_number)).strip()
            _insert_measurement(
                connection, sequence_pk=sequence_pk, source_id=source_id,
                source_record_id=f"{assay_id}:{mutant}", property_type="dms_fitness",
                value_real=score, value_text=None, unit="assay-specific DMS_score",
                assay_system=f"ProteinGym DMS assay {assay_id}",
                conditions={
                    "assay_id": assay_id, "mutant": mutant,
                    "DMS_score_bin": row.get("DMS_score_bin"),
                    "raw_phenotype": row.get("DMS_score_raw", row.get("fitness")),
                    "direction": "higher is better after ProteinGym normalization",
                },
            )
            imported += 1
            if max_records is not None and imported >= max_records:
                break
    connection.commit()
    return {"measurements_imported": imported, "invalid_rows": invalid}


def database_stats(connection: sqlite3.Connection) -> dict[str, Any]:
    counts = {
        table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in (
            "sources", "sequences", "identifiers", "families", "family_memberships",
            "measurements", "unmapped_records",
        )
    }
    counts["measurement_types"] = {
        str(row[0]): int(row[1]) for row in connection.execute(
            "SELECT property_type, COUNT(*) FROM measurements GROUP BY property_type ORDER BY property_type"
        )
    }
    return counts


def _family_accessions(metrics: Iterable[MetricResult]) -> set[tuple[str, str]]:
    families: set[tuple[str, str]] = set()
    for metric in metrics:
        if not isinstance(metric.value, dict):
            continue
        if metric.metric_id == "pfam_domain_analysis":
            for hit in metric.value.get("accepted_hits", []):
                if hit.get("accession"):
                    families.add(("Pfam", str(hit["accession"]).split(".")[0]))
        elif metric.metric_id == "interpro_domain_analysis":
            for hit in metric.value.get("accepted_hits", []):
                namespace = "Pfam" if str(hit.get("analysis", "")).lower() == "pfam" else str(hit.get("analysis") or "InterPro")
                accession = str(hit.get("signature_accession") or "").split(".")[0]
                if accession:
                    families.add((namespace, accession))
            for entry in metric.value.get("interpro_entries", []):
                if entry.get("accession"):
                    families.add(("InterPro", str(entry["accession"])))
    return families


def experimental_evidence_metric(
    record: SequenceRecord, metrics: Iterable[MetricResult], database_path: str | None,
) -> MetricResult | None:
    if not database_path:
        return None
    families = _family_accessions(metrics)
    with closing(connect_evidence_database(database_path)) as connection:
        schema = connection.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
        if schema is None or str(schema[0]) != DATABASE_SCHEMA_VERSION:
            raise ValueError("unsupported experimental evidence database schema")
        digest = hashlib.sha256(record.sequence.encode("ascii")).hexdigest()
        exact = connection.execute(
            "SELECT sequence_pk FROM sequences WHERE sequence_sha256=?", (digest,)
        ).fetchone()
        matched_rows: list[dict[str, Any]] = []
        if exact:
            families.update(
                (str(row[0]), str(row[1]))
                for row in connection.execute(
                    """SELECT f.namespace,f.accession FROM family_memberships fm
                       JOIN families f USING(family_pk) WHERE fm.sequence_pk=?""",
                    (int(exact[0]),),
                )
            )
            matched_rows = [dict(row) for row in connection.execute(
                """SELECT m.property_type,m.value_real,m.value_text,m.unit,m.relation,m.assay_system,
                          m.expression_host,m.compartment,m.construct_text,m.conditions_json,
                          m.source_id,m.source_record_id,m.sequence_linkage,s.citation,s.url
                   FROM measurements m JOIN sources s USING(source_id)
                   WHERE m.sequence_pk=? ORDER BY m.property_type,m.source_id,m.source_record_id""",
                (int(exact[0]),),
            )]
        exact_rows = [row for row in matched_rows if row["sequence_linkage"] == "exact_sequence"]
        accession_rows = [row for row in matched_rows if row["sequence_linkage"] == "accession_record"]
        family_rows: list[dict[str, Any]] = []
        for namespace, accession in sorted(families):
            raw_family_rows = connection.execute(
                """SELECT m.sequence_pk,m.property_type,m.assay_system,m.unit,
                          m.value_real,m.conditions_json,m.source_id
                   FROM families f JOIN family_memberships fm USING(family_pk)
                   JOIN measurements m USING(sequence_pk)
                   WHERE f.namespace=? AND f.accession=? AND m.value_real IS NOT NULL""",
                (namespace, accession),
            ).fetchall()
            grouped: dict[tuple[str, ...], dict[str, Any]] = {}
            for family_row in raw_family_rows:
                try:
                    conditions = json.loads(str(family_row["conditions_json"] or "{}"))
                except json.JSONDecodeError:
                    conditions = {}
                substrate = conditions.get("substrate_or_ligand")
                substrate_text = (
                    json.dumps(substrate, sort_keys=True, ensure_ascii=False)
                    if substrate not in (None, "", []) else ""
                )
                key = (
                    str(family_row["property_type"]), str(family_row["assay_system"]),
                    str(family_row["unit"] or ""), str(conditions.get("ec_number") or ""),
                    substrate_text, str(family_row["source_id"]),
                )
                group = grouped.setdefault(key, {"values": [], "sequences": set()})
                group["values"].append(float(family_row["value_real"]))
                group["sequences"].add(int(family_row["sequence_pk"]))
            for key, group in sorted(grouped.items()):
                property_type, assay_system, unit, ec_number, substrate_text, source_id = key
                values = group["values"]
                family_rows.append({
                    "namespace": namespace, "accession": accession,
                    "property_type": property_type, "assay_system": assay_system,
                    "unit": unit or None, "source_id": source_id,
                    "condition_context": {
                        "ec_number": ec_number or None,
                        "substrate_or_ligand": json.loads(substrate_text) if substrate_text else None,
                    },
                    "measurement_count": len(values), "sequence_count": len(group["sequences"]),
                    "minimum": min(values), "median": statistics.median(values),
                    "mean": statistics.fmean(values), "maximum": max(values),
                    "claim_limit": "family-, endpoint-, unit-, EC- and substrate-specific context; not a candidate measurement",
                })
    evidence_level = "exact-sequence measurement" if exact_rows else (
        "accession-linked experimental context" if accession_rows else
        "family-level experimental context" if family_rows else "no matched experimental evidence"
    )
    return MetricResult(
        metric_id="experimental_evidence_context",
        label="Local experimental evidence context",
        value={
            "status": (
                "exact_sequence" if exact_rows else "accession_context" if accession_rows
                else "family_context" if family_rows else "no_match"
            ),
            "exact_sequence_measurements": exact_rows,
            "exact_measurement_count": len(exact_rows),
            "accession_linked_measurements": accession_rows,
            "accession_measurement_count": len(accession_rows),
            "matched_families": [{"namespace": n, "accession": a} for n, a in sorted(families)],
            "family_context_summaries": family_rows,
            "family_measurement_count": sum(int(row["measurement_count"]) for row in family_rows),
        },
        unit=None,
        method="exact SHA-256 sequence match followed by endpoint-, unit-, assay-, EC- and substrate-stratified family aggregation in a local SQLite database",
        applicability="exact records are evidence for this sequence; family summaries are contextual priors, not candidate measurements",
        evidence_level=evidence_level,
        notes="Measurements with different assay systems or units are never pooled.",
    )

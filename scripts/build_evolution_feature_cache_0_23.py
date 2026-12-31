"""Build the frozen-split sequence/structure/evolution feature cache for v0.23."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_expanded_evidence_0_21 import (  # noqa: E402
    ENDPOINT_NAMES,
    _component_splits,
    _sample_assay,
    _valid_dms_row,
)
from protein_audit.evolution import EVOLUTION_FEATURE_COUNT, evolution_features  # noqa: E402
from protein_audit.mutation_fitness import MUTATION_FEATURE_COUNT  # noqa: E402
from protein_audit.structure import build_structure_context  # noqa: E402
from protein_audit.structure_fitness import (  # noqa: E402
    STRUCTURE_FEATURE_COUNT,
    combined_structure_mutation_features,
)


def _load_profiles(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["assay_profiles"], payload["profiles"]


def build(
    dms_archive: Path,
    metadata_path: Path,
    structure_archive: Path,
    profiles_path: Path,
    output: Path,
    assay_cap: int,
) -> None:
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[metadata["DMS_id"].notna() & metadata["target_seq"].notna()].copy()
    metadata_by_assay = {str(row.DMS_id): row for row in metadata.itertuples()}
    endpoint_by_assay = {
        str(row.DMS_id): ENDPOINT_NAMES.get(str(row.coarse_selection_type), "other")
        for row in metadata.itertuples()
    }
    assignments, split_audit = _component_splits(metadata)
    assay_profiles, profiles = _load_profiles(profiles_path)
    rows: dict[str, dict[str, list]] = {
        split: {
            "combined": [], "evolution": [], "label": [], "assay": [],
            "endpoint": [], "mutation": [], "target": [], "blosum": [],
        }
        for split in ("train", "valid", "test")
    }
    failures: dict[str, str] = {}
    contexts: dict[tuple[str, str], dict] = {}
    with zipfile.ZipFile(structure_archive) as structures, zipfile.ZipFile(dms_archive) as assays:
        structure_files = {
            Path(item.filename).stem: item
            for item in structures.infolist()
            if item.filename.lower().endswith(".pdb")
        }
        infos = sorted(
            (item for item in assays.infolist() if item.filename.endswith(".csv")),
            key=lambda item: item.filename,
        )
        for number, info in enumerate(infos, start=1):
            assay = Path(info.filename).stem
            row_meta = metadata_by_assay.get(assay)
            profile_id = assay_profiles.get(assay)
            if row_meta is None or assay not in assignments or profile_id is None:
                failures[assay] = "missing metadata, split, or evolutionary profile"
                continue
            uniprot = str(row_meta.UniProt_ID)
            target = str(row_meta.target_seq).strip().upper()
            structure_info = structure_files.get(uniprot)
            if structure_info is None:
                failures[assay] = f"no ProteinGym structure for {uniprot}"
                continue
            cache_key = (uniprot, target)
            if cache_key not in contexts:
                try:
                    text = structures.read(structure_info).decode("utf-8")
                    contexts[cache_key] = build_structure_context(text, target, structure_kind="alphafold")
                except (UnicodeDecodeError, ValueError) as exc:
                    failures[assay] = str(exc)
                    continue
            with assays.open(info) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text_handle:
                sampled = _sample_assay(csv.DictReader(text_handle), assay_cap)
            destination = rows[assignments[assay]]
            retained = 0
            for raw in sampled:
                parsed = _valid_dms_row(raw)
                if parsed is None:
                    continue
                reference, sequence, mutation_label, target_value, label, blosum = parsed
                combined = combined_structure_mutation_features(
                    reference, sequence, contexts[cache_key], mutation_label=mutation_label
                )
                evolutionary = evolution_features(profiles[profile_id], mutation_label)
                if (
                    len(combined) != MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT
                    or len(evolutionary) != EVOLUTION_FEATURE_COUNT
                ):
                    continue
                destination["combined"].append(combined)
                destination["evolution"].append(evolutionary)
                destination["label"].append(label)
                destination["assay"].append(assay)
                destination["endpoint"].append(endpoint_by_assay.get(assay, "other"))
                destination["mutation"].append(mutation_label)
                destination["target"].append(target_value)
                destination["blosum"].append(blosum)
                retained += 1
            print(f"Cache {number}/{len(infos)} {assignments[assay]} {assay}: {retained:,}", flush=True)
    arrays: dict[str, np.ndarray] = {}
    for split, values in rows.items():
        arrays[f"combined_{split}"] = np.asarray(values["combined"], dtype=np.float32)
        arrays[f"evolution_{split}"] = np.asarray(values["evolution"], dtype=np.float32)
        arrays[f"label_{split}"] = np.asarray(values["label"], dtype=np.int8)
        arrays[f"assay_{split}"] = np.asarray(values["assay"], dtype=str)
        arrays[f"endpoint_{split}"] = np.asarray(values["endpoint"], dtype=str)
        arrays[f"mutation_{split}"] = np.asarray(values["mutation"], dtype=str)
        arrays[f"target_{split}"] = np.asarray(values["target"], dtype=np.float32)
        arrays[f"blosum_{split}"] = np.asarray(values["blosum"], dtype=np.float32)
    arrays["audit_json"] = np.asarray(json.dumps({
        "schema_version": "protein-audit-v023-feature-cache/1.0",
        "split": split_audit,
        "assay_cap": assay_cap,
        "rows": {split: len(values["label"]) for split, values in rows.items()},
        "structure_count": len(contexts),
        "failures": failures,
        "source_profiles": str(profiles_path),
    }, sort_keys=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    print(json.dumps({
        "output": str(output),
        "bytes": output.stat().st_size,
        "rows": {split: len(values["label"]) for split, values in rows.items()},
        "failures": len(failures),
    }, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dms-archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assay-cap", type=int, default=5000)
    args = parser.parse_args()
    build(args.dms_archive, args.metadata, args.structures, args.profiles, args.output, args.assay_cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

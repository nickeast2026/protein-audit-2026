"""Portable, integrity-checked collections of curated local function evidence."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import __version__
from .functional import load_functional_asset
from .reference_bundle import REFERENCE_BUNDLE_SCHEMA, load_reference_bundle_text
from .sequence_function import build_function_library, load_function_library


FUNCTION_PACK_SCHEMA = "protein-audit-function-pack/1.0"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def build_function_pack(
    named_inputs: list[tuple[str, str]],
    *,
    name: str,
    description: str = "",
) -> dict[str, Any]:
    if not name.strip():
        raise ValueError("function pack name cannot be empty")
    assets: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    reference_assets: dict[str, dict[str, Any]] = {}
    for source_name, text in named_inputs:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {source_name}: {exc}") from exc
        if raw.get("schema_version") == FUNCTION_PACK_SCHEMA:
            nested = load_function_pack(data=text)
            assets.extend(nested["function_library"]["entries"])
            reference_assets.update(nested.get("reference_assets") or {})
            sources.append({
                "name": Path(source_name).name,
                "kind": "function_pack",
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
            continue
        if raw.get("schema_version") == REFERENCE_BUNDLE_SCHEMA:
            loaded = load_reference_bundle_text(text)
            if not loaded.functional_annotations_data:
                raise ValueError(f"reference bundle {source_name} has no functional annotations")
            asset = load_functional_asset(None, loaded.functional_annotations_data)
            entry_id = str(asset.get("uniprot_accession") or (asset.get("function") or {}).get("name") or loaded.reference.identifier)
            reference_assets[entry_id] = {
                "reference_identifier": loaded.reference.identifier,
                "structure": loaded.structure_data,
                "structure_kind": loaded.structure_kind,
                "structure_chain": loaded.structure_chain,
            }
            input_kind = "reference_bundle"
        else:
            asset = load_functional_asset(None, text)
            input_kind = "functional_reference"
        assets.append(asset)
        sources.append({
            "name": Path(source_name).name,
            "kind": input_kind,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    library = build_function_library(assets)
    pack = {
        "schema_version": FUNCTION_PACK_SCHEMA,
        "name": name.strip(),
        "description": description.strip(),
        "created_by": {"package": "protein-audit", "version": __version__},
        "entry_count": library["entry_count"],
        "function_library": library,
        "reference_assets": reference_assets,
        "sources": sources,
    }
    pack["integrity"] = {
        "function_library_sha256": _digest(library),
        "reference_assets_sha256": _digest(reference_assets),
        "payload_sha256": _digest(pack),
    }
    return pack


def function_pack_json(pack: dict[str, Any]) -> str:
    return json.dumps(pack, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_function_pack(path: str | Path | None = None, data: str | None = None) -> dict[str, Any]:
    if path is None and data is None:
        raise ValueError("provide a function pack path or data")
    text = data if data is not None else Path(str(path)).read_text(encoding="utf-8-sig")
    try:
        pack = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid function-pack JSON: {exc}") from exc
    if pack.get("schema_version") != FUNCTION_PACK_SCHEMA:
        raise ValueError(f"function pack must use schema_version {FUNCTION_PACK_SCHEMA}")
    library = pack.get("function_library")
    if not isinstance(library, dict):
        raise ValueError("function pack is missing function_library")
    load_function_library(None, json.dumps(library))
    reference_assets = pack.get("reference_assets") or {}
    integrity = pack.get("integrity") or {}
    payload = {key: value for key, value in pack.items() if key != "integrity"}
    if integrity.get("payload_sha256") != _digest(payload):
        raise ValueError("function pack payload hash does not match its contents")
    if integrity.get("function_library_sha256") != _digest(library):
        raise ValueError("function pack library hash does not match its contents")
    if integrity.get("reference_assets_sha256") != _digest(reference_assets):
        raise ValueError("function pack reference-asset hash does not match its contents")
    if int(pack.get("entry_count", -1)) != len(library["entries"]):
        raise ValueError("function pack entry_count does not match its library")
    return pack


def library_from_pack_or_library(path: str | None, data: str | None) -> dict[str, Any] | None:
    library, _pack = load_function_asset_context(path, data)
    return library


@lru_cache(maxsize=4)
def _load_function_asset_text(text: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid function asset JSON: {exc}") from exc
    if raw.get("schema_version") == FUNCTION_PACK_SCHEMA:
        pack = load_function_pack(data=text)
        return pack["function_library"], pack
    library = load_function_library(None, text)
    if library is None:
        raise ValueError("function library is empty")
    return library, None


@lru_cache(maxsize=4)
def _read_function_asset_path(path: str, modified_ns: int, size: int) -> str:
    del modified_ns, size
    return Path(path).read_text(encoding="utf-8-sig")


def load_function_asset_context(
    path: str | None,
    data: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not path and not data:
        return None, None
    if data is not None:
        text = data
    else:
        resolved = Path(str(path)).resolve()
        stat = resolved.stat()
        text = _read_function_asset_path(str(resolved), stat.st_mtime_ns, stat.st_size)
    return _load_function_asset_text(text)

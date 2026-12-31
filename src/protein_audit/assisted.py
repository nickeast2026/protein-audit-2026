"""Offline v11 inference from supplied parent, structure, profile and ESM assets."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import pickle
import time
from pathlib import Path
from typing import Any

from .sequence import parse_fasta
from .structure import build_structure_context
from .structure_fitness import combined_structure_mutation_features
from .mutation_fitness import mutation_label_from_sequences
from .evolution import build_weighted_profile, iter_a2m_sequences, evolution_features
from .esm2 import FEATURE_NAMES, DEFAULT_MODEL_NAME, esm2_variant_features

ENDPOINTS = ('activity', 'binding', 'expression', 'stability', 'organismal_fitness')


def _estimator(model_dir: Path, name: str, manifest: dict):
    path = model_dir / (name + '.pkl')
    record = manifest['files'].get(path.name)
    if record is None:
        raise ValueError(f'Model manifest omits {path.name}')
    payload = path.read_bytes()
    if len(payload) != record['bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
        raise ValueError(f'Model integrity check failed for {path.name}')
    return pickle.loads(payload)


def predict(native, esm, assays, endpoints, model_dir: Path):
    import numpy as np
    import sklearn
    from joblib import parallel_backend
    from .assisted_recipe import _rank_within_assay, _rsalor_interactions

    if native.ndim != 2 or native.shape[1] != 213 or esm.shape != (len(native), 6):
        raise ValueError('Expected native features (n,213) and ESM features (n,6)')
    if len(native) == 0 or len(assays) != len(native) or len(endpoints) != len(native):
        raise ValueError('A nonempty cohort and matching metadata are required')
    if not np.isfinite(native).all() or not np.isfinite(esm).all():
        raise ValueError('Feature arrays must be finite')
    manifest = json.loads((model_dir / 'model-manifest.json').read_text())
    if manifest.get('schema') != 'protein-audit-assisted-v11/1':
        raise ValueError('Unsupported Assisted model manifest')
    if sklearn.__version__ != manifest['sklearn_version']:
        raise RuntimeError('Install the scikit-learn version recorded in the model manifest')
    built = _rank_within_assay(np.concatenate((_rsalor_interactions(native), esm), axis=1), assays)
    with parallel_backend('sequential'):
        scores = _estimator(model_dir, 'global', manifest).predict(built)
        for endpoint in ENDPOINTS:
            rows = np.flatnonzero(endpoints == endpoint)
            if len(rows):
                local = _estimator(model_dir, endpoint, manifest).predict(built[rows])
                scores[rows] = 0.5 * scores[rows] + 0.5 * local
    return scores


def evaluate(
    candidates_text: str,
    parent_text: str,
    structure_text: str,
    alignment_text: str,
    model_dir: Path,
    *,
    endpoint: str = 'activity',
    esm_cache: dict[str, Any] | None = None,
    esm_model_dir: Path | None = None,
    alignment_weights: list[float] | None = None,
) -> dict[str, Any]:
    import numpy as np

    started=time.perf_counter()
    parents = parse_fasta(parent_text)
    if len(parents) != 1:
        raise ValueError('Parent FASTA must contain exactly one sequence')
    if endpoint not in ENDPOINTS:
        raise ValueError('Choose an endpoint supported by the Assisted specialists')
    candidates = parse_fasta(candidates_text)
    if not candidates or len({r.identifier for r in candidates}) != len(candidates):
        raise ValueError('Candidate FASTA must have nonempty, unique identifiers')
    parent = parents[0].sequence
    parent_hash = hashlib.sha256(parent.encode('ascii')).hexdigest()
    stage=time.perf_counter()
    structure = build_structure_context(structure_text, parent)
    timings={'supplied_structure_context':time.perf_counter()-stage}
    stage=time.perf_counter()
    alignment = list(iter_a2m_sequences(io.StringIO(alignment_text)))
    if alignment_weights is not None and len(alignment_weights) != len(alignment):
        raise ValueError('Supply one alignment weight per sequence')
    profile = build_weighted_profile(alignment, weights=alignment_weights)
    timings['supplied_alignment_profile']=time.perf_counter()-stage
    if profile['query_reference_sequence'] != parent:
        raise ValueError('The alignment query must match the supplied parent sequence')
    labels = [mutation_label_from_sequences(parent, r.sequence) for r in candidates]
    usable_labels = [label for label in labels if label]
    stage=time.perf_counter()
    if esm_cache is None:
        if esm_model_dir is None:
            raise ValueError('Supply a parent-verified ESM feature cache or local ESM-2 weights')
        esm_cache = esm2_variant_features(parent, usable_labels, esm_model_dir)
    timings['esm_cache_or_local_inference']=time.perf_counter()-stage
    if esm_cache.get('parent_sha256') != parent_hash:
        raise ValueError('ESM feature cache parent SHA-256 does not match the supplied parent')
    if esm_cache.get('model') != DEFAULT_MODEL_NAME:
        raise ValueError('ESM feature cache must identify the trained 650M checkpoint')
    if esm_cache.get('feature_names') != list(FEATURE_NAMES):
        raise ValueError('ESM feature cache has an incompatible feature order')
    by_mutation = {}
    for item in esm_cache.get('features', []):
        label = item['mutation']
        if label in by_mutation and by_mutation[label] != item['features']:
            raise ValueError('Conflicting cached features for the same mutation')
        by_mutation[label] = item['features']
    rows, native_rows, esm_rows, eligible = [], [], [], []
    stage=time.perf_counter()
    for record, label in zip(candidates, labels, strict=True):
        row = {'identifier': record.identifier, 'mutation': label or '', 'status': 'withheld', 'score': None}
        if not label:
            row['reason'] = 'Requires canonical substitutions relative to the supplied parent'
        else:
            native = combined_structure_mutation_features(parent, record.sequence, structure, mutation_label=label)
            features = by_mutation.get(label)
            if len(native) != 195:
                row['reason'] = 'Substitution lacks a mapped structural context'
            elif features is None:
                row['reason'] = 'ESM features unavailable for this substitution'
            else:
                esm = [float(features[name]) for name in FEATURE_NAMES]
                if not np.isfinite(esm).all():
                    raise ValueError('ESM feature cache contains a nonfinite value')
                eligible.append(len(rows))
                native_rows.append(native + evolution_features(profile, label))
                esm_rows.append(esm)
                row.update(status='scored', reason='Development model; generalization to this cohort is unverified')
        rows.append(row)
    timings['native_candidate_features']=time.perf_counter()-stage
    stage=time.perf_counter()
    if eligible:
        count = len(eligible)
        scores = predict(np.asarray(native_rows, dtype=np.float32), np.asarray(esm_rows, dtype=np.float32),
                         np.array(['candidate_cohort'] * count), np.array([endpoint] * count), model_dir)
        for index, score in zip(eligible, scores, strict=True):
            rows[index]['score'] = float(score)
    timings['assisted_cohort_inference']=time.perf_counter()-stage
    timings['total']=time.perf_counter()-started
    return {
        'schema': 'protein-audit-assisted-cohort/1', 'parent_sha256': parent_hash,
        'endpoint': endpoint, 'candidate_count': len(rows), 'scored_count': len(eligible), 'rows': rows,
        'inputs_sha256': {name: hashlib.sha256(text.encode()).hexdigest() for name, text in
                         [('candidates', candidates_text), ('structure', structure_text), ('alignment', alignment_text)]},
        'model_manifest_sha256': hashlib.sha256((model_dir / 'model-manifest.json').read_bytes()).hexdigest(),
        'external_network': False,
        'timings_seconds':timings,
        'timing_scope':'Supplied structures and alignments. Structure prediction and homology search are excluded. ESM cache loading is distinct from live weight inference.',
        'claim_limit': 'Candidate-cohort percentile normalization. Scores depend on the supplied cohort and are not calibrated probabilities. The recipe was developed on historical test data.',
    }


def render_result(result: dict) -> str:
    rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(row[key]) if row[key] is not None else "")}</td>'
                   for key in ('identifier', 'mutation', 'status', 'score', 'reason')) + '</tr>' for row in result['rows'])
    return ('<!doctype html><html><meta charset="utf-8"><title>Protein Audit Assisted</title>'
            '<style>body{font:16px system-ui;margin:2rem;max-width:80rem}td,th{padding:.5rem;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>'
            '<h1>Protein Audit Assisted</h1><p>' + html.escape(result['claim_limit']) + '</p>'
            '<table><thead><tr><th>Identifier</th><th>Mutation</th><th>Status</th><th>Score</th><th>Evidence</th></tr></thead><tbody>'
            + rows + '</tbody></table></html>')


def write_results(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / 'assisted-results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (output / 'assisted-report.html').write_text(render_result(result), encoding='utf-8')
    with (output / 'assisted-predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['identifier', 'mutation', 'status', 'score', 'reason'])
        writer.writeheader()
        writer.writerows(result['rows'])

"""Optional local NetSolP ESM12 ONNX inference adapter.

The adapter contains no downloader and makes no network calls. Model assets are
loaded only from an explicitly configured local path.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

from .models import MetricResult


ESM12_TOKEN_INDEX = {
    residue: index
    for residue, index in zip(
        "LAGVSERTIDPKQNFYM HWCXBUZO.-".replace(" ", ""),
        range(4, 31),
        strict=True,
    )
}
ESM12_UNK = 3
ESM12_CLS = 32
NETSOLP_MAX_RESIDUES = 1022


def tokenize_esm12(sequence: str):
    import numpy as np

    truncated = sequence[:NETSOLP_MAX_RESIDUES]
    tokens = np.empty((1, len(truncated) + 1), dtype=np.int64)
    tokens[0, 0] = ESM12_CLS
    tokens[0, 1:] = [ESM12_TOKEN_INDEX.get(residue, ESM12_UNK) for residue in truncated]
    lengths = np.asarray([len(truncated)], dtype=np.int64)
    mask = np.ones(tokens.shape, dtype=np.bool_)
    mask[0, 0] = False
    return tokens, lengths, mask


@lru_cache(maxsize=2)
def _session(model_path: str):
    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError(
            "NetSolP inference requires the optional 'netsolp' dependencies: "
            "install protein-audit[netsolp]"
        ) from exc
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


@lru_cache(maxsize=16)
def _model_digest(model_path: str) -> str:
    return hashlib.sha256(Path(model_path).read_bytes()).hexdigest()


def _model_files(model_path: str | Path) -> list[Path]:
    path = Path(model_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        expected = [path / f"Solubility_ESM12_{index}_quantized.onnx" for index in range(5)]
        missing = [item.name for item in expected if not item.is_file()]
        if missing:
            raise ValueError(f"NetSolP model directory is missing: {', '.join(missing)}")
        return expected
    raise ValueError(f"NetSolP model path does not exist: {path}")


def predict_netsolp_esm12(sequence: str, model_path: str | Path) -> tuple[float, tuple[str, ...]]:
    tokens, lengths, mask = tokenize_esm12(sequence)
    probabilities: list[float] = []
    digests: list[str] = []
    for path in _model_files(model_path):
        resolved = str(path.resolve())
        session = _session(resolved)
        inputs = session.get_inputs()
        if len(inputs) != 3:
            raise RuntimeError(f"expected three NetSolP model inputs, found {len(inputs)}")
        raw = session.run(
            None,
            {
                inputs[0].name: tokens,
                inputs[1].name: lengths,
                inputs[2].name: mask,
            },
        )[0]
        logit = float(raw.reshape(-1)[0])
        probabilities.append(1.0 / (1.0 + math.exp(-logit)))
        digests.append(_model_digest(resolved))
    return sum(probabilities) / len(probabilities), tuple(digests)


def netsolp_metrics(sequence: str, model_path: str | None) -> list[MetricResult]:
    if not model_path:
        return []
    model_files = _model_files(model_path)
    probability, digests = predict_netsolp_esm12(sequence, model_path)
    truncation_note = (
        f"Sequence was truncated from {len(sequence)} to {NETSOLP_MAX_RESIDUES} residues, matching the upstream adapter. "
        if len(sequence) > NETSOLP_MAX_RESIDUES
        else ""
    )
    return [
        MetricResult(
            metric_id="netsolp_ecoli_solubility_probability",
            label="NetSolP E. coli soluble-expression probability",
            value=round(probability, 6),
            unit="probability",
            method=(
                "NetSolP 1.0 five-checkpoint ESM12 ensemble, local ONNX inference"
                if len(model_files) == 5
                else "NetSolP 1.0 single ESM12 checkpoint, local ONNX inference"
            ),
            applicability="soluble expression in E. coli; not intrinsic thermodynamic solubility and not calibrated for other hosts",
            evidence_level=(
                "published machine-learning ensemble"
                if len(model_files) == 5
                else "single published-model checkpoint; experimental relative to the five-model ensemble"
            ),
            citation_keys=("netsolp2021",),
            notes=(
                f"{truncation_note}Model SHA-256: {', '.join(digests)}. Local inference only."
                + (" Single-checkpoint output is not the full upstream five-model ensemble." if len(model_files) == 1 else "")
            ),
        )
    ]

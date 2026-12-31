"""Where the ESM-2 development assets live, in one place.

Seven scripts located these assets by embedding one machine's paths -
``external feature directory`` for the cached feature arrays and
``external weight directory`` for the 650M weights. That worked on the
machine they were written on and crashed everywhere else, which stopped
mattering only for as long as the repository was never cloned.

Neither asset ships. The feature arrays are several hundred megabytes and the
weights are 2.43 GB, against a 150 MB release budget and a storage policy that
keeps checkpoints and large databases external. So the question is not how to
bundle them but how to find them, and how to fail when they are absent.

Resolution order, for both assets:

1. the environment variable, if set
2. ``assets/esm2-features`` or ``assets/esm2-weights`` beside the repository
3. otherwise absent

``PROTEIN_AUDIT_ESM_FEATURES`` keeps its existing name; it was already read by
``iterate_mutation_head_0_24`` and named in ``reproduce_0_24``'s skip reason, and
renaming it would break whatever has it set. ``PROTEIN_AUDIT_ESM2_WEIGHTS`` is
new and matches ``verify_esm2_port_0_25``'s ``--model-dir``.

``require_*`` raises SystemExit naming the variable and what was looked for,
because a stage that cannot run should say what would let it run. ``have_*``
answers the same question without raising, so ``reproduce_0_24`` can list a
stage as skipped rather than discovering the problem by crashing into it.
"""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEATURES_VARIABLE = "PROTEIN_AUDIT_ESM_FEATURES"
WEIGHTS_VARIABLE = "PROTEIN_AUDIT_ESM2_WEIGHTS"
FEATURE_FALLBACK = ROOT / "assets" / "esm2-features"
WEIGHTS_FALLBACK = ROOT / "assets" / "esm2-weights"
# Any one of these is enough to call a directory the weights directory; the port
# verification checks the contents properly, this only has to locate them.
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def esm2_feature_dir() -> Path:
    value = os.environ.get(FEATURES_VARIABLE)
    return Path(value) if value else FEATURE_FALLBACK


def esm2_weights_dir() -> Path:
    value = os.environ.get(WEIGHTS_VARIABLE)
    return Path(value) if value else WEIGHTS_FALLBACK


def have_features(*splits: str) -> bool:
    directory = esm2_feature_dir()
    wanted = splits or ("test",)
    return all((directory / f"esm2_features_{split}.npy").is_file() for split in wanted)


def have_weights() -> bool:
    directory = esm2_weights_dir()
    return directory.is_dir() and any((directory / n).is_file() for n in WEIGHT_FILES)


def require_features(*splits: str) -> Path:
    """The feature directory, or a SystemExit that says how to supply one."""

    directory = esm2_feature_dir()
    wanted = splits or ("test",)
    missing = [s for s in wanted if not (directory / f"esm2_features_{s}.npy").is_file()]
    if missing:
        raise SystemExit(
            f"ESM-2 feature arrays not found in {directory}\n"
            f"  missing: {', '.join(f'esm2_features_{s}.npy' for s in missing)}\n"
            f"  set {FEATURES_VARIABLE} to the directory holding them, or place them "
            f"in {FEATURE_FALLBACK}\n"
            f"  they are an external development asset and are not shipped"
        )
    return directory


def require_weights() -> Path:
    """The weights directory, or a SystemExit that says how to supply one."""

    directory = esm2_weights_dir()
    if not have_weights():
        raise SystemExit(
            f"ESM-2 650M weights not found in {directory}\n"
            f"  expected one of: {', '.join(WEIGHT_FILES)}\n"
            f"  set {WEIGHTS_VARIABLE} to the directory holding them, or place them "
            f"in {WEIGHTS_FALLBACK}\n"
            f"  they are 2.43 GB, an external asset, and are not shipped"
        )
    return directory

"""Generate a deterministic non-biological 10,000-sequence scale fixture."""

from __future__ import annotations

import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "validation" / "ten-thousand-campaign" / "input.fasta"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
BASE = (
    "MSTAEKQLAEAIADKAGVEVVEPGDKVEVTVEDEGDTLVVDFDREGKLTKELGADVVVV"
    "DSGDGVTHVVEEAPEGTTVEELKKAGVEVVEAPNATPEQVKAALEAGADVVVVSPEDGT"
    "LVEELKKAAGADVVVTDPETGEVVKAALEAGADVVVVEP"
)


def main() -> None:
    randomizer = random.Random(20260807)
    sequences: list[str] = []
    for index in range(10_000):
        if index and index % 997 == 0:
            sequence = sequences[index - 1]
        else:
            residues = list(BASE)
            mutation_count = 10 + (index % 31)
            for position in randomizer.sample(range(1, len(residues)), mutation_count):
                choices = ALPHABET.replace(residues[position], "")
                residues[position] = randomizer.choice(choices)
            sequence = "".join(residues)
        sequences.append(sequence)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        for index, sequence in enumerate(sequences, start=1):
            handle.write(f">design_{index:05d} deterministic_scale_fixture\n{sequence}\n")
    print(f"{OUTPUT}: {len(sequences)} sequences, {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()

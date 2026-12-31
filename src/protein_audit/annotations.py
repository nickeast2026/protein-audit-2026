"""Construct-aware sequence annotations kept separate from risk findings."""

from __future__ import annotations

import re

from .models import Annotation


EXACT_TAGS = {
    "DYKDDDDK": ("construct.flag_tag", "FLAG epitope tag", "epitope tag", ("epitope_tags2022",)),
    "WSHPQFEK": ("construct.strep_ii", "Strep-tag II", "affinity tag", ("schmidt_skerra2007",)),
    "YPYDVPDYA": ("construct.ha_tag", "HA epitope tag", "epitope tag", ("epitope_tags2022",)),
    "EQKLISEEDL": ("construct.myc_tag", "c-Myc epitope tag", "epitope tag", ("epitope_tags2022",)),
    "GKPIPNPLLGLDST": ("construct.v5_tag", "V5 epitope tag", "epitope tag", ("epitope_tags2022",)),
    "SRLEEELRRRLTE": ("construct.alfa_tag", "ALFA tag", "epitope tag", ("epitope_tags2022",)),
    "MASMTGGQQMG": ("construct.t7_tag", "T7 epitope tag", "epitope tag", ("epitope_tags2022",)),
}

PROTEASE_MOTIFS = {
    "ENLYFQG": ("construct.tev_site", "TEV protease site", 6, ("peptidecutter_rules",)),
    "ENLYFQS": ("construct.tev_site", "TEV protease site", 6, ("peptidecutter_rules",)),
    "LEVLFQGP": ("construct.hrv3c_site", "HRV 3C protease site", 6, ("hrv3c2020",)),
    "DDDDK": ("construct.enterokinase_site", "Enterokinase site", 5, ("enterokinase2008",)),
    "IEGR": ("construct.factor_xa_site", "Factor Xa site", 4, ("factorxa2008",)),
    "IDGR": ("construct.factor_xa_site", "Factor Xa site", 4, ("factorxa2008",)),
    "LVPRGS": ("construct.thrombin_site", "Thrombin site", 4, ("peptidecutter_rules",)),
}


def _annotation(
    annotation_id: str,
    category: str,
    label: str,
    description: str,
    sequence: str,
    start_zero: int,
    end_zero: int,
    confidence: str,
    evidence: str,
    citations: tuple[str, ...] = (),
    details: dict[str, object] | None = None,
) -> Annotation:
    return Annotation(
        annotation_id=annotation_id,
        category=category,
        label=label,
        description=description,
        start=start_zero + 1,
        end=end_zero,
        matched_sequence=sequence[start_zero:end_zero],
        confidence=confidence,
        evidence_level=evidence,
        citation_keys=citations,
        details=details or {},
    )


def annotate_construct(sequence: str) -> list[Annotation]:
    annotations: list[Annotation] = []
    for motif, (annotation_id, label, category, citations) in EXACT_TAGS.items():
        for match in re.finditer(re.escape(motif), sequence):
            location = "terminal" if match.start() < 20 or len(sequence) - match.end() < 20 else "internal"
            annotations.append(
                _annotation(
                    annotation_id,
                    category,
                    label,
                    f"Exact {label} sequence detected in a {location} region.",
                    sequence,
                    match.start(),
                    match.end(),
                    "high",
                    "exact sequence match",
                    citations,
                    {"location": location},
                )
            )

    for match in re.finditer(r"H{6,}", sequence):
        location = "N-terminal" if match.start() < 20 else ("C-terminal" if len(sequence) - match.end() < 20 else "internal")
        annotations.append(
            _annotation(
                "construct.polyhistidine_tag",
                "affinity tag",
                "Polyhistidine tag-like region",
                f"{len(match.group(0))} consecutive histidines in a {location} region are consistent with a His tag.",
                sequence,
                match.start(),
                match.end(),
                "high" if location != "internal" else "medium",
                "sequence-pattern annotation",
                ("hochuli1988",),
                {"histidine_count": len(match.group(0)), "location": location},
            )
        )

    for motif, (annotation_id, label, cut_offset, citations) in PROTEASE_MOTIFS.items():
        for match in re.finditer(re.escape(motif), sequence):
            cut_after = match.start() + cut_offset
            annotations.append(
                _annotation(
                    annotation_id,
                    "engineered protease site",
                    label,
                    f"Exact commonly engineered {label} motif; expected cleavage is after residue {cut_after}.",
                    sequence,
                    match.start(),
                    match.end(),
                    "high",
                    "exact consensus sequence match",
                    citations,
                    {"cut_after": cut_after},
                )
            )

    for match in re.finditer(r"(?:GGGGS){1,}", sequence):
        annotations.append(
            _annotation(
                "construct.gly_ser_linker",
                "linker",
                "Gly/Ser-rich flexible linker",
                "A repeated GGGGS unit is commonly used as a flexible recombinant-protein linker.",
                sequence,
                match.start(),
                match.end(),
                "high",
                "exact linker-pattern match",
            )
        )

    for match in re.finditer(r"CC..CC", sequence):
        annotations.append(
            _annotation(
                "fluorophore.tetracysteine",
                "fluorophore-binding tag",
                "Tetracysteine fluorophore-binding motif",
                "CCXXCC is compatible with FlAsH/ReAsH labeling; folding and cysteine accessibility still determine labeling.",
                sequence,
                match.start(),
                match.end(),
                "high",
                "exact motif match",
                ("griffin1998",),
            )
        )

    if 180 <= len(sequence) <= 300:
        for match in re.finditer(r"[A-Z]YG", sequence):
            position = match.start() + 1
            if not 45 <= position <= 90:
                continue
            downstream = sequence[match.end() :]
            arg_support = "R" in downstream[15:45]
            glu_support = "E" in downstream[120:180]
            if arg_support and glu_support:
                annotations.append(
                    _annotation(
                        "fluorophore.gfp_like_chromophore",
                        "autocatalytic chromophore candidate",
                        "GFP-like chromophore tripeptide candidate",
                        "An XYG motif occurs in a GFP-like positional context with downstream Arg/Glu support. Sequence evidence alone cannot establish a fluorescent-protein fold or fluorescence.",
                        sequence,
                        match.start(),
                        match.end(),
                        "medium",
                        "contextual sequence heuristic",
                        ("gfp_structure1996",),
                        {"chromophore_start": position, "arg_support": True, "glu_support": True},
                    )
                )

    return sorted(annotations, key=lambda item: (item.start, item.end, item.annotation_id))


def masked_low_complexity_regions(annotations: list[Annotation]) -> list[tuple[int, int]]:
    """Return zero-based ranges for intentional construct elements."""
    maskable = {
        "construct.polyhistidine_tag",
        "construct.gly_ser_linker",
    }
    return [(item.start - 1, item.end) for item in annotations if item.annotation_id in maskable]

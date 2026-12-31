"""Deterministic, auditable planning for a first purchase plate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


FIRST_PLATE_GOALS = (
    "balanced",
    "activity",
    "expression",
    "folding-stability",
    "function-preservation",
    "binding",
)

FIRST_PLATE_PLANNING_MODES = ("adaptive", "fixed")


_EVIDENCE_PRECEDENCE = {
    "balanced": [
        "explicit purchase gates and functional-site preservation",
        "declared upstream design objectives",
        "exact same-context measurements when present",
        "applicable assay-specific stability",
        "detected mutation-library substitution plausibility",
        "supported soluble-expression prescreens",
        "general sequence liabilities and Protein-Sol context",
    ],
    "activity": [
        "explicit purchase gates and functional-site preservation",
        "exact same-assay beneficial activity evidence when present",
        "declared activity or design objectives",
        "applicable mutation/stability evidence",
        "detected mutation-library substitution plausibility",
        "supported soluble-expression prescreens as procurement-risk context",
    ],
    "expression": [
        "explicit purchase gates and production-route compatibility",
        "exact soluble yield or soluble fraction when present",
        "NetSolP and supported empirical soluble-expression predictions",
        "Protein-Sol sequence context",
        "declared design objectives and applicable stability evidence",
        "mutation-library substitution plausibility",
    ],
    "folding-stability": [
        "explicit purchase gates and functional-site preservation",
        "applicable miniprotein or parent-relative mutation stability",
        "declared structure/stability objectives",
        "detected mutation-library substitution plausibility",
        "supported soluble-expression prescreens as secondary context",
    ],
    "function-preservation": [
        "explicit purchase gates and curated functional-site preservation",
        "supported function and consistent domain architecture",
        "declared functional or structural objectives",
        "applicable stability and mutation-library evidence",
        "supported soluble-expression prescreens as secondary context",
    ],
    "binding": [
        "explicit purchase gates and curated binding-site preservation",
        "binding hypotheses, supported function and domain architecture",
        "declared interface or binding objectives",
        "applicable stability and mutation-library evidence",
        "supported soluble-expression prescreens as secondary context",
    ],
}


def _library_class(
    *,
    candidate_count: int,
    total_capacity: int,
    family_count: int,
    singleton_family_count: int,
    first_plate_method: dict[str, Any],
) -> str:
    if candidate_count <= total_capacity:
        return "complete-library"
    if bool(first_plate_method.get("fixed_construct_detected")):
        return "fixed-construct-mutation-library"
    if int(first_plate_method.get("detected_mutation_family_count") or 0) >= 2:
        return "mixed-related-mutation-families"
    singleton_fraction = singleton_family_count / max(family_count, 1)
    if family_count >= 8 and singleton_fraction >= 0.50:
        return "heterogeneous-or-reference-free-library"
    if family_count >= 8:
        return "many-family-library"
    if family_count >= 2:
        return "small-mixed-family-library"
    return "single-family-general-library"


def _allocation_fractions(library_class: str, goal: str) -> tuple[float, float]:
    """Return family and coverage fractions; exploitation receives the remainder."""
    if library_class == "complete-library":
        family_fraction, coverage_fraction = 0.0, 0.0
    elif library_class == "fixed-construct-mutation-library":
        family_fraction, coverage_fraction = 0.0, 0.25
    elif library_class == "mixed-related-mutation-families":
        family_fraction, coverage_fraction = 0.25, 0.25
    elif library_class == "heterogeneous-or-reference-free-library":
        family_fraction, coverage_fraction = 0.35, 0.20
    elif library_class == "many-family-library":
        family_fraction, coverage_fraction = 0.30, 0.20
    elif library_class == "small-mixed-family-library":
        family_fraction, coverage_fraction = 0.20, 0.20
    else:
        family_fraction, coverage_fraction = 0.0, 0.25

    if goal in {"activity", "folding-stability", "binding"}:
        coverage_fraction = max(0.10, coverage_fraction - 0.05)
    elif goal == "function-preservation" and family_fraction:
        family_fraction = min(0.40, family_fraction + 0.05)
    return family_fraction, coverage_fraction


def _recommended_family_cap(
    *, library_class: str, non_control_capacity: int, family_count: int
) -> int | None:
    if library_class in {
        "complete-library",
        "fixed-construct-mutation-library",
        "single-family-general-library",
    }:
        return None
    if family_count < 2 or non_control_capacity < 1:
        return None
    # This is the smallest cap that can theoretically fill the plate while
    # distributing wells across every inferred family.
    return max(1, math.ceil(non_control_capacity / family_count))


def _evidence_advisories(
    *,
    library_class: str,
    reference_supplied: bool,
    first_plate_method: dict[str, Any],
    evolution_profile_supplied: bool | None = None,
) -> list[dict[str, str]]:
    """Warn when the ranking is running on weaker evidence than it could.

    A mutation library ranked against an inferred consensus is a materially
    different configuration from one ranked against a supplied parent, and until
    now nothing told the user which of the two they were in.

    The measured difference is recorded in
    ``validation/enrichment-reconciliation-0.24``: on 38 held ProteinGym assays
    with a supplied parent, sequence evidence lifts the measured mean of the
    first 96 wells by +0.354 against BLOSUM62's +0.230, and an evolutionary
    profile takes that to +0.420. On five landscapes ranked against a computed
    consensus with no profile, the same ranking merely ties BLOSUM62.
    """

    advisories: list[dict[str, str]] = []
    mutation_library = library_class in {
        "fixed-construct-mutation-library", "mixed-related-mutation-families"
    }
    if mutation_library and not reference_supplied:
        advisories.append({
            "code": "inferred_consensus_parent",
            "severity": "important",
            "finding": (
                "this library was ranked against a consensus computed from the candidates "
                "themselves, because no parent was supplied with --reference"
            ),
            "consequence": (
                "every mutation call, and therefore the parent-relative substitution "
                "evidence, is measured against an inferred parent that may not be the "
                "experimental wild type"
            ),
            "action": (
                "supply the true parent with --reference parent.fasta and re-run; on held "
                "public assays a supplied parent is the difference between clearly beating "
                "a BLOSUM62 ordering and roughly matching it"
            ),
        })
    # ``None`` means the caller did not say. Only an explicit ``False`` earns the
    # advisory, so a caller predating this argument keeps its previous output
    # rather than gaining a warning it has no way to clear.
    if mutation_library and evolution_profile_supplied is False:
        advisories.append({
            "code": "no_evolutionary_profile",
            "severity": "important",
            "finding": (
                "this library was ranked without an evolutionary profile, because none "
                "was configured for the reference backbone"
            ),
            "consequence": (
                "the mutation evidence carries no family conservation signal, which is "
                "the largest single contributor to first-96 enrichment after the "
                "parent-relative substitution evidence itself"
            ),
            "action": (
                "build one offline from a local alignment with "
                "'protein-audit build-evolution-profile msa.a2m --output profile.json' "
                "and supply it with --evolution-profile; on 38 held public assays a "
                "profile is worth +0.082 of measured first-96 mean"
            ),
        })
    return advisories


def build_first_plate_plan(
    *,
    candidate_count: int,
    total_capacity: int,
    control_count: int,
    goal: str,
    planning_mode: str,
    family_clustering: dict[str, Any],
    first_plate_method: dict[str, Any],
    requested_family_slots: int,
    requested_coverage_slots: int,
    family_slots_overridden: bool,
    coverage_slots_overridden: bool,
    requested_family_cap: int | None,
    family_cap_overridden: bool,
    reference_supplied: bool,
    evolution_profile_supplied: bool | None = None,
) -> dict[str, Any]:
    """Build a deterministic plan without seeing assay outcomes.

    ``evolution_profile_supplied`` defaults to ``None`` rather than ``False``
    because this is public API: a caller written before the argument existed is
    saying nothing about profiles, not saying there is no profile.
    """
    if goal not in FIRST_PLATE_GOALS:
        raise ValueError("unknown first-plate goal: " + goal)
    if planning_mode not in FIRST_PLATE_PLANNING_MODES:
        raise ValueError("unknown first-plate planning mode: " + planning_mode)
    if candidate_count < 0 or total_capacity < 1 or control_count < 0:
        raise ValueError("invalid first-plate planning counts")

    non_control_capacity = max(0, total_capacity - control_count)
    family_count = int(family_clustering.get("family_count") or 0)
    singleton_count = int(family_clustering.get("singleton_family_count") or 0)
    library_class = _library_class(
        candidate_count=candidate_count,
        total_capacity=total_capacity,
        family_count=family_count,
        singleton_family_count=singleton_count,
        first_plate_method=first_plate_method,
    )
    family_fraction, coverage_fraction = _allocation_fractions(library_class, goal)
    recommended_family_slots = min(
        round(non_control_capacity * family_fraction),
        family_count if family_count > 1 else 0,
    )
    recommended_coverage_slots = round(non_control_capacity * coverage_fraction)
    recommended_cap = _recommended_family_cap(
        library_class=library_class,
        non_control_capacity=non_control_capacity,
        family_count=family_count,
    )

    if planning_mode == "fixed":
        family_slots = requested_family_slots
        coverage_slots = requested_coverage_slots
        family_cap = requested_family_cap
        family_source = coverage_source = cap_source = "fixed configuration"
    else:
        family_slots = (
            requested_family_slots if family_slots_overridden else recommended_family_slots
        )
        family_source = "user override" if family_slots_overridden else "adaptive recommendation"
        remaining = max(0, non_control_capacity - family_slots)
        coverage_slots = min(
            requested_coverage_slots if coverage_slots_overridden else recommended_coverage_slots,
            remaining,
        )
        coverage_source = "user override" if coverage_slots_overridden else "adaptive recommendation"
        family_cap = requested_family_cap if family_cap_overridden else recommended_cap
        cap_source = "user override" if family_cap_overridden else "adaptive recommendation"

    if family_slots + coverage_slots > non_control_capacity:
        raise ValueError("planned family and coverage slots exceed non-control capacity")
    exploitation_slots = non_control_capacity - family_slots - coverage_slots
    desired_controls = min(total_capacity, 1 if total_capacity < 24 else max(2, round(total_capacity * 0.04)))
    control_recommendations = [
        "a known positive expression/activity control under the intended assay conditions",
        "a known negative or deliberately inactive control when scientifically appropriate",
        "assay/process controls such as blanks should be placed by the laboratory, not invented as protein sequences",
    ]
    if library_class in {
        "fixed-construct-mutation-library", "mixed-related-mutation-families"
    }:
        control_recommendations.insert(
            0,
            "the experimentally understood parent/reference construct, if it is an orderable candidate",
        )
    if reference_supplied:
        control_recommendations.insert(
            0,
            "a reference sequence was supplied; reserve it explicitly with --control-id only if it is present in the candidate library",
        )

    advisories = _evidence_advisories(
        library_class=library_class,
        reference_supplied=reference_supplied,
        first_plate_method=first_plate_method,
        evolution_profile_supplied=evolution_profile_supplied,
    )

    rationale = [
        f"classified {candidate_count:,} candidates into {family_count:,} inferred sequence families as a {library_class}",
        f"the declared goal is {goal}, so the ranking evidence follows a goal-specific precedence",
    ]
    if library_class == "complete-library":
        rationale.append("the candidate count does not exceed capacity, so reserving exploration roles cannot improve coverage")
    elif library_class == "fixed-construct-mutation-library":
        rationale.append("one related mutation landscape does not need family-reservation wells; coverage wells sample mutation/evidence strata")
    elif family_count > 1:
        rationale.append("family reservations and the cap reduce domination by a large near-neighbour family")
    if planning_mode == "adaptive" and any((family_slots_overridden, coverage_slots_overridden, family_cap_overridden)):
        rationale.append("explicit user overrides were retained for the named allocation or cap components")
    if control_count < desired_controls:
        rationale.append("fewer controls were supplied than recommended; no candidate was silently relabeled as a control")

    return {
        "schema_version": "protein-audit-first-plate-plan/1.0",
        "planning_mode": planning_mode,
        "goal": goal,
        "library_class": library_class,
        "library_diagnostics": {
            "candidate_count": candidate_count,
            "sequence_family_count": family_count,
            "singleton_family_count": singleton_count,
            "largest_family_size": int(family_clustering.get("largest_family_size") or 0),
            "fixed_construct_detected": bool(first_plate_method.get("fixed_construct_detected")),
            "detected_mutation_family_count": int(first_plate_method.get("detected_mutation_family_count") or 0),
            "dominant_length_fraction": first_plate_method.get("dominant_length_fraction"),
            "sample_mean_identity_to_consensus": first_plate_method.get("sample_mean_identity_to_consensus"),
        },
        "allocation": {
            "total_capacity": total_capacity,
            "control_slots": control_count,
            "exploitation_slots": exploitation_slots,
            "family_diversity_slots": family_slots,
            "coverage_learning_slots": coverage_slots,
            "sources": {
                "family_diversity_slots": family_source,
                "coverage_learning_slots": coverage_source,
            },
            "recommended_before_overrides": {
                "family_diversity_slots": recommended_family_slots,
                "coverage_learning_slots": recommended_coverage_slots,
            },
        },
        "family_cap": {
            "maximum_per_sequence_family": family_cap,
            "source": cap_source,
            "recommended_before_override": recommended_cap,
            "interpretation": (
                "campaign-level sequence-similarity family cap; not a Pfam, evolutionary or functional-family claim"
            ),
        },
        "ranking": {
            "evidence_precedence": list(_EVIDENCE_PRECEDENCE[goal]),
            "interpretation": "lexicographic evidence order, not a calibrated probability of success",
        },
        "controls": {
            "supplied_control_count": control_count,
            "recommended_control_count": desired_controls,
            "automatically_invented_control_count": 0,
            "recommendations": control_recommendations,
        },
        "rationale": rationale,
        "evidence_advisories": advisories,
        "claim_limit": (
            "the adaptive plan is a deterministic experimental-design policy derived from library structure and the declared goal; "
            "it is not a learned guarantee of supplier delivery, expression, folding or activity"
        ),
        # A permanent property of the method, so it belongs here rather than in an
        # advisory: an advisory that can never be cleared is a nag. Measured in
        # validation/within-plate-0.24 across five landscapes, where the ordering
        # inside the purchased plate correlates +0.015 with the measured outcome
        # and no available selection-time ordering reliably improves on that.
        "plate_ordering_limit": (
            "the plate is a set, not a ranking: which 96 wells are bought is supported by "
            "measurement, but the order of the 96 within the plate is not. Across five "
            "public landscapes the within-plate ordering correlates +0.015 with the "
            "measured outcome, which is indistinguishable from arbitrary. Assay the whole "
            "plate rather than working down it and stopping early"
        ),
    }


def write_first_plate_plan_markdown(plan: dict[str, Any], path: Path) -> None:
    """Write the adaptive decision in concise, non-technical language."""
    allocation = plan["allocation"]
    cap = plan["family_cap"]["maximum_per_sequence_family"]
    cap_text = "no cap" if cap is None else f"at most {cap} proteins from one inferred family"
    lines = [
        "# First-plate plan",
        "",
        f"**Goal:** {plan['goal']}",
        f"**Detected library:** {plan['library_class'].replace('-', ' ')}",
        f"**Planning mode:** {plan['planning_mode']}",
        "",
        "## Plate allocation",
        "",
        f"- {allocation['exploitation_slots']} highest-priority proteins",
        f"- {allocation['family_diversity_slots']} family-diversity proteins",
        f"- {allocation['coverage_learning_slots']} coverage-learning proteins",
        f"- {allocation['control_slots']} explicitly supplied controls",
        f"- Family rule: {cap_text}",
        "",
        "Unfilled reserved roles are recovered by ranked backfill without silently weakening purchase gates.",
        "",
        "## Evidence priority",
        "",
    ]
    lines.extend(
        f"{number}. {item}"
        for number, item in enumerate(plan["ranking"]["evidence_precedence"], start=1)
    )
    lines.extend(["", "## Why this plan", ""])
    lines.extend(f"- {item}" for item in plan["rationale"])
    lines.extend(["", "## Controls", ""])
    lines.extend(f"- {item}" for item in plan["controls"]["recommendations"])
    if "realized" in plan:
        realized = plan["realized"]
        lines.extend([
            "",
            "## Result",
            "",
            f"- Selected: {realized['selected_count']}",
            f"- Ranked/exploitation: {realized['exploitation_count']}",
            f"- Family diversity: {realized['family_diversity_count']}",
            f"- Coverage learning: {realized['coverage_learning_count']}",
            f"- Controls: {realized['control_count']}",
            f"- Ranked backfill: {realized['ranked_backfill_count']}",
            f"- Shortfall: {realized['shortfall']}",
        ])
    advisories = plan.get("evidence_advisories") or []
    if advisories:
        lines.extend(["", "## Evidence advisories", ""])
        for item in advisories:
            lines.extend([
                f"**{item['finding'].capitalize()}.**",
                "",
                f"- Consequence: {item['consequence']}",
                f"- What to do: {item['action']}",
                "",
            ])
    lines.extend(["", "## Claim boundary", "", plan["claim_limit"], ""])
    if plan.get("plate_ordering_limit"):
        lines.extend([plan["plate_ordering_limit"] + ".", ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="")

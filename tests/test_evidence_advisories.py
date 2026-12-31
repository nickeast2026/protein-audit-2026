"""The plan must say when the ranking is running on weaker evidence.

A mutation library ranked against a consensus computed from its own candidates
is a materially different configuration from one ranked against a supplied
parent, and until 0.24 nothing told the user which of the two they were in.

The measured difference is recorded in validation/enrichment-reconciliation-0.24:
with a supplied parent, sequence evidence lifts the measured mean of the first
96 wells by +0.354 against BLOSUM62's +0.230, and an evolutionary profile takes
that to +0.420. Ranked against a computed consensus with no profile, the same
ranking merely ties BLOSUM62.
"""

import argparse
import re
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from protein_audit.campaign import (
    CampaignConfig,
    add_candidate,
    initialize_candidate_table,
    rank_and_select_campaign,
)
from protein_audit.cli import build_parser
from protein_audit.plate_planner import (
    build_first_plate_plan,
    write_first_plate_plan_markdown,
)
from workdir import work_root


def _plan(**overrides):
    arguments = {
        "candidate_count": 5000,
        "total_capacity": 96,
        "control_count": 0,
        "goal": "balanced",
        "planning_mode": "adaptive",
        "family_clustering": {
            "family_count": 1, "singleton_family_count": 0, "largest_family_size": 5000,
        },
        "first_plate_method": {"fixed_construct_detected": True},
        "requested_family_slots": 0,
        "requested_coverage_slots": 0,
        "family_slots_overridden": False,
        "coverage_slots_overridden": False,
        "requested_family_cap": None,
        "family_cap_overridden": False,
        "reference_supplied": False,
    }
    arguments.update(overrides)
    return build_first_plate_plan(**arguments)


def _codes(plan):
    return {item["code"] for item in plan["evidence_advisories"]}


class ConsensusParentAdvisoryTests(unittest.TestCase):
    def test_a_mutation_library_without_a_reference_is_warned_about(self):
        self.assertIn("inferred_consensus_parent", _codes(_plan()))

    def test_supplying_a_reference_clears_the_warning(self):
        self.assertNotIn(
            "inferred_consensus_parent", _codes(_plan(reference_supplied=True))
        )

    def test_the_warning_names_the_flag_that_fixes_it(self):
        advisory = next(
            item for item in _plan()["evidence_advisories"]
            if item["code"] == "inferred_consensus_parent"
        )
        self.assertIn("--reference", advisory["action"])
        self.assertIn("consensus", advisory["finding"])
        self.assertEqual(advisory["severity"], "important")

    def test_a_library_that_is_not_a_mutation_landscape_is_not_warned(self):
        plan = _plan(
            candidate_count=5000,
            family_clustering={
                "family_count": 900, "singleton_family_count": 800,
                "largest_family_size": 4,
            },
            first_plate_method={"fixed_construct_detected": False},
        )
        self.assertNotIn("inferred_consensus_parent", _codes(plan))


class EvolutionProfileAdvisoryTests(unittest.TestCase):
    """The profile advisory fires only when the caller says there is no profile.

    ``rank_and_select_campaign`` now passes the answer through, so the advisory
    is clearable. The argument is tri-state on purpose: ``build_first_plate_plan``
    is public API, and a caller written before the argument existed is saying
    nothing about profiles rather than saying there is none.
    """

    def test_an_explicit_absent_profile_is_warned_about(self):
        self.assertIn(
            "no_evolutionary_profile", _codes(_plan(evolution_profile_supplied=False))
        )

    def test_a_supplied_profile_clears_the_warning(self):
        self.assertNotIn(
            "no_evolutionary_profile", _codes(_plan(evolution_profile_supplied=True))
        )

    def test_saying_nothing_produces_no_warning(self):
        self.assertNotIn("no_evolutionary_profile", _codes(_plan()))
        self.assertNotIn(
            "no_evolutionary_profile", _codes(_plan(evolution_profile_supplied=None))
        )

    def test_the_warning_names_the_command_and_flag_that_fix_it(self):
        advisory = next(
            item for item in _plan(evolution_profile_supplied=False)["evidence_advisories"]
            if item["code"] == "no_evolutionary_profile"
        )
        self.assertIn("--evolution-profile", advisory["action"])
        self.assertIn("build-evolution-profile", advisory["action"])
        self.assertEqual(advisory["severity"], "important")

    def test_every_command_and_flag_an_advisory_names_actually_exists(self):
        """An advisory that names a command the CLI does not have is worse than none.

        The profile advisory shipped with 'evolution-profile' in its first draft;
        the parser calls it 'build-evolution-profile'. This pins both against the
        real parser rather than against a copy of the string.
        """

        parser = build_parser()
        subcommands = next(
            action.choices for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        screen_flags = {
            option for action in subcommands["screen"]._actions
            for option in action.option_strings
        }
        for plan in (_plan(), _plan(evolution_profile_supplied=False)):
            for advisory in plan["evidence_advisories"]:
                for word in re.findall(r"protein-audit ([a-z-]+)", advisory["action"]):
                    self.assertIn(word, subcommands, advisory["code"])
                for flag in re.findall(r"(?<![\w-])--[a-z-]+", advisory["action"]):
                    self.assertIn(flag, screen_flags, advisory["code"])

    def test_a_library_that_is_not_a_mutation_landscape_is_not_warned(self):
        plan = _plan(
            evolution_profile_supplied=False,
            family_clustering={
                "family_count": 900, "singleton_family_count": 800,
                "largest_family_size": 4,
            },
            first_plate_method={"fixed_construct_detected": False},
        )
        self.assertNotIn("no_evolutionary_profile", _codes(plan))


class NoUnclearableAdvisoryTests(unittest.TestCase):
    """Every advisory must be clearable by an action the user can actually take.

    An advisory that fires on a correctly configured campaign is a nag, so a
    fully configured campaign must produce none at all.
    """

    def test_a_supplied_reference_leaves_no_advisories_at_all(self):
        self.assertEqual(_plan(reference_supplied=True)["evidence_advisories"], [])

    def test_a_fully_configured_campaign_produces_no_advisories(self):
        plan = _plan(reference_supplied=True, evolution_profile_supplied=True)
        self.assertEqual(plan["evidence_advisories"], [])

    def test_no_advisory_fires_that_the_documented_flags_cannot_clear(self):
        cleared = _plan(reference_supplied=True)["evidence_advisories"]
        self.assertEqual([item["code"] for item in cleared], [])


class PlanMarkdownTests(unittest.TestCase):
    def _render(self, plan):
        path = Path(tempfile.mkdtemp(prefix="protein-audit-plan-")) / "first-plate-plan.md"
        write_first_plate_plan_markdown(plan, path)
        return path.read_text(encoding="utf-8")

    def test_advisories_reach_the_human_readable_plan(self):
        text = self._render(_plan())
        self.assertIn("Evidence advisories", text)
        self.assertIn("--reference", text)
        self.assertIn("What to do:", text)

    def test_a_clean_plan_has_no_advisory_section(self):
        text = self._render(_plan(reference_supplied=True))
        self.assertNotIn("Evidence advisories", text)

    def test_the_profile_advisory_reaches_the_human_readable_plan(self):
        text = self._render(_plan(evolution_profile_supplied=False))
        self.assertIn("Evidence advisories", text)
        self.assertIn("--evolution-profile", text)

    def test_the_plate_ordering_limit_reaches_the_plan(self):
        """A permanent limit belongs in the claim boundary, not in an advisory.

        Measured in validation/within-plate-0.24: the ordering inside the
        purchased plate correlates +0.015 with the measured outcome. The plan
        must say so, and must not say it as an advisory, because an advisory the
        user cannot clear is a nag.
        """

        plan = _plan()
        self.assertIn("plate_ordering_limit", plan)
        self.assertNotIn("plate_ordering", _codes(plan))
        text = self._render(plan)
        self.assertIn("set, not a ranking", text)
        self.assertIn("Assay the whole plate", text)

    def test_the_ordering_limit_is_present_on_a_fully_configured_campaign(self):
        """It is a property of the method, so no flag removes it."""

        plan = _plan(reference_supplied=True, evolution_profile_supplied=True)
        self.assertEqual(plan["evidence_advisories"], [])
        self.assertIn("set, not a ranking", self._render(plan))

    def test_the_claim_boundary_still_ends_the_document(self):
        for plan in (_plan(), _plan(reference_supplied=True)):
            self.assertIn("Claim boundary", self._render(plan))


class CampaignWiringTests(unittest.TestCase):
    """The answer has to survive the trip through rank_and_select_campaign.

    The advisory existed but could never fire, because nothing told the planner
    whether a profile was configured. These tests fail if that wiring is removed
    again, which a unit test on the planner alone would not catch.
    """

    def setUp(self):
        self.root = work_root() / f"test-advisory-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def _run(self, **overrides):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        residues = "CDEFGHIKLMNPQRSTVWY"
        for index in range(40):
            sequence = list("A" * 40)
            sequence[5 + index % 4] = residues[index % len(residues)]
            add_candidate(
                database, sequence_number=index + 1, sequence_id=f"variant_{index:02d}",
                sequence="".join(sequence), description="",
                summary={
                    "protein_sol_score": index / 40,
                    "trained_prescreen_status": "not_configured",
                    "trained_prescreen_score": None,
                    "trained_prescreen_support": None,
                    "function_confidence": "insufficient",
                    "function_status": "insufficient_evidence",
                    "domain_architecture_status": "not_assessed",
                    "high_findings": 0, "medium_findings": 0, "low_findings": 0,
                },
            )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(rank_profile="first-plate", plate_size=8),
            **overrides,
        )
        plan = outcome["first_plate_plan"]
        return {item["code"] for item in plan["evidence_advisories"]}

    def test_a_campaign_told_there_is_no_profile_warns(self):
        self.assertIn("no_evolutionary_profile", self._run(evolution_profile_supplied=False))

    def test_a_campaign_told_there_is_a_profile_does_not_warn(self):
        self.assertNotIn("no_evolutionary_profile", self._run(evolution_profile_supplied=True))

    def test_a_campaign_told_nothing_does_not_warn(self):
        self.assertNotIn("no_evolutionary_profile", self._run())


if __name__ == "__main__":
    unittest.main()

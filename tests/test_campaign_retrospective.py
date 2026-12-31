"""The campaign-regime benchmark, and the four things it must not lose.

Every other ranking claim in this project was measured on deep mutational scans.
This benchmark measures the regime a purchase plate is actually drawn from: a
sparse set that somebody already decided was worth building. One arm passes and
three fail, and both halves are worth pinning.

The tests hold four things in place:

* the held split is the *trainer's* split, reproduced exactly - if that drifts,
  "held" silently stops meaning "never trained on" and the headline result
  becomes leakage;
* the random self-check lands on chance, which is what licenses reading any of
  the other numbers;
* the ΔΔG result survives the parent-clustered interval, not just the
  campaign-level one;
* the failures stay recorded - ΔTm below chance on held parents, ProteinGym not
  transferring, and the substitution matrices at or below chance.
"""

import ast
import json
import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "campaign-retrospective-0.27" / "campaign-retrospective.json"
RECORD = ROOT / "validation" / "campaign-retrospective-0.27" / "CAMPAIGN_RETROSPECTIVE.md"
SCRIPT = ROOT / "scripts" / "campaign_retrospective_0_27.py"
TRAINER_RECORD = (
    ROOT / "validation" / "training-expansion" / "mutation-stability-validation.json"
)


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the campaign-retrospective payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _module():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import campaign_retrospective_0_27 as module
    finally:
        sys.path.pop(0)
    return module


class SplitReproductionTests(unittest.TestCase):
    """"Held" has to mean what the trainer meant, or the result is leakage."""

    def test_the_reproduced_split_matches_the_published_counts(self):
        if not TRAINER_RECORD.is_file():
            raise unittest.SkipTest("the trainer record is not present")
        module = _module()
        if not module.SOURCE.is_file():
            raise unittest.SkipTest("the prepared FireProtDB table is a dev asset")
        published = json.loads(TRAINER_RECORD.read_text(encoding="utf-8"))["source"]
        rows = module._load_rows()
        splits = module._family_splits(rows)
        parents = {
            split: sum(1 for value in splits.values() if value == split)
            for split in ("train", "valid", "test")
        }
        counts = {split: 0 for split in ("train", "valid", "test")}
        for row in rows:
            counts[splits[row["accession"]]] += 1
        self.assertEqual(parents, published["split_parents"])
        self.assertEqual(counts, published["split_rows"])

    def test_the_payload_records_which_arm_was_trained_on_this_corpus(self):
        payload = _load()
        self.assertIn("mutation_stability", payload["leakage_control"])
        self.assertIn("ProteinGym", payload["leakage_control"])

    def test_the_trained_arm_is_flagged_unsafe_outside_the_held_scopes(self):
        payload = _load()
        for endpoint, scopes in payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                flag = scope["arms"]["mutation_stability"]["leakage_safe"]
                self.assertEqual(
                    flag, name.startswith("held"), f"{endpoint}/{name}"
                )

    def test_the_proteingym_arm_is_safe_everywhere(self):
        payload = _load()
        for endpoint, scopes in payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                self.assertTrue(
                    scope["arms"]["mutation_fitness"]["leakage_safe"],
                    f"{endpoint}/{name}",
                )


class SelfCheckTests(unittest.TestCase):
    """Nothing else in the payload is readable if the null is not at chance."""

    def test_random_selection_lands_on_the_base_rate_everywhere(self):
        payload = _load()
        for endpoint, scopes in payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                enrichment = scope["arms"]["random_baseline"][
                    "enrichment_over_chance"
                ]["mean"]
                self.assertLess(
                    abs(enrichment), 0.005,
                    f"{endpoint}/{name} null drifted to {enrichment}",
                )

    def test_the_null_residual_stays_far_below_the_reported_effect(self):
        """The ΔTm scope flags its residual; it must stay an order below."""

        payload = _load()
        held = payload["endpoints"]["delta_delta_g"]["held_min10"]
        effect = held["arms"]["mutation_stability"]["enrichment_over_chance"]["mean"]
        for endpoint, scopes in payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                residual = abs(
                    scope["arms"]["random_baseline"]["enrichment_over_chance"]["mean"]
                )
                self.assertLess(residual, effect / 10.0, f"{endpoint}/{name}")

    def test_ties_are_resolved_by_expectation_not_by_row_order(self):
        """A tied column ranked by row order is how this project got burned."""

        module = _module()
        labels = [1, 0, 0, 1, 0, 0, 0, 0]
        tied = [1.0] * len(labels)
        self.assertAlmostEqual(
            module._expected_positives_at_k(tied, labels, 2),
            2 * (sum(labels) / len(labels)),
        )

    def test_the_tie_expectation_still_ranks_a_separating_score(self):
        module = _module()
        labels = [1, 1, 0, 0]
        scores = [9.0, 8.0, 1.0, 0.0]
        self.assertAlmostEqual(
            module._expected_positives_at_k(scores, labels, 2), 2.0
        )


class HeadlineResultTests(unittest.TestCase):
    """The ΔΔG head beats chance inside sets somebody already chose to build."""

    @classmethod
    def setUpClass(cls):
        cls.held = _load()["endpoints"]["delta_delta_g"]["held_min10"]

    def test_it_clears_chance_on_the_parent_clustered_interval(self):
        arm = self.held["arms"]["mutation_stability"]
        clustered = arm["enrichment_over_chance_by_parent"]
        self.assertTrue(clustered["distinguishable_from_zero"])
        self.assertGreater(clustered["interval_95"][0], 0.0)

    def test_the_clustered_interval_is_the_wider_one(self):
        """Campaigns share parents; clustering must not tighten the interval."""

        arm = self.held["arms"]["mutation_stability"]
        by_campaign = arm["enrichment_over_chance"]
        by_parent = arm["enrichment_over_chance_by_parent"]
        self.assertLess(by_parent["parents"], by_campaign["campaigns"])
        self.assertGreaterEqual(
            by_parent["resolution"], by_campaign["resolution"] * 0.8
        )

    def test_the_mean_and_the_median_agree_for_once(self):
        """Three earlier findings had a mean pointing away from the median."""

        enrichment = self.held["arms"]["mutation_stability"][
            "enrichment_over_chance"
        ]
        self.assertGreater(enrichment["mean"], 0.0)
        self.assertGreater(enrichment["median"], 0.0)

    def test_the_ranking_summary_also_clears_chance(self):
        lift = self.held["arms"]["mutation_stability"]["auc_over_chance_by_parent"]
        self.assertTrue(lift["distinguishable_from_zero"])
        self.assertGreater(lift["interval_95"][0], 0.0)

    def test_single_campaign_detection_stays_rare(self):
        """The aggregate effect is real; the per-campaign effect is not visible."""

        arm = self.held["arms"]["mutation_stability"]
        self.assertLess(
            arm["campaigns_beating_chance_p05"], self.held["campaigns"] / 4
        )


class RecordedFailureTests(unittest.TestCase):
    """Three arms fail, and the failures are the more useful half."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_delta_tm_head_does_not_predict_its_own_endpoint(self):
        for scope in ("held_min10", "held_min20"):
            arm = self.payload["endpoints"]["delta_tm"][scope]["arms"][
                "mutation_stability"
            ]
            self.assertFalse(
                arm["enrichment_over_chance_by_parent"]["distinguishable_from_zero"],
                scope,
            )
            self.assertLess(arm["auc"]["mean"], 0.5, scope)

    def test_the_delta_tm_head_still_carries_stability_signal(self):
        """An earlier draft called this head useless. It is not - it is misnamed.

        Scored on delta-delta-G campaigns it clears chance on every scope. What
        it cannot do is rank variants by measured melting temperature.
        """

        for scope in ("all_min10", "held_min10", "all_min20", "held_min20"):
            lift = self.payload["endpoints"]["delta_delta_g"][scope]["arms"][
                "delta_tm_only"
            ]["auc_over_chance_by_parent"]
            self.assertTrue(lift["distinguishable_from_zero"], scope)
            self.assertGreater(lift["interval_95"][0], 0.0, scope)

    def test_the_delta_tm_head_looks_better_across_the_training_boundary(self):
        """The artefact that would be reported if the split were ignored."""

        contaminated = self.payload["endpoints"]["delta_tm"]["all_min20"]["arms"][
            "mutation_stability"
        ]
        held = self.payload["endpoints"]["delta_tm"]["held_min20"]["arms"][
            "mutation_stability"
        ]
        self.assertGreater(
            contaminated["enrichment_over_chance"]["mean"],
            held["enrichment_over_chance"]["mean"],
        )
        self.assertFalse(contaminated["leakage_safe"])

    def test_proteingym_knowledge_does_not_transfer_to_stability(self):
        for endpoint in ("delta_delta_g", "delta_tm"):
            for scope in ("held_min10", "held_min20"):
                arm = self.payload["endpoints"][endpoint][scope]["arms"][
                    "mutation_fitness"
                ]
                enrichment = arm["enrichment_over_chance_by_parent"]
                self.assertFalse(
                    enrichment["distinguishable_from_zero"], f"{endpoint}/{scope}"
                )

    def test_the_free_baselines_do_not_beat_chance(self):
        for endpoint in ("delta_delta_g", "delta_tm"):
            for scope in ("held_min10", "held_min20"):
                for name in ("blosum62", "hydrophobicity_shift"):
                    arm = self.payload["endpoints"][endpoint][scope]["arms"][name]
                    enrichment = arm["enrichment_over_chance_by_parent"]
                    if enrichment["distinguishable_from_zero"]:
                        self.assertLess(
                            enrichment["mean"], 0.0,
                            f"{endpoint}/{scope}/{name} would be a new finding",
                        )

    def test_blosum62_is_not_used_as_the_reference(self):
        """A sub-chance reference would flatter every other arm."""

        self.assertEqual(self.payload["contrast_arm"], "blosum62")
        self.assertIn("chance", self.payload["null"])



class BlendDecisionTests(unittest.TestCase):
    """The proposed cleanup, and the measurement that refused it.

    Dropping the delta-Tm head from `stabilizing_score_0_to_1` looked obvious
    once the delta-delta-G head turned out to be stronger. Sixteen comparisons
    say otherwise, and these tests keep the refusal attached to the numbers so
    the change cannot be made later on the one interval that cleared zero.
    """

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def _decisions(self):
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                for metric, decision in scope["blend_decision"].items():
                    if decision.get("mean") is not None:
                        yield f"{endpoint}/{name}/{metric}", decision

    def test_the_decision_is_reported_on_every_scope_and_metric(self):
        self.assertEqual(len(list(self._decisions())), 16)

    def test_at_most_one_comparison_clears_zero(self):
        """One of sixteen is what multiplicity alone produces at 95%."""

        clearing = [
            label for label, decision in self._decisions()
            if decision["distinguishable_from_zero"]
        ]
        self.assertLessEqual(len(clearing), 1, clearing)

    def test_the_signs_are_inconsistent(self):
        """A real effect would not change direction across scopes."""

        signs = {
            decision["mean"] > 0 for _, decision in self._decisions()
        }
        self.assertEqual(signs, {True, False})

    def test_the_shipped_blend_is_what_the_package_returns(self):
        """The arm must be the average the released function actually computes."""

        module = _module()
        candidates = module._build_candidate_arms()
        variant = {
            "parent": "MERYESLFAQLKERKEGAFVPFVTLGDPGIEQSLKIIDTLIEAGADALELGIPFSD",
            "candidate": "MERYEPLFAQLKERKEGAFVPFVTLGDPGIEQSLKIIDTLIEAGADALELGIPFSD",
        }
        blend = candidates["shipped_blend"](variant)
        heads = ("delta_delta_g", "delta_tm")
        parts = [candidates[f"{name}_only"](variant) for name in heads]
        if blend is None or any(part is None for part in parts):
            raise unittest.SkipTest("the sample variant is out of domain")
        self.assertAlmostEqual(blend, sum(parts) / len(parts), places=9)

    def test_the_payload_explains_what_the_decision_is_for(self):
        self.assertIn("stabilizing_score_0_to_1",
                      self.payload["blend_decision_question"])
        self.assertIn("_order_clause", self.payload["blend_decision_question"])


class PublishedComparatorTests(unittest.TestCase):
    """DDGun beats this package on held campaigns, and that has to stay said.

    This is the uncomfortable half of the benchmark. The direction is consistent
    across all eight held comparisons, which is what separates it from the blend
    question, where one interval in sixteen cleared zero with inconsistent signs.
    """

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        if "ddgun" not in cls.payload["endpoints"]["delta_delta_g"]["held_min10"]["arms"]:
            raise unittest.SkipTest("the DDGun arm is not present")

    def _held(self):
        for endpoint in ("delta_delta_g", "delta_tm"):
            for scope in ("held_min10", "held_min20"):
                yield f"{endpoint}/{scope}", (
                    self.payload["endpoints"][endpoint][scope]["ddgun_versus_package"]
                )

    def test_ddgun_beats_this_package_on_every_held_comparison(self):
        for label, comparison in self._held():
            for metric, decision in comparison.items():
                self.assertGreater(
                    decision["mean"], 0.0, f"{label}/{metric} favours this package"
                )

    def test_the_advantage_clears_zero_somewhere(self):
        clearing = [
            f"{label}/{metric}"
            for label, comparison in self._held()
            for metric, decision in comparison.items()
            if decision["distinguishable_from_zero"]
        ]
        self.assertGreaterEqual(len(clearing), 3, clearing)

    def test_it_is_a_clean_comparator_on_every_scope(self):
        """DDGun is untrained, so it has no split to leak across."""

        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                self.assertTrue(
                    scope["arms"]["ddgun"]["leakage_safe"], f"{endpoint}/{name}"
                )

    def test_the_training_scopes_flatter_this_package(self):
        """The advantage that vanishes on held parents is familiarity."""

        held = self.payload["endpoints"]["delta_delta_g"]["held_min10"][
            "ddgun_versus_package"
        ]["auc_over_chance"]
        contaminated = self.payload["endpoints"]["delta_delta_g"]["all_min10"][
            "ddgun_versus_package"
        ]["auc_over_chance"]
        self.assertGreater(held["mean"], contaminated["mean"])
        self.assertTrue(held["distinguishable_from_zero"])
        self.assertFalse(contaminated["distinguishable_from_zero"])

    def test_this_package_still_beats_chance(self):
        """Losing to DDGun does not withdraw the chance-level claim."""

        arm = self.payload["endpoints"]["delta_delta_g"]["held_min10"]["arms"][
            "mutation_stability"
        ]["enrichment_over_chance_by_parent"]
        self.assertTrue(arm["distinguishable_from_zero"])
        self.assertGreater(arm["interval_95"][0], 0.0)


class ComparatorFairnessTests(unittest.TestCase):
    """The three ways DDGun could have been quietly handicapped."""

    @classmethod
    def setUpClass(cls):
        path = (
            ROOT / "validation" / "campaign-retrospective-0.27" / "ddgun-scores.json"
        )
        if not path.is_file():
            raise unittest.SkipTest("the DDGun score table is not present")
        cls.scores = json.loads(path.read_text(encoding="utf-8"))

    def test_the_sign_was_verified_not_assumed(self):
        check = self.scores["sign_check"]
        self.assertTrue(check["agrees_with_documentation"])
        self.assertLess(check["spearman_against_delta_delta_g"], 0.0)
        self.assertEqual(check["scope"], "parents outside the held split only")

    def test_shallow_profiles_are_not_what_limits_ddgun(self):
        """A weak comparator from a cheap database would flatter this package."""

        sensitivity = self.scores["profile_depth_sensitivity"]
        shallow = abs(sensitivity["shallow"]["spearman"])
        deep = abs(sensitivity["deep"]["spearman"])
        self.assertGreater(shallow, deep * 0.8, "depth is limiting the comparator")

    def test_every_variant_passed_the_wild_type_guard(self):
        """The guard that makes the one-based position convention verifiable."""

        self.assertEqual(self.scores["skipped"], {})
        self.assertIn("one-based", self.scores["conventions"]["position_passed_to_ddgun"])

    def test_the_citation_is_recorded(self):
        self.assertIn("10.1186/s12859-019-2923-1", self.scores["method"]["citation"])


class StructureTermTests(unittest.TestCase):
    """Does structure help? Same authors, same profiles, one extra term.

    DDGun3D differs from DDGun-seq only by a contact potential damped by solvent
    accessibility, so the pair isolates whether knowing the structure is worth
    anything in this regime. Sixteen comparisons say it is not, and the one that
    clears zero sits on a scope containing training parents - the same
    multiplicity pattern the blend question produced.
    """

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        held = cls.payload["endpoints"]["delta_delta_g"]["held_min10"]
        if "ddgun3d" not in held["arms"]:
            raise unittest.SkipTest("the DDGun3D arm is not present")

    def _comparisons(self):
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                for metric, decision in scope["structure_versus_sequence"].items():
                    if decision.get("mean") is not None:
                        yield f"{endpoint}/{name}/{metric}", name, decision

    def test_all_sixteen_comparisons_are_reported(self):
        self.assertEqual(len(list(self._comparisons())), 16)

    def test_structure_does_not_help_on_any_held_scope(self):
        for label, scope, decision in self._comparisons():
            if scope.startswith("held"):
                self.assertFalse(
                    decision["distinguishable_from_zero"],
                    f"{label} would be a new finding",
                )

    def test_at_most_one_comparison_clears_zero(self):
        clearing = [
            label for label, _, decision in self._comparisons()
            if decision["distinguishable_from_zero"]
        ]
        self.assertLessEqual(len(clearing), 1, clearing)

    def test_the_signs_are_inconsistent(self):
        """A real effect would not change direction across scopes."""

        signs = {decision["mean"] > 0 for _, _, decision in self._comparisons()}
        self.assertEqual(signs, {True, False})

    def test_the_corrected_version_is_the_one_compared(self):
        """Reporting only the buggy version would flatter this package."""

        held = self.payload["endpoints"]["delta_delta_g"]["held_min10"]["arms"]
        self.assertIn("ddgun3d_as_published", held)
        self.assertGreater(
            held["ddgun3d"]["auc"]["mean"],
            held["ddgun3d_as_published"]["auc"]["mean"],
        )

    def test_both_structure_arms_are_clean_comparators(self):
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                for arm in ("ddgun3d", "ddgun3d_as_published"):
                    self.assertTrue(
                        scope["arms"][arm]["leakage_safe"], f"{endpoint}/{name}/{arm}"
                    )


class StructureScoringTests(unittest.TestCase):
    """The DDGun3D run's own guards."""

    @classmethod
    def setUpClass(cls):
        path = (
            ROOT / "validation" / "campaign-retrospective-0.27" / "ddgun3d-scores.json"
        )
        if not path.is_file():
            raise unittest.SkipTest("the DDGun3D score table is not present")
        cls.scores = json.loads(path.read_text(encoding="utf-8"))

    def test_the_assembled_pipeline_equals_the_package_entry_point(self):
        """Bypassing ddgun_3d is a liberty, so it is verified, not assumed."""

        check = self.scores["equivalence_check"]
        self.assertGreaterEqual(check["positions"], 10)
        self.assertLessEqual(
            check["worst_absolute_difference"], check["tolerance"]
        )

    def test_both_sign_conventions_were_verified(self):
        for column, entry in self.scores["sign_check"]["per_variant_column"].items():
            self.assertTrue(entry["agrees_with_documentation"], column)
            self.assertLess(entry["spearman_against_delta_delta_g"], 0.0, column)

    def test_the_correction_improves_agreement(self):
        signs = self.scores["sign_check"]["per_variant_column"]
        self.assertGreater(
            abs(signs["ddgun_3d_corrected"]["spearman_against_delta_delta_g"]),
            abs(signs["ddgun_3d"]["spearman_against_delta_delta_g"]),
        )

    def test_the_package_bug_is_recorded(self):
        self.assertIn("prof.iloc", self.scores["package_bug"])
        self.assertIn("C-terminal", self.scores["package_bug"])

    def test_the_published_failures_are_counted_not_hidden(self):
        self.assertGreater(
            self.scores["skipped"].get("as_published_terminal_neighbour", 0), 0
        )

    def test_the_accessibility_scale_is_named(self):
        self.assertIn("Sander", self.scores["method"]["accessibility"])


class ScopeStatementTests(unittest.TestCase):
    """What the campaign evidence covers, derived rather than asserted.

    The findings here are easy to over-read: they are one corpus, one endpoint
    family, and a tiebreaker in a minority of the orderings this tool offers.
    The prose says so, and these tests re-derive the coverage numbers from the
    source so that adding a rank profile - or wiring the stability score into a
    new one - makes the claim fail rather than quietly go stale.
    """

    @classmethod
    def setUpClass(cls):
        cls.cli = (ROOT / "src" / "protein_audit" / "cli.py").read_text(
            encoding="utf-8"
        )
        cls.campaign = (ROOT / "src" / "protein_audit" / "campaign.py").read_text(
            encoding="utf-8"
        )

    def _rank_profiles(self):
        import re

        match = re.search(
            r'"--rank-profile",\s*\n\s*choices=\[(.*?)\]', self.cli, re.DOTALL
        )
        self.assertIsNotNone(match, "the --rank-profile choices moved")
        return re.findall(r'"([^"]+)"', match.group(1))

    def _first_plate_goals(self):
        import re

        return sorted(set(re.findall(
            r'first_plate_goal == "([^"]+)"', self.campaign
        )))

    def test_the_number_of_rank_profiles_is_what_the_prose_says(self):
        self.assertEqual(len(self._rank_profiles()), 10)

    def test_the_number_of_first_plate_goals_is_what_the_prose_says(self):
        self.assertEqual(len(self._first_plate_goals()), 5)

    def test_the_validated_score_reaches_only_a_minority_of_orderings(self):
        """Three orderings out of fifteen use the score this benchmark tests."""

        uses = self.campaign.count(
            "mutation_stabilizing_score IS NULL ASC, mutation_stabilizing_score DESC, "
        )
        self.assertEqual(uses, 3)
        self.assertLess(
            uses, len(self._rank_profiles()),
            "the score now reaches most orderings; the scope claim needs restating",
        )

    def test_the_named_profiles_still_exist(self):
        profiles = self._rank_profiles()
        for name in ("mutation-improvement", "mutation-stability"):
            self.assertIn(name, profiles)
        self.assertIn("folding-stability", self._first_plate_goals())

class ShapeTests(unittest.TestCase):
    """The campaign is the unit, and it has to stay sparse to mean anything."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_unit_of_analysis_is_a_published_study(self):
        self.assertIn("publication", self.payload["unit_of_analysis"])

    def test_each_campaign_is_one_publication(self):
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                self.assertEqual(
                    scope["campaigns"], scope["publications"], f"{endpoint}/{name}"
                )

    def test_campaigns_stay_sparse(self):
        """A campaign the size of a scan would defeat the purpose."""

        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                self.assertLess(
                    scope["median_campaign_size"], 200, f"{endpoint}/{name}"
                )

    def test_both_summaries_are_reported_for_every_arm(self):
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("campaigns"):
                    continue
                for arm, values in scope["arms"].items():
                    self.assertIsNotNone(
                        values["precision_at_top"]["mean"], f"{endpoint}/{name}/{arm}"
                    )
                    self.assertIsNotNone(
                        values["precision_at_top"]["median"], f"{endpoint}/{name}/{arm}"
                    )

    def test_the_thresholds_come_from_the_trainer(self):
        thresholds = self.payload["thresholds"]
        self.assertEqual(thresholds["delta_delta_g"]["neutral_threshold"], 0.5)
        self.assertEqual(thresholds["delta_tm"]["neutral_threshold"], 1.0)
        self.assertEqual(thresholds["delta_delta_g"]["beneficial_direction"], "lower")
        self.assertEqual(thresholds["delta_tm"]["beneficial_direction"], "higher")



class IndependentRecomputationTests(unittest.TestCase):
    """Recompute one campaign with code that shares nothing with the benchmark.

    Every other test here checks that the benchmark agrees with itself. This
    checks that it agrees with a second implementation: brute-force pair counting
    for the AUC, explicit enumeration of the tied block for expected positives,
    and the hypergeometric sum written out. If the benchmark's tie handling or
    its depth rounding were wrong, the rest of the suite would not notice - both
    sides would be wrong together.

    One campaign is enough for that purpose and cheap enough to run always. It is
    chosen for having ties at the quartile boundary, which is where a ranking
    metric is easiest to get wrong.
    """

    CAMPAIGN = "P02751|18035373"

    @classmethod
    def setUpClass(cls):
        scores = ROOT / "validation" / "campaign-retrospective-0.27" / "ddgun-scores.json"
        if not scores.is_file() or not RECORD.is_file():
            raise unittest.SkipTest("the campaign payloads are not present")
        cls.scores = json.loads(scores.read_text(encoding="utf-8"))["scores"]
        detail = _load()["endpoints"]["delta_delta_g"]["held_min10"]["campaign_detail"]
        found = [d for d in detail if d["campaign_key"] == cls.CAMPAIGN]
        if not found:
            raise unittest.SkipTest(f"{cls.CAMPAIGN} is not in the primary scope")
        cls.published = found[0]
        accession = cls.published["accession"]
        cls.pairs = [
            (entry["ddgun_seq"],
             1 if entry["measured"]["delta_delta_g"] < -0.5 else 0)
            for entry in cls.scores.values()
            if entry["accession"] == accession
            and entry["measured"].get("delta_delta_g") is not None
        ]

    def test_the_variant_count_and_base_rate_agree(self):
        count = len(self.pairs)
        positives = sum(label for _, label in self.pairs)
        self.assertEqual(count, self.published["variant_count"])
        self.assertEqual(positives, self.published["stabilizing_count"])
        self.assertAlmostEqual(positives / count, self.published["base_rate"], places=12)

    def test_the_auc_agrees_with_brute_force_pair_counting(self):
        positives = [s for s, label in self.pairs if label == 1]
        negatives = [s for s, label in self.pairs if label == 0]
        wins = sum(
            1.0 if a > b else 0.5 if a == b else 0.0
            for a in positives for b in negatives
        )
        self.assertAlmostEqual(
            wins / (len(positives) * len(negatives)),
            self.published["arms"]["ddgun"]["auc"], places=12,
        )

    def test_expected_positives_agree_with_explicit_tie_enumeration(self):
        depth = self.published["top_depth"]
        order = sorted(range(len(self.pairs)), key=lambda i: -self.pairs[i][0])
        boundary = self.pairs[order[depth - 1]][0]
        above = [i for i in order if self.pairs[i][0] > boundary]
        tied = [i for i in order if self.pairs[i][0] == boundary]
        expected = sum(self.pairs[i][1] for i in above) + (depth - len(above)) * (
            sum(self.pairs[i][1] for i in tied) / len(tied)
        )
        self.assertAlmostEqual(
            expected / depth,
            self.published["arms"]["ddgun"]["precision_at_top"], places=12,
        )
        positives = sum(label for _, label in self.pairs)
        self.assertAlmostEqual(
            expected / depth - positives / len(self.pairs),
            self.published["arms"]["ddgun"]["enrichment_over_chance"], places=12,
        )

    def test_the_hypergeometric_tail_agrees_with_the_written_out_sum(self):
        depth = self.published["top_depth"]
        total = len(self.pairs)
        positives = sum(label for _, label in self.pairs)
        observed = math.ceil(
            self.published["arms"]["ddgun"]["precision_at_top"] * depth - 1e-9
        )
        tail = sum(
            math.comb(positives, i) * math.comb(total - positives, depth - i)
            for i in range(observed, min(depth, positives) + 1)
        ) / math.comb(total, depth)
        self.assertAlmostEqual(
            tail, self.published["arms"]["ddgun"]["permutation_p"], places=12
        )


class RecordTableTests(unittest.TestCase):
    """The record's own table must be rebuilt from the payload, not trusted.

    The README's figures were already pinned this way; this record's were not,
    and a reseeding moved four interval bounds under prose that kept the old
    ones. Same guard, same reason: a rerun that moves a number should break the
    suite until the prose is updated with it.
    """

    MINUS = "−"

    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")
        cls.held = _load()["endpoints"]["delta_delta_g"]["held_min10"]

    def _signed(self, value):
        return f"{value:+.3f}".replace("-", self.MINUS)

    def _interval(self, block):
        low, high = block["interval_95"]
        return f"[{self._signed(low)}, {self._signed(high)}]"

    def test_every_row_matches_the_payload(self):
        for arm, label, bold in (
            # ddgun3d is first because it was the row this test did not cover.
            # It was added to the record after this test was written, its AUC
            # interval was quoted from the campaign bootstrap under a heading
            # promising the parent-clustered one, and nothing caught it. Every
            # row of the table is pinned now rather than the five that existed
            # when the guard was built.
            ("ddgun3d", "**DDGun3D (structure-aware)**", True),
            ("ddgun", "**DDGun (published, untrained)**", True),
            ("mutation_stability", "`mutation_stability` (ΔΔG head)", False),
            ("mutation_fitness", "`mutation_fitness` (ProteinGym)", False),
            ("blosum62", "BLOSUM62", False),
            ("hydrophobicity_shift", "hydrophobicity conservatism", False),
        ):
            values = self.held["arms"][arm]
            lift = values["auc_over_chance_by_parent"]
            enrich = values["enrichment_over_chance_by_parent"]
            mark = "**" if bold else ""
            row = (
                f"| {label} | {mark}{values['auc']['mean']:.3f}{mark} | "
                f"{mark}{self._signed(lift['mean'])} {self._interval(lift)}{mark} | "
                f"{mark}{self._signed(enrich['mean'])} {self._interval(enrich)}{mark} |"
            )
            self.assertIn(row, self.text, f"{arm} row is stale")

    def test_the_paired_table_matches_the_payload(self):
        """The second table drifted the same way the first one did.

        Two cells in this record were quoted from the wrong bootstrap or rounded
        the wrong way, and both were in tables this guard did not cover. Pinning
        one table and leaving another is how that happens twice.
        """
        payload = _load()["endpoints"]
        for endpoint, scope, label in (
            ("delta_delta_g", "held_min10", "ΔΔG, ≥10 variants (27 campaigns)"),
            ("delta_delta_g", "held_min20", "ΔΔG, ≥20 variants (15 campaigns)"),
            ("delta_tm", "held_min10", "ΔTm, ≥10 variants (25 campaigns)"),
            ("delta_tm", "held_min20", "ΔTm, ≥20 variants (11 campaigns)"),
        ):
            decision = payload[endpoint][scope]["ddgun_versus_package"]
            lift, enrich = decision["auc_over_chance"], decision["enrichment_over_chance"]
            cells = []
            for block in (lift, enrich):
                cells.append(f"{self._signed(block['mean'])} {self._interval(block)}")
            # Either cell may be bold where it clears zero, so the check is on
            # the row's numbers rather than on its emphasis.
            for cell in cells:
                self.assertIn(cell, self.text, f"{endpoint} {scope} cell is stale")
            self.assertIn(f"| {label} |", self.text)

    def test_the_scope_line_matches_the_payload(self):
        self.assertIn(
            f"{self.held['campaigns']} campaigns · {self.held['parents']} parents "
            f"· {self.held['publications']} publications "
            f"· {self.held['variants']:,} variants",
            self.text,
        )

    def test_the_mean_and_median_are_both_quoted(self):
        enrich = self.held["arms"]["mutation_stability"]["enrichment_over_chance"]
        self.assertIn(
            f"({enrich['mean']:+.3f} and {enrich['median']:+.3f})", self.text
        )

    def test_the_title_no_longer_says_nothing_else_works(self):
        """Two corrections contradicted the old title: delta-Tm, then DDGun."""

        self.assertNotIn("Nothing else here does", self.text)
        self.assertNotIn("The baselines do not", self.text)

class ScriptTests(unittest.TestCase):
    def test_it_adds_no_dependency(self):
        """Parsed, not prefix-matched: a docstring is not an import."""

        if not SCRIPT.is_file():
            raise unittest.SkipTest("the script is not present")
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        self.assertEqual(
            roots - set(sys.stdlib_module_names) - {"protein_audit"}, set()
        )

    def test_it_scores_each_endpoint_on_its_own_head(self):
        """Blending the two heads would judge ΔΔG partly on the ΔTm model."""

        if not SCRIPT.is_file():
            raise unittest.SkipTest("the script is not present")
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('result.get("heads", {}).get(endpoint)', text)
        self.assertNotIn('"stabilizing_score_0_to_1"', text)


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_states_what_a_scan_cannot_measure(self):
        self.assertIn("obviously broken", self.text)

    def test_it_says_you_cannot_tell_on_one_campaign(self):
        self.assertIn("cannot tell on one campaign", self.text)

    def test_it_keeps_the_delta_tm_failure(self):
        self.assertIn("does not predict measured", self.text)

    def test_it_withdraws_the_earlier_delta_tm_claim(self):
        self.assertIn("an earlier draft of this record said it", self.text)

    def test_it_states_the_scope_and_the_absence_of_replication(self):
        """The findings are one corpus and a minority of the orderings."""

        self.assertIn("no replication", self.text)
        self.assertIn("A narrow slice of the tool", self.text)
        self.assertIn("has been reproduced on a second dataset", self.text)

    def test_it_reports_the_structure_question_and_the_bug(self):
        self.assertIn("Does knowing the structure help? Not measurably.", self.text)
        self.assertIn("One of sixteen clears zero", self.text)
        self.assertIn("prof.iloc[i]", self.text)

    def test_it_refuses_the_blend_change_and_reports_the_multiplicity(self):
        self.assertIn("No.", self.text)
        self.assertIn("One of sixteen clears zero", self.text)
        self.assertIn("no change to the ranking", self.text.lower())

    def test_it_names_the_training_boundary_artefact(self):
        """Two arms show it now, and the running count moved with them."""

        self.assertIn("fifth time", self.text)
        self.assertIn("same training-boundary", self.text)


if __name__ == "__main__":
    unittest.main()

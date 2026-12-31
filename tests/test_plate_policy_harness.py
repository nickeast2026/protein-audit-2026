"""Tests for the plate-policy benchmark harness in scripts/.

The harness lives in scripts/ alongside every other benchmark, so it is imported
by path here rather than as an installed module.
"""

import random
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_plate_policies_0_24 as harness  # noqa: E402


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _candidate(rng, sequence, target, **overrides):
    mutations = overrides.pop("mutations", frozenset())
    values = {
        "blosum": rng.uniform(-20.0, 0.0),
        "protein_sol": rng.random(),
        "prescreen": rng.random(),
        "production_rank": rng.random(),
        "fitness_rank": rng.random(),
        "fitness_activity": rng.random(),
        "fitness_binding": rng.random(),
        "fitness_expression": rng.random(),
        "fitness_stability": rng.random(),
        "high_findings": 0,
        "medium_findings": 0,
        "low_findings": 0,
    }
    values.update(overrides)
    return harness.Candidate(
        sequence=sequence, target=target, mutations=mutations,
        stratum=harness._stratum(mutations), **values
    )


def _population(count=400, seed=3):
    rng = random.Random(seed)
    parent = "".join(rng.choice(AMINO_ACIDS) for _ in range(60))
    candidates = []
    for index in range(count):
        residues = list(parent)
        for position in rng.sample(range(len(parent)), rng.randint(1, 5)):
            residues[position] = rng.choice(AMINO_ACIDS)
        sequence = "".join(residues)
        candidates.append(
            _candidate(rng, sequence, rng.gauss(0.0, 1.0),
                       mutations=harness._mutations(sequence, parent))
        )
    return candidates, parent


class SequenceFeatureTests(unittest.TestCase):
    def test_consensus_recovers_the_dominant_residue_per_column(self):
        self.assertEqual(harness._consensus(["AAAA", "AAAA", "CCCC"]), "AAAA")

    def test_consensus_ignores_off_length_sequences(self):
        self.assertEqual(harness._consensus(["AAAA", "AAAA", "CC"]), "AAAA")

    def test_mutations_are_position_and_residue_pairs(self):
        self.assertEqual(harness._mutations("ACDE", "ACDE"), frozenset())
        self.assertEqual(harness._mutations("AGDE", "ACDE"), frozenset({(1, "G")}))

    def test_length_change_is_marked_rather_than_silently_aligned(self):
        self.assertEqual(harness._mutations("ACD", "ACDE"), frozenset({(-1, "length")}))

    def test_strata_partition_by_mutational_distance(self):
        self.assertEqual(harness._stratum(frozenset()), "parent")
        self.assertEqual(harness._stratum(frozenset({(1, "A")})), "single")
        self.assertEqual(harness._stratum(frozenset((i, "A") for i in range(3))), "double-triple")
        self.assertEqual(harness._stratum(frozenset((i, "A") for i in range(6))), "moderate")
        self.assertEqual(harness._stratum(frozenset((i, "A") for i in range(20))), "distant")

    def test_blosum_delta_is_zero_for_the_parent_and_negative_for_mutants(self):
        parent = "ACDEFGHIKL"
        self.assertEqual(harness._blosum_delta(parent, parent), 0.0)
        self.assertLess(harness._blosum_delta("AWDEFGHIKL", parent), 0.0)

    def test_blosum_delta_rejects_a_length_change(self):
        self.assertEqual(harness._blosum_delta("ACDE", "ACDEFG"), -1e9)


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates, cls.parent = _population()

    def test_registry_covers_every_required_comparator(self):
        self.assertEqual(
            set(harness.POLICIES),
            {
                "random_matched", "blosum62_top96", "protein_sol_top96",
                "netsolp_top96", "rank_profile_top96", "rank_profile_portfolio",
                "profile_balanced_top96", "profile_developability_top96",
            },
        )

    def test_every_available_policy_fills_a_full_plate_without_duplicates(self):
        for name, policy in harness.POLICIES.items():
            selection = policy(self.candidates, 11)
            if selection.status != "scored":
                continue
            with self.subTest(policy=name):
                self.assertEqual(len(selection.indices), harness.PLATE_SIZE)
                self.assertEqual(len(set(selection.indices)), harness.PLATE_SIZE)

    def test_score_ordered_policies_select_their_own_top_ranked_candidates(self):
        blosum = harness.policy_blosum(self.candidates, 1)
        best = sorted(
            range(len(self.candidates)), key=lambda index: -self.candidates[index].blosum
        )[:harness.PLATE_SIZE]
        self.assertEqual(set(blosum.indices), set(best))
        solubility = harness.policy_protein_sol(self.candidates, 1)
        self.assertEqual(
            set(solubility.indices),
            set(sorted(
                range(len(self.candidates)),
                key=lambda index: -self.candidates[index].protein_sol,
            )[:harness.PLATE_SIZE]),
        )

    def test_netsolp_reports_unavailable_rather_than_substituting_another_head(self):
        selection = harness.policy_netsolp(self.candidates, 1)
        self.assertEqual(selection.status, "unavailable")
        self.assertEqual(selection.indices, [])
        self.assertIn("onnxruntime", selection.note)

    def test_random_policy_is_reproducible_from_its_seed(self):
        first = harness.policy_random_matched(self.candidates, 5)
        second = harness.policy_random_matched(self.candidates, 5)
        third = harness.policy_random_matched(self.candidates, 6)
        self.assertEqual(first.indices, second.indices)
        self.assertNotEqual(first.indices, third.indices)

    def test_rank_profile_policies_are_deterministic(self):
        for policy in (harness.policy_rank_profile_top96, harness.policy_rank_profile_portfolio):
            with self.subTest(policy=policy.__name__):
                self.assertEqual(
                    policy(self.candidates, 1).indices, policy(self.candidates, 1).indices
                )

    def test_portfolio_policy_records_its_plate_roles(self):
        selection = harness.policy_rank_profile_portfolio(self.candidates, 1)
        self.assertTrue(selection.roles)
        self.assertEqual(sum(selection.roles.values()), harness.PLATE_SIZE)
        self.assertIn("exploitation", selection.roles)

    def test_high_severity_findings_are_pushed_out_of_the_ranked_plate(self):
        rng = random.Random(31)
        candidates = list(self.candidates)
        # Make one candidate the best on every score but carry a high finding.
        candidates[0] = _candidate(
            rng, candidates[0].sequence, candidates[0].target,
            blosum=0.0, protein_sol=1.0, prescreen=1.0, production_rank=1.0,
            fitness_rank=1.0, high_findings=2, mutations=candidates[0].mutations,
        )
        selection = harness.policy_rank_profile_top96(candidates, 1)
        self.assertNotIn(0, selection.indices)


if __name__ == "__main__":
    unittest.main()

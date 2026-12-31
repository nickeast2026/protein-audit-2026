import random
import tempfile
import unittest
from pathlib import Path

from protein_audit.clustering import (
    MINIMUM_INFORMATIVE_LENGTH,
    TWILIGHT_ALIGNED_COLUMNS,
    cluster_sequences,
    cross_split_leakage,
    local_identity,
    mmseqs_executable,
    split_clusters,
)


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _sequence(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(AMINO_ACIDS) for _ in range(length))


def _mutate(rng: random.Random, sequence: str, fraction: float) -> str:
    residues = list(sequence)
    for index in range(len(residues)):
        if rng.random() < fraction:
            residues[index] = rng.choice(AMINO_ACIDS)
    return "".join(residues)


class LocalIdentityTests(unittest.TestCase):
    def test_identical_sequences_are_reported_exactly(self):
        rng = random.Random(1)
        sequence = _sequence(rng, 200)
        result = local_identity(sequence, sequence)
        self.assertEqual(result.identity, 1.0)
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.method, "exact")

    def test_recovered_identity_tracks_the_planted_mutation_rate(self):
        rng = random.Random(2)
        parent = _sequence(rng, 300)
        for planted in (0.9, 0.7, 0.5):
            mutant = _mutate(rng, parent, 1.0 - planted)
            result = local_identity(parent, mutant)
            self.assertAlmostEqual(result.identity, planted, delta=0.12)
            self.assertGreater(result.coverage, 0.9)

    def test_unrelated_sequences_fail_the_coverage_guard(self):
        rng = random.Random(3)
        left, right = _sequence(rng, 300), _sequence(rng, 300)
        result = local_identity(left, right)
        # Short spurious alignments can reach 30% identity; coverage is what
        # separates them from a genuine homologue.
        self.assertLess(result.coverage, 0.5)

    def test_domain_embedded_in_a_much_longer_protein_is_detected(self):
        rng = random.Random(4)
        domain = _sequence(rng, 260)
        host = _sequence(rng, 500) + _mutate(rng, domain, 0.4) + _sequence(rng, 700)
        result = local_identity(domain, host)
        # A length-ratio prefilter of 0.50 never compares this pair at all.
        self.assertGreater(result.identity, 0.4)
        self.assertGreater(result.coverage, 0.9)

    def test_sequences_below_the_floor_claim_nothing(self):
        rng = random.Random(5)
        short = _sequence(rng, MINIMUM_INFORMATIVE_LENGTH - 1)
        result = local_identity(short, short[::-1])
        self.assertEqual(result.method, "below_informative_length")
        self.assertFalse(result.informative)
        self.assertFalse(result.twilight)

    def test_short_but_measurable_pairs_are_flagged_as_twilight_zone(self):
        rng = random.Random(6)
        parent = _sequence(rng, 55)
        mutant = _mutate(rng, parent, 0.3)
        result = local_identity(parent, mutant)
        # Reported, not refused: silently skipping short pairs would understate
        # leakage, which is the failure mode being audited.
        self.assertTrue(result.informative)
        self.assertGreater(result.identity, 0.3)
        self.assertLess(result.aligned_columns, TWILIGHT_ALIGNED_COLUMNS)
        self.assertTrue(result.twilight)

    def test_long_confident_alignments_are_not_twilight(self):
        rng = random.Random(7)
        parent = _sequence(rng, 300)
        result = local_identity(parent, _mutate(rng, parent, 0.2))
        self.assertFalse(result.twilight)


class ClusterSequenceTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        parent = _sequence(rng, 250)
        self.sequences = {
            "a1": parent,
            "a2": _mutate(rng, parent, 0.15),
            "a3": _mutate(rng, parent, 0.30),
            "b1": _sequence(rng, 250),
            "c1": _sequence(rng, 320),
        }

    def _cluster(self):
        return cluster_sequences(self.sequences, prefer_mmseqs=False)

    def test_homologues_share_a_cluster_and_strangers_do_not(self):
        result = self._cluster()
        representative = result.representative_by_id
        self.assertEqual(representative["a1"], representative["a2"])
        self.assertEqual(representative["a1"], representative["a3"])
        self.assertNotEqual(representative["a1"], representative["b1"])
        self.assertNotEqual(representative["a1"], representative["c1"])
        self.assertEqual(result.backend, "greedy")

    def test_clustering_is_deterministic(self):
        first, second = self._cluster(), self._cluster()
        self.assertEqual(first.representative_by_id, second.representative_by_id)
        self.assertEqual(first.members_by_representative, second.members_by_representative)

    def test_every_sequence_is_assigned_exactly_once(self):
        result = self._cluster()
        members = [
            member
            for group in result.members_by_representative.values()
            for member in group
        ]
        self.assertEqual(sorted(members), sorted(self.sequences))

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            cluster_sequences(self.sequences, identity_threshold=0.0, prefer_mmseqs=False)
        with self.assertRaises(ValueError):
            cluster_sequences(self.sequences, coverage_threshold=1.5, prefer_mmseqs=False)
        with self.assertRaises(ValueError):
            cluster_sequences({}, prefer_mmseqs=False)

    def test_summary_dictionary_reports_the_backend_and_thresholds(self):
        payload = self._cluster().to_dict()
        self.assertEqual(payload["backend"], "greedy")
        self.assertEqual(payload["identity_threshold"], 0.30)
        self.assertEqual(payload["coverage_threshold"], 0.80)
        self.assertEqual(payload["sequence_count"], len(self.sequences))


class SplitAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(13)
        sequences = {}
        for family in range(8):
            parent = _sequence(rng, 200)
            sequences[f"f{family}_a"] = parent
            sequences[f"f{family}_b"] = _mutate(rng, parent, 0.2)
        cls.sequences = sequences
        cls.result = cluster_sequences(sequences, prefer_mmseqs=False)

    def test_whole_clusters_land_in_one_split(self):
        splits = split_clusters(self.result, salt="test-salt")
        for members in self.result.members_by_representative.values():
            self.assertEqual(len({splits[member] for member in members}), 1)

    def test_split_assignment_is_deterministic_and_salt_sensitive(self):
        first = split_clusters(self.result, salt="alpha")
        second = split_clusters(self.result, salt="alpha")
        third = split_clusters(self.result, salt="beta")
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

    def test_cluster_disjoint_splits_leave_no_cross_split_leakage(self):
        splits = split_clusters(self.result, salt="test-salt")
        self.assertEqual(cross_split_leakage(self.sequences, splits), [])

    def test_leakage_is_reported_when_a_cluster_is_broken_apart(self):
        splits = split_clusters(self.result, salt="test-salt")
        representative = next(
            key
            for key, members in self.result.members_by_representative.items()
            if len(members) > 1
        )
        broken = dict(splits)
        members = self.result.members_by_representative[representative]
        broken[members[0]] = "train"
        broken[members[1]] = "test"
        leaked = cross_split_leakage(self.sequences, broken)
        self.assertTrue(leaked)
        self.assertGreaterEqual(leaked[0].identity, 0.30)
        self.assertNotEqual(leaked[0].left_split, leaked[0].right_split)

    def test_zero_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            split_clusters(self.result, salt="x", weights=(("train", 0),))


class BackendDiscoveryTests(unittest.TestCase):
    def test_missing_binary_reports_none_so_the_fallback_is_used(self):
        self.assertIsNone(mmseqs_executable("protein-audit-no-such-binary"))


class WindowsMmseqsDiscoveryTests(unittest.TestCase):
    """The Windows build must be reached through its wrapper, not its binary.

    The official win64 bundle is Cygwin/busybox based. Driving bin/mmseqs.exe
    directly fails with "Failed to execute .../easycluster.sh", because the
    bundled shell has not been set up; mmseqs.bat does that first.
    """

    def test_a_sibling_bat_wrapper_is_preferred_over_the_raw_binary(self):
        root = Path(tempfile.mkdtemp(prefix="protein-audit-mmseqs-discovery-"))
        (root / "bin").mkdir()
        binary = root / "bin" / "mmseqs.exe"
        binary.write_text("", encoding="ascii")
        (root / "mmseqs.bat").write_text("", encoding="ascii")
        self.assertEqual(mmseqs_executable(str(binary)), str(root / "mmseqs.bat"))

    def test_a_binary_with_no_wrapper_is_used_as_given(self):
        root = Path(tempfile.mkdtemp(prefix="protein-audit-mmseqs-discovery-"))
        (root / "bin").mkdir()
        binary = root / "bin" / "mmseqs.exe"
        binary.write_text("", encoding="ascii")
        self.assertEqual(mmseqs_executable(str(binary)), str(binary))


if __name__ == "__main__":
    unittest.main()

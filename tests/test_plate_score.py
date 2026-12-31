"""The stdlib scorer for the fitted plate score.

Fitting happens offline with scikit-learn; everything here must run on the
standard library alone, be deterministic, and treat an absent signal as neutral
rather than as the worst possible value.
"""

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

from protein_audit.plate_score import (
    FEATURE_NAMES,
    MISSING_IMPUTED_PERCENTILE,
    OPTIONAL_FEATURES,
    PLATE_SCORE_SCHEMA_VERSION,
    PlateScoreModel,
    build_feature_matrix,
    load_plate_score_model,
    rank_by_plate_score,
    rank_normalize,
    score_candidates,
)


def _model(**weights):
    coefficients = {name: 0.0 for name in FEATURE_NAMES}
    coefficients.update({f"{name}__present": 0.0 for name in OPTIONAL_FEATURES})
    coefficients.update(weights)
    return PlateScoreModel(
        intercept=0.0, coefficients=coefficients, model_id="test",
        training_scope={}, validation={},
    )


class RankNormalizeTests(unittest.TestCase):
    def test_maps_to_zero_one_in_order(self):
        self.assertEqual(rank_normalize([10.0, 20.0, 30.0]), [0.0, 0.5, 1.0])

    def test_ties_share_the_average_percentile(self):
        self.assertEqual(rank_normalize([5.0, 5.0, 9.0]), [0.25, 0.25, 1.0])

    def test_missing_values_impute_to_the_median_not_the_worst(self):
        result = rank_normalize([1.0, None, 3.0])
        self.assertEqual(result[1], MISSING_IMPUTED_PERCENTILE)
        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[2], 1.0)

    def test_all_missing_and_single_value_are_neutral(self):
        self.assertEqual(rank_normalize([None, None]), [MISSING_IMPUTED_PERCENTILE] * 2)
        self.assertEqual(rank_normalize([4.0]), [MISSING_IMPUTED_PERCENTILE])

    def test_scale_and_offset_do_not_change_the_result(self):
        self.assertEqual(
            rank_normalize([1.0, 2.0, 3.0]), rank_normalize([-1000.0, 5.0, 1e6])
        )


class FeatureMatrixTests(unittest.TestCase):
    def test_presence_flags_accompany_every_optional_signal(self):
        matrix, order = build_feature_matrix([
            {"blosum": -1.0, "protein_sol": 0.5},
            {"blosum": -2.0},
        ])
        self.assertEqual(len(order), len(FEATURE_NAMES) + len(OPTIONAL_FEATURES))
        self.assertEqual(matrix[0][order.index("protein_sol__present")], 1.0)
        self.assertEqual(matrix[1][order.index("protein_sol__present")], 0.0)

    def test_every_row_has_one_value_per_feature(self):
        matrix, order = build_feature_matrix([{"blosum": -1.0}, {"blosum": -2.0}])
        self.assertTrue(all(len(row) == len(order) for row in matrix))

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            build_feature_matrix([])


class ScoringTests(unittest.TestCase):
    def _candidates(self):
        return [
            {"blosum": -30.0, "fitness_rank": 0.1},
            {"blosum": -2.0, "fitness_rank": 0.9},
            {"blosum": -15.0, "fitness_rank": 0.5},
        ]

    def test_a_positive_weight_ranks_the_higher_signal_first(self):
        order = rank_by_plate_score(self._candidates(), _model(blosum=5.0))
        self.assertEqual(order[0], 1)
        self.assertEqual(order[-1], 0)

    def test_a_negative_weight_inverts_the_order(self):
        order = rank_by_plate_score(self._candidates(), _model(blosum=-5.0))
        self.assertEqual(order[0], 0)

    def test_scores_are_probabilities_and_ordered_with_the_ranking(self):
        scores = score_candidates(self._candidates(), _model(blosum=5.0))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in scores))
        self.assertGreater(scores[1], scores[0])

    def test_a_flat_model_is_the_intercept_everywhere(self):
        scores = score_candidates(self._candidates(), _model())
        self.assertEqual(len(set(round(value, 12) for value in scores)), 1)
        self.assertAlmostEqual(scores[0], 0.5)

    def test_extreme_weights_do_not_overflow(self):
        scores = score_candidates(self._candidates(), _model(blosum=1e6))
        self.assertTrue(all(math.isfinite(value) for value in scores))

    def test_ties_break_deterministically_by_index(self):
        candidates = [{"blosum": -1.0}, {"blosum": -1.0}, {"blosum": -1.0}]
        self.assertEqual(rank_by_plate_score(candidates, _model(blosum=5.0)), [0, 1, 2])

    def test_a_model_missing_a_coefficient_is_rejected(self):
        broken = PlateScoreModel(
            intercept=0.0, coefficients={"blosum": 1.0}, model_id="broken",
            training_scope={}, validation={},
        )
        with self.assertRaises(ValueError):
            score_candidates(self._candidates(), broken)


class RoundTripTests(unittest.TestCase):
    def test_a_model_survives_export_and_reload(self):
        model = _model(blosum=1.25, fitness_rank=-0.5)
        workspace = Path(tempfile.mkdtemp(prefix="protein-audit-plate-score-"))
        path = workspace / "model.json.gz"
        path.write_bytes(gzip.compress(json.dumps(model.to_dict()).encode("utf-8")))
        loaded = load_plate_score_model(path)
        self.assertEqual(loaded.coefficients, model.coefficients)
        self.assertEqual(loaded.intercept, model.intercept)
        self.assertEqual(
            score_candidates([{"blosum": -1.0}, {"blosum": -2.0}], loaded),
            score_candidates([{"blosum": -1.0}, {"blosum": -2.0}], model),
        )

    def test_an_unknown_schema_version_is_refused(self):
        payload = _model().to_dict()
        payload["schema_version"] = "something-else/9.0"
        with self.assertRaises(ValueError):
            PlateScoreModel.from_dict(payload)

    def test_the_exported_payload_states_its_claim_limit(self):
        payload = _model().to_dict()
        self.assertEqual(payload["schema_version"], PLATE_SCORE_SCHEMA_VERSION)
        self.assertIn("not a probability", payload["claim_limit"])


class WithinGroupRankTieTests(unittest.TestCase):
    """Guards the bug class that produced a false 0.9926 AUC during 0.24.

    Six features of the cached ProteinGym matrix are constant within an assay,
    and the row order of that cache correlates with the label at a median
    Spearman of +0.60. Any rank normalisation that breaks ties by position
    therefore turns a constant feature into a direct readout of the label.
    """

    def test_a_constant_column_stays_constant(self):
        self.assertEqual(len(set(rank_normalize([7.0] * 8))), 1)

    def test_position_never_breaks_a_tie(self):
        forward = rank_normalize([1.0, 1.0, 1.0, 5.0])
        self.assertEqual(forward[0], forward[1])
        self.assertEqual(forward[1], forward[2])
        self.assertGreater(forward[3], forward[0])

    def test_reordering_tied_inputs_does_not_change_their_values(self):
        self.assertEqual(
            sorted(rank_normalize([2.0, 2.0, 9.0, 2.0])),
            sorted(rank_normalize([2.0, 9.0, 2.0, 2.0])),
        )


if __name__ == "__main__":
    unittest.main()

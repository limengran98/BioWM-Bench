import tempfile
import unittest
from pathlib import Path

import numpy as np

from biowm.external_benchmark import carry_forward, read_predictions, trajectory_scores


class ExternalBenchmarkTest(unittest.TestCase):
    def test_scoring_masks_targets_and_weights_cells_equally(self):
        truth = np.array([[1, np.nan], [3, np.nan], [6, 8], [np.nan, np.nan]])
        points = np.zeros_like(truth)
        result = trajectory_scores(points, truth, np.array([0, 0, 1, 1]), 0, 2)
        self.assertEqual(result["nmae"], 2.25)
        self.assertEqual(result["scored_windows"], 3)
        self.assertEqual(result["scored_cells"], 2)
        self.assertEqual(result["windows_without_truth"], 1)

    def test_reference_uses_only_latest_visible_value_or_training_center(self):
        history = np.array([[1.0, np.nan, 3.0], [1.0, 2.0, np.nan], [np.nan] * 3])
        np.testing.assert_array_equal(carry_forward(history, 5, 2), [[3, 3], [2, 2], [5, 5]])

    def test_prediction_join_accepts_reordering_and_rejects_malformed_files(self):
        ids = np.arange(2)
        points = np.array([[2.0], [1.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.npz"
            np.savez(path, id=ids[::-1], after=points)
            np.testing.assert_array_equal(read_predictions(path, ids, 1, ("after",))["after"], points[::-1])
            with self.assertRaisesRegex(ValueError, "required arrays"):
                read_predictions(path, ids, 1, ("before", "after"))
            np.savez(path, id=[0, 0], after=points)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                read_predictions(path, ids, 1, ("after",))
            np.savez(path, id=ids, after=[[1.0], [np.nan]])
            with self.assertRaisesRegex(ValueError, "finite"):
                read_predictions(path, ids, 1, ("after",))


if __name__ == "__main__":
    unittest.main()

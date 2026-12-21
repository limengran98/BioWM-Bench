"""Test A/D tensors and fold statistics without loading private study inputs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from biowm.external_benchmark import evaluate, release_spec, support, write_baseline
from biowm.external_trajectories import nmae, persistence, prepare, view_names


class TrajectoryChecks(unittest.TestCase):
    def test_trajectory_tasks_cover_all_archived_sources(self):
        for row in support():
            if row["paper_task"] in ("A", "D"):
                self.assertEqual(set(row["external"]), set(row["archived_sources"]))
        self.assertEqual(release_spec("S02", "A4")["reveal_frames"], 5)
        self.assertEqual(release_spec("S02", "H")["paper_task"], "H")
        self.assertEqual(view_names(release_spec("M03", "A1")), ("after",))
        with self.assertRaises(ValueError):
            release_spec("M03", "A4")

    def test_missing_channels_and_equal_weight_hierarchy(self):
        history = np.array([[[1., np.nan], [np.nan, np.nan]], [[1., 0.], [3., 1.]]])
        np.testing.assert_array_equal(persistence(history, 2), [[[1, 0], [1, 0]], [[3, 1], [3, 1]]])
        y = np.array([1., 3., 4., 7., 8., np.nan])[:, None, None]
        labels = dict(target=y, groups=np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0],
                                                [3, 2, 1], [4, 3, 1]]))
        # cell means 2, 4, 7, 8; group means 3, 7, 8; acquisition means 5, 8.
        self.assertEqual(nmae(np.zeros_like(y), labels), 6.5)

    def test_revision_roundtrip_masks_labels_and_checks_baselines(self):
        spec = release_spec("M01", "A4")
        spec["folds"] = {k: dict(reference=1., before=2.) for k in ("1", "2")}
        window = np.ones((2, 12, 1))
        window[:, 7] = 2.
        window[:, 8:] = 3.
        window[1, 8:] = np.nan
        rows = [("train", "t", window, np.arange(2), None), ("test", "v", window, np.arange(2), None)]
        folds = [(k, rows, 0., 1.) for k in spec["folds"]]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "biowm.external_trajectories.prefix_folds", return_value=folds
        ), patch("biowm.external_benchmark.release_spec", return_value=spec):
            root = Path(tmp)
            source = root / "M01.json"
            source.write_text("{}")
            bundle, forecasts = root / "bundle", root / "predictions"
            prepare(spec, source, bundle)
            with np.load(bundle / "fold-1/before.npz", allow_pickle=False) as masked:
                self.assertEqual(set(masked), {"id", "history"})
                self.assertEqual(len(masked["id"]), 2)
                self.assertTrue(np.isnan(masked["history"][:, -1]).all())
            write_baseline(bundle, forecasts, "A4")
            args = dict(task="A4", model="test", track="controlled", external_data=None)
            scores = evaluate(bundle, forecasts, **args)["summary"]
            self.assertEqual(scores["model_after_nmae"]["mean"], 1.)
            self.assertEqual(scores["extra_gain_nmae"]["mean"], 0.)
            for fold in spec["folds"]:
                np.savez(forecasts / f"fold-{fold}.npz", id=[1, 0], before=np.ones((2, 4, 1)),
                         after=np.full((2, 4, 1), 3.))
            scores = evaluate(bundle, forecasts, **args)["summary"]
            self.assertEqual(scores["model_after_nmae"]["mean"], 0.)
            self.assertEqual(scores["extra_gain_nmae"]["mean"], 1.)
            spec["folds"]["1"]["reference"] = 2.
            with self.assertRaisesRegex(ValueError, "persistence"):
                prepare(spec, source, root / "failed")
            self.assertFalse((root / "failed").exists())

"""Exercise installed source panels, prediction validation and published controls."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from biowm.catalog import PAPER_TASKS
from biowm.external_benchmark import checked_bundle, evaluate, release_spec, support, write_baseline
from biowm.external_inputs import prepare_panel
from biowm.external_scores import plate_order, protein_score, read_submission


def result(bundle, path, key):
    return evaluate(bundle, path, task=key, model="test-v1", track="controlled", external_data=None)


class PanelTests(unittest.TestCase):
    def test_support_matches_archive_with_distinct_key_spaces(self):
        rows = support()
        self.assertEqual([row["paper_task"] for row in rows], list("ABCDEFGH"))
        self.assertEqual(sum(row["archived_settings"] for row in rows), 350)
        self.assertEqual(sum(len(row["external"]) for row in rows), 11)
        for row in rows:
            self.assertTrue(row["external"])
            self.assertLessEqual(row["external"].keys(), set(row["archived_sources"]))
            for source in row["external"]:
                release_spec(source, row["task"])
        for source, wrong in [("O09", None), ("O09", "A2"), ("S04", "D"), ("S09", "C"), ("M04", "B")]:
            with self.assertRaises(ValueError):
                release_spec(source, wrong)

    def test_included_releases_match_every_reference_fold(self):
        for source, letter in (("M04", "B"), ("O09", "E"), ("O09", "F"), ("O09", "G"),
                               ("S02", "H"), ("M03", "H")):
            with self.subTest(source=source, task=letter), TemporaryDirectory() as root:
                folder = Path(root) / "bundle"
                out = Path(root) / "pred"
                key = PAPER_TASKS[letter][0]
                spec = release_spec(source, key)
                prepare_panel(spec, None, folder)
                with np.load(folder / "fold-1/inputs.npz", allow_pickle=False) as inputs:
                    self.assertFalse({"hits", "peaks", "query", "retention", "future", "target",
                                      "feedback_1", "feedback_2", "support", "feedback_1_controls"} & set(inputs.files))
                write_baseline(folder, out, key)
                score = result(folder, out, key)
                self.assertEqual(score["paper_task"], letter)
                self.assertEqual(len(score["folds"]), len(spec["folds"]))
                for row in score["folds"]:
                    self.assertAlmostEqual(row["model"], spec["folds"][str(row["fold"])]["reference"])
                    self.assertAlmostEqual(row["advantage"], 0)
                if letter == "F":
                    self.assertEqual(len(score["folds"][0]["retention_energy"]), 3)
                    with (folder / "fold-1/reveal-2.npz").open("ab") as stream:
                        stream.write(b"changed")
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        result(folder, out, key)
                if letter == "G":
                    with self.assertRaises(ValueError):
                        checked_bundle(folder, "B")
                    self.assertEqual(score["folds"][0]["budgets"], [0, 4, 8, 16])
                    for k in spec["folds"]:
                        ids = np.arange(16)
                        np.savez(out / f"fold-{k}.npz", id=ids[::-1], rank=plate_order(k, ids, True)[::-1])
                    coverage = result(folder, out, key)
                    self.assertAlmostEqual(coverage["folds"][0]["model"], 1.7324954221142126)
                if letter == "H":
                    example = Path(root) / "example"
                    subprocess.run([sys.executable, "examples/external_predictions.py", "--bundle", str(folder),
                                    "--output", str(example)], check=True)
                    policy = result(folder, example, key)
                    expected = {"S02": 0.697503249774471, "M03": 0.9112354525008424}[source]
                    self.assertAlmostEqual(policy["summary"]["model"]["mean"], expected)
                    self.assertGreater(policy["summary"]["advantage"]["mean"], 0)

    def test_protein_masks_measurements_before_averaging_wells(self):
        data = dict(well=np.array([1, 1, 2]), scale=np.array([2., 1.]))
        target = np.array([[0, 1], [0, np.nan], [8, 3]])
        self.assertEqual(protein_score(data, {"target": target}, np.zeros_like(target)), 2.)

    def test_decisions_are_discrete_and_unambiguous(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "fold-1.npz"
            ids = np.arange(16)
            valid = plate_order("1", ids)
            for bad in (np.zeros_like(valid), valid.astype(float), valid + 1, valid[:, 0]):
                np.savez(path, id=ids, rank=bad)
                with self.assertRaises(ValueError):
                    read_submission(path, ids, {"rank": valid})
            for bad in (ids, ids * 0 + 7, np.ones(16), np.ones(16) * np.nan):
                np.savez(path, id=ids, frame=bad)
                with self.assertRaises(ValueError):
                    read_submission(path, ids, {"frame": ids}, 6)
            np.savez(path, id=ids * 0, protein=np.zeros((16, 19)))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                read_submission(path, ids, {"protein": np.zeros((16, 19))})

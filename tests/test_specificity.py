"""Run from the repository or the unpacked review archive using only NumPy."""
from pathlib import Path
import unittest
from statistics import mean, stdev

import numpy as np

from scripts.specificity.inputs import read, OUT
from scripts.specificity.permutation import holm, shuffled_score, score_products
from scripts.specificity.score import aggregate, match, wmse


def table(name):
    return read(OUT / (name + ".tsv"), "\t")


class MetricTests(unittest.TestCase):
    def test_swap_tie_and_shared_offsets(self):
        y = np.array([[1., 0.], [0., 2.]])
        self.assertEqual(match(y, y), 1)
        self.assertEqual(match(y, y[::-1]), 0)
        self.assertEqual(match(y, np.full_like(y, 2.)), .5)
        self.assertEqual(match(y + 7., y - 30.), 1)
        # Feature weights are normalized within each query.
        self.assertAlmostEqual(wmse(y, np.zeros_like(y)), 2.5)

    def test_pairwise_randomization(self):
        rng = np.random.default_rng(1337)
        for n in [2, 3, 8]:
            y, model, shift = rng.normal(size=(3, n, 5))
            scores = shuffled_score(y, [model, shift], rng, draws=1024)
            self.assertAlmostEqual(scores[0], match(y, model) - match(y, shift))
            self.assertLess(abs(scores[1:].mean()), .05)
            np.testing.assert_array_equal(shuffled_score(y, [model, model], rng, draws=10), 0.)

    def test_holm(self):
        tests = [dict(p_upper=x) for x in (.04, .011, .012, .9)]
        holm(tests)
        np.testing.assert_allclose([r['holm'] for r in tests], [.08, .044, .044, .9])


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.folds, cls.results = aggregate(table("panels"))

    def test_full_reconstruction(self):
        self.assertEqual(len(self.points), 3 * 304)
        self.assertEqual(len(self.folds), 3 * 3 * 134)
        self.assertLess(max(r["energy_abs_diff"] for r in self.points), 3.31e-7)
        for records, name in [(self.points,"budgets"), (self.folds,"folds"), (self.results,"summary")]:
            original = table(name)
            self.assertEqual(len(records), len(original))
            for r, archived in zip(records, original):
                self.assertEqual(r.keys(), archived.keys())
                for k, v in r.items():
                    if isinstance(v, str) or v is None:
                        self.assertEqual(v or "", archived[k])
                    else:
                        self.assertAlmostEqual(v, float(archived[k]), places=11)
        replay = table("replay_check")
        self.assertEqual(len({(r["id"], r["fold"]) for r in replay}), 134)
        self.assertEqual(sum(int(r["arrays"]) for r in replay), 272)
        self.assertTrue(all(int(r["identical"]) == 1 for r in replay))

    def test_count_and_direction(self):
        for stage in ["zero", "auc"]:
            results = [r for r in self.results if r["stage"] == stage]
            self.assertEqual(len(results), 23)
            self.assertEqual(sum(r["match_model_n"] for r in results), 96)
            self.assertEqual({r["id"] for r in results if r["match_model"] is None}, {"F219", "F220"})
            for key, wins in [("energy", 0), ("wmse", 3), ("match", 5)]:
                gains = [r[key+"_gain_vs_shifted"] for r in results if r[key+"_model_n"]]
                self.assertEqual(sum(x > 1e-10 for x in gains), wins)
            for r in results:
                if r["n"] == 1:
                    self.assertIsNone(r["wmse_model_sd"])
                    self.assertIsNone(r["match_gain_vs_shifted_sd"])

    def test_conditional_result_and_mask(self):
        zero = {r["id"]: r for r in self.results if r["stage"] == "zero"}
        permutation = table("permutation")
        self.assertEqual(len(permutation), 21)
        self.assertEqual([p["id"] for p in permutation if float(p["holm"]) < .05], ["F222"])
        checked = [dict(p_upper=float(p["p_upper"])) for p in permutation]
        holm(checked)
        for p, calc in zip(permutation, checked):
            self.assertEqual(int(p["draws"]), 20000)
            self.assertAlmostEqual(float(p["holm"]), calc["holm"])
            self.assertAlmostEqual(float(p["gain"]), zero[p["id"]]["match_gain_vs_shifted"])
        mask = table("target_mask")
        for rid in {r["id"] for r in mask}:
            all_scores = [float(r["match"]) for r in mask if r["id"] == rid and r["region"] == "all"]
            self.assertAlmostEqual(mean(all_scores), zero[rid]["match_model"])
            self.assertAlmostEqual(stdev(all_scores), zero[rid]["match_model_sd"])
        m = [r for r in mask if r["id"] == "F222" and r["region"] == "untargeted_features"]
        self.assertEqual([int(r["features"]) for r in m], [253,252,251])
        self.assertTrue(all(float(r["match"]) > .5 for r in m))
        self.assertEqual(round(100*mean(float(r["match"]) for r in m), 1), 61.2)

    def test_portable_assignment_matrices(self):
        records = {r["id"]+"_"+r["fold"]+"_"+r["panel"]+"_"+r["predictor"]:r
                   for r in table("panels") if r["budget"] == "0" and int(r["conditions"]) > 1}
        rng = np.random.default_rng(73)
        with np.load(OUT/"assignment_products.npz", allow_pickle=False) as archive:
            self.assertEqual(len(records), len(archive.files) * 3)
            self.assertEqual(len(archive.files), 784)
            for key in archive.files:
                products = archive[key]
                self.assertLess(np.abs(products.mean(axis=1)).max(), 1e-8)
                self.assertLess(np.abs(products.mean(axis=2)).max(), 1e-8)
                gain = score_products(products, rng, draws=0)[0]
                expected = float(records[key+"_model"]["match"]) - float(records[key+"_shifted"]["match"])
                self.assertAlmostEqual(gain, expected, places=11)

    def test_first_response_closes_assignment_gap(self):
        values = {(r["budget"], r["predictor"], r["fold"]):r["match"]
                  for r in self.points if r["id"] == "F222"}
        for budget, expected in [(1, 70.3), (2, 74.1)]:
            rates = [values[budget, "model", f] for f in (1,2,3)]
            self.assertEqual(rates, [values[budget, "shifted", f] for f in (1,2,3)])
            self.assertEqual(round(100*mean(rates), 1), expected)
        gains = {r["stage"]:r["match_gain_vs_shifted"] for r in self.results if r["id"]=="F222"}
        self.assertAlmostEqual(gains["auc"], gains["zero"]/4)

    def test_periods(self):
        rows = read(Path("reports/exploratory/s02_pattern_check.tsv"), "\t")
        unseen = [r for r in rows if r["pattern_30_slots"] == "unseen"]
        self.assertEqual([int(r["fields"]) for r in unseen], [20, 10, 10])
        self.assertEqual([int(r["replicates"]) for r in unseen], [1,1,1])
        self.assertEqual([int(r["GRU_fields_above_direct"]) for r in unseen], [11,9,2])
        self.assertEqual([round(float(unseen[0][k+"_pct"]), 2) for k in ["direct","GRU","LatentODE"]],
                         [69.13,79.51,80.39])


if __name__ == "__main__":
    unittest.main()

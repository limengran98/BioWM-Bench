"""Regression checks for the supplementary audit, using only NumPy and the archived CSVs."""
import unittest
from pathlib import Path
from statistics import mean
from scripts.reconstruction.common import groups, read
from scripts.reconstruction.summarize import sign_p
from scripts.reconstruction.verify import verify


ROOT = Path("reports/reconstruction")


class SupplementTest(unittest.TestCase):
    def test_frozen_results_and_evidence(self):
        self.assertEqual(len(verify(ROOT)),44)

    def test_sign_test_uses_sources(self):
        self.assertEqual(sign_p([1]*6),.03125)
        self.assertEqual(sign_p([0,1,-1]),1.)
        self.assertEqual(sign_p([0,0]),1.)

    def test_before_and_after_comparison(self):
        a4 = read(ROOT/"update_ranks.csv")
        rows = [r for r in a4 if r["group"]=="all" and r["omit"]=="none"]
        self.assertEqual(len(rows),10)
        self.assertEqual(sum(r["initial_rank"]==r["n"] for r in rows),10)
        self.assertEqual(sum(r["final_rank"]=="1" for r in rows),2)

    def test_means_follow_field_then_replicate(self):
        data = read(ROOT/"s02_fields.csv")
        reports = read(ROOT/"timing_summary.csv")
        for method in ("schedule","B03","fixed","B06"):
            rows = [r for r in data if r["policy"]==method]
            hit = mean(mean(int(r["hits"])/int(r["peaks"]) for r in fold)
                       for fold in groups(rows,"fold").values())
            record, = [r for r in reports if r["policy"]==method and r["source"]=="S02"]
            self.assertAlmostEqual(hit,float(record["hit"]))

    def test_affine_budget_auc_join(self):
        b = [r for r in read(ROOT/"comparisons.csv") if r["task"]=="B"]
        u = {r["id"]:r for r in read(ROOT/"budget_summary.csv") if r["stage"]=="auc"}
        self.assertEqual(len(u),len(b))
        for r in b:
            self.assertAlmostEqual(float(r["added_score"]),float(u[r["id"]]["affine"]))
            self.assertAlmostEqual(float(r["original_model"]),float(u[r["id"]]["score"]))


    def test_uncertainty_against_raw_groups(self):
        import numpy as np

        pairs = groups(read(ROOT/"paired_groups.csv"), "id")
        summary = read(ROOT/"paired_statistics.tsv", "\t")
        self.assertEqual(len(summary), 238)
        self.assertEqual({r["id"] for r in summary}, {key[0] for key in pairs})
        self.assertEqual({r["id"] for r in summary if r["n"] == "1"}, {"F221","F224"})
        for r in summary:
            rows = pairs[r["id"],]
            self.assertEqual(int(r["n"]), len(rows))
            m, o, a = np.array([[float(q[k]) for q in rows]
                                for k in ("original_model", "original_reference", "added_score")])
            for col, x in [("model", m), ("original", o), ("added", a),
                           ("original_minus_model", o-m), ("added_minus_model", a-m)]:
                self.assertAlmostEqual(float(r[col+"_mean"]), x.mean(), places=10)
                if len(x) > 1:
                    self.assertAlmostEqual(float(r[col+"_sd"]), x.std(ddof=1), places=10)
                else:
                    self.assertEqual(r[col+"_sd"], "")
            for name, x in [("original", o), ("added", a)]:
                self.assertEqual(int(r["model_wins_vs_"+name]), (m < x).sum())
                self.assertEqual(int(r[name+"_wins_vs_model"]), (m > x).sum())

    def test_interval_units_and_replayed_timing(self):
        intervals = read(ROOT/"paired_intervals.tsv", "\t")
        self.assertEqual(len(intervals), 8)
        self.assertEqual([int(r["n"]) for r in intervals], [13,6,14,14,14,14,5,5])
        for r in intervals:
            self.assertLessEqual(float(r["ci_low"]), float(r["estimate"]))
            self.assertLessEqual(float(r["estimate"]), float(r["ci_high"]))
        timing = {r["policy"]:r for r in read(ROOT/"timing_summary.csv") if r["source"]=="S02"}
        for row, policy in zip(intervals[-2:], ("B03","B06")):
            for k in ("estimate","ci_low","ci_high"):
                ref = "schedule_minus_policy" if k=="estimate" else k
                self.assertAlmostEqual(float(row[k]), 100*float(timing[policy][ref]))
        transfer, = [r for r in read(ROOT/"by_task.csv") if r["task"]=="B"]
        self.assertAlmostEqual(float(transfer["median_effect"])+1, float(intervals[1]["estimate"]))

    def test_pairing_rejects_duplicate_groups(self):
        from scripts.reconstruction.uncertainty import summarize_setting

        row = read(ROOT/"paired_groups.csv")[0]
        with self.assertRaisesRegex(ValueError,"Repeated group"):
            summarize_setting([row, row])


if __name__=="__main__":
    unittest.main()

"""Check the manuscript's denominators and main contrasts against held-out scores."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import unittest

from biowm.catalog import reference_results


ROOT = Path(__file__).resolve().parents[1]


def records(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.endswith(".tsv") else ","))


class ManuscriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = {r["result_id"]: r for r in reference_results()["results"]}
        cls.paired = records("reports/reconstruction/paired_statistics.tsv")

    def test_default_catalog_matches_all_paper_series(self):
        fields = {"model_mean": "model_mean", "control_mean": "original_mean",
                  "paired_advantage_mean": "original_minus_model_mean",
                  "model_sample_sd": "model_sd", "control_sample_sd": "original_sd",
                  "paired_advantage_sample_sd": "original_minus_model_sd"}
        self.assertEqual(len(self.paired), 238)
        for row in self.paired:
            result = self.scores[row["id"]]
            self.assertEqual(result["primary_series"], row["series"], row["id"])
            score = result["series"][row["series"]]
            self.assertEqual(score["test_groups"], int(row["n"]))
            for k, column in fields.items():
                if row[column]:
                    self.assertAlmostEqual(score[k], float(row[column]), delta=1e-9, msg=row["id"])
                else:
                    self.assertEqual(score["test_groups"], 1)
                    self.assertIsNone(score.get(k))

    def test_coverage_and_overlap(self):
        counts = Counter(r["task"] for r in self.scores.values())
        self.assertEqual([sum(counts[k] for k in tasks)
                          for tasks in (("A1", "A2", "A3"), ("A4", "B", "C"), ("D", "H"))], [155, 137, 114])
        self.assertEqual(len(self.scores), 406)
        self.assertEqual(len({(r["source_id"], r["method_id"]) for r in self.scores.values()}), 182)
        both = defaultdict(set)
        for r in self.paired:
            if float(r["model_mean"]) < min(float(r["added_mean"]), float(r["original_mean"])):
                both[r["task"]].add((r["source"], r["code"]))
        self.assertEqual({k: len(v) for k, v in both.items()}, {"A1": 50, "A4": 45})
        self.assertLessEqual(both["A4"], both["A1"])

    def test_original_population_setting_means_from_paired_scores(self):
        # Each method is compared with its own matched draws, using unrounded means.
        rows = [r for r in self.paired if r["task"] == "A2"]
        by_id = defaultdict(list)
        for r in records("reports/reconstruction/paired_groups.csv"):
            if r["task"] == "A2":
                by_id[r["id"]].append(r)
        self.assertEqual(len(rows), 24)
        self.assertEqual(set(by_id), {r["id"] for r in rows})
        self.assertEqual(len({r["source"] for r in rows}), 6)
        self.assertEqual(len({r["code"] for r in rows}), 4)
        self.assertEqual(len({(r["source"], r["code"]) for r in rows}), 24)
        for r in rows:
            rid = r["id"]
            pairs = by_id[rid]
            self.assertEqual(len(pairs), 2, rid)
            self.assertEqual(len({p["group"] for p in pairs}), 2, rid)
            self.assertEqual(r["setting"], self.scores[rid]["setting"])
            for pair in pairs:
                for key in ("source", "code", "setting", "series"):
                    self.assertEqual(pair[key], r[key], rid)
            self.assertEqual(r["series"], "共同起点")
            model = mean(float(p["original_model"]) for p in pairs)
            last = mean(float(p["original_reference"]) for p in pairs)
            self.assertAlmostEqual(model, float(r["model_mean"]), places=10, msg=rid)
            self.assertAlmostEqual(last, float(r["original_mean"]), places=10, msg=rid)
            self.assertLess(last, model, rid)

    def test_complete_paper_comparisons(self):
        # Paired scores include the 56 added settings and the second reference.
        settings = {r["id"]: r for r in records("reports/expanded/settings_406.csv")}
        self.assertEqual(settings.keys(), self.scores.keys())
        pairs = defaultdict(list)
        for row in records("reports/expanded/paired_1595.csv"):
            pairs[row["id"]].append(row)
        self.assertEqual(sum(len(p) for p in pairs.values()), 1595)
        wins = Counter()
        transfer = defaultdict(list)
        for rid, record in self.scores.items():
            s = settings[rid]
            primary = record["series"][record["primary_series"]]
            self.assertEqual(primary["test_groups"], len(pairs[rid]))
            scores = [mean(float(p[k]) for p in pairs[rid]) for k in ("score", "reference_1", "reference_2")]
            model, first, second = scores
            self.assertAlmostEqual(primary["model_mean"], model, delta=1e-10)
            self.assertAlmostEqual(primary["control_mean"], first, delta=1e-10)
            better = model > max(first, second) if s["better"] == "higher" else model < min(first, second)
            self.assertEqual(int(s["win_both"]), int(better))
            wins[s["task"]] += int(better)
            if s["task"] == "E":
                transfer[s["source"]].append(model / second)
        self.assertEqual([wins[k] for k in "ABCDEFGH"], [50, 1, 0, 45, 10, 0, 22, 0])
        self.assertEqual(round(median(median(v) for v in transfer.values()), 2), 1.15)

    def test_protein_readouts(self):
        rows = records("reports/reconstruction/s09_paired.csv")
        markers = {r["marker"] for r in rows}
        self.assertEqual(len(markers), 19)
        for model in ("B03", "B05", "B07"):
            wins = {m for m in markers if mean(float(r[model])-float(r["median"])
                                             for r in rows if r["marker"] == m) < 0}
            self.assertEqual(wins, {"DUSP6_cyt", "c-Jun_nuc", "NF-1_cyt", "Fra-1_nuc"})

    def test_revision_and_final_rank(self):
        sources = defaultdict(list)
        extra_wins = final_wins = 0
        for r in self.scores.values():
            if r["task"] != "A4":
                continue
            before, after = (r["series"][k] for k in ("看到新读数前", "看到新读数后"))
            reduction = before["model_mean"] - after["model_mean"]
            extra = reduction - before["control_mean"] + after["control_mean"]
            self.assertGreater(reduction, 0)
            self.assertAlmostEqual(extra, r["series"]["误差降幅"]["paired_advantage_mean"], delta=1e-6)
            extra_wins += int(extra > 0)
            final_wins += int(extra > 0 and after["model_mean"] < after["control_mean"])
            sources[r["source_id"]].append((extra, before["model_mean"], after["model_mean"]))
        self.assertEqual((extra_wins, final_wins), (67, 53))
        ranks = []
        for rows in sources.values():
            best_gain = max(rows)
            self.assertEqual(best_gain[1], max(v[1] for v in rows))
            ranks.append(1 + sum(v[2] < best_gain[2] for v in rows))
        self.assertEqual(Counter(ranks), {1: 2, 2: 1, 4: 2, 8: 5})

    def test_original_transfer_estimands(self):
        ratios = defaultdict(list)
        for r in self.paired:
            if r["task"] == "B":
                ratios[r["source"]].append(float(r["model_mean"]) / float(r["added_mean"]))
        self.assertEqual(len(ratios), 6)
        self.assertEqual(round(median(median(v) for v in ratios.values()), 2), 2.83)
        rows = records("reports/specificity/summary.tsv")
        for stage, expected in (("zero", (3, 7)), ("auc", (3, 10))):
            selected = [r for r in rows if r["stage"] == stage]
            self.assertEqual(len(selected), 23)
            self.assertEqual(tuple(sum(float(r[k]) > 0 for r in selected) for k in
                                   ("wmse_gain_vs_shifted", "own_control_wmse_gain_vs_shifted")), expected)

    def test_feedback_and_location_selection(self):
        for rid, reduction in (("F235", 4.11), ("F236", 0.07)):
            r = self.scores[rid]["series"]
            self.assertEqual(round(r["校正前"]["model_mean"] - r["校正后"]["model_mean"], 2), reduction)
        for rid, reduction in (("F237", 1.57), ("F238", -0.01)):
            self.assertEqual(round(self.scores[rid]["series"]["读取 16 条"]["paired_advantage_mean"], 2), reduction)
        groups = defaultdict(list)
        for r in self.scores.values():
            if r["result_id"].startswith("R"):
                groups[r["regime"], r["budget"]].append(r["series"])
        self.assertEqual(len(groups), 4)
        for key, expected in {("single", "one"): (23, 21, 17), ("single", "half"): (23, 22, 17),
                              ("multi", "one"): (24, 23, 20, 17, 6), ("multi", "half"): (23, 19, 20, 16, 7)}.items():
            rows = groups[key]
            self.assertEqual(len(rows), 24)
            def better(a, b):
                return sum(r[a]["model_mean"] < r[b]["model_mean"] for r in rows)
            wins = [sum(r[k]["paired_advantage_mean"] > 0 for r in rows) for k in ("own", "disagreement")]
            wins.append(better("own", "disagreement"))
            if key[0] == "multi":
                wins.extend([better("own", "own_blind"), better("disagreement", "blind")])
            self.assertEqual(tuple(wins), expected, key)
        rows = groups["multi", "one"]
        reductions = [100*r["own"]["paired_advantage_mean"]/r["own"]["control_mean"] for r in rows]
        self.assertEqual([round(f(reductions), 3) for f in (min, max)], [0.025, 4.811])
        self.assertEqual(sum(r["own"]["wins"] for r in rows), 76)
        self.assertEqual(sum(r["own"]["test_groups"] for r in rows), 80)
        counts = records("reports/decision_expanded/counts.csv")
        self.assertEqual([sum(int(r[k]) for r in counts) for k in
                          ("batches", "rounds", "scored", "after_initial", "feedback_changed_choices")],
                         [43, 484, 482, 439, 74])

    def test_gru_comparison_and_feedback_sensitivity(self):
        expected = {"S05": (1.514, -0.016, 0.451, 2),
                    "S06": (0.532, -0.799, 0.688, 3),
                    "S07": (0.071, -0.058, 0.130, 2)}
        for prefix in ("", "later_"):
            rows = [r for r in records("reports/decision_expanded/" + prefix + "summary.csv")
                    if (r["model"], r["budget"], r["mode"]) == ("B03", "one", "multi")]
            self.assertEqual({r["source"] for r in rows}, set(expected))
            for r in rows:
                def reduction(policy, control):
                    return 100 * (1 - float(r[policy]) / float(r[control]))
                change = reduction("own", "own_blind")
                disagreement = reduction("disagreement", "blind")
                self.assertGreater(change, 0)
                self.assertLess(disagreement, 0)
                if not prefix:
                    self.assertEqual((round(reduction("disagreement", "random"), 3),
                                      round(disagreement, 3), round(change, 3),
                                      int(r["disagreement_vs_random_wins"])), expected[r["source"]])

    def test_timing_catalog_from_hits(self):
        from scripts.timing_catalog import build
        timing, summaries, replicates, index = build()
        self.assertEqual(timing, reference_results(task="H")["results"])
        self.assertEqual(len({(r["source_id"], r["method_id"]) for r in timing}), 16)
        self.assertTrue(all(r["higher_is_better"] for r in timing))
        self.assertEqual(len(replicates), 64)
        published = records("reports/decision_expanded/decision_index.csv")
        self.assertEqual(len({r["id"] for r in published}), 114)
        for expected, filename in ((index, "decision_index"), (summaries, "timing_settings"),
                                   (replicates, "timing_replicates")):
            actual = records(f"reports/decision_expanded/{filename}.csv")
            self.assertEqual([{k: str(v) for k, v in row.items()} for row in expected],
                             [r for r in actual if r["id"].startswith("H")])

    def test_timing_and_forecast_rankings(self):
        rows = records("reports/decision_expanded/timing_settings.csv")
        for source, expected in (("S02", (52.87, 53.72, 35.67, 69.75, 7)),
                                 ("M03", (64.23, 80.12, 91.04, 91.12, 0))):
            group = [r for r in rows if r["source"] == source]
            best = min(group, key=lambda r: float(r["trajectory_nmae"]))
            peak = max(group, key=lambda r: float(r["hit"]))
            self.assertEqual((best["model"], peak["model"]), ("B03", "B06"))
            self.assertEqual(tuple(round(float(r[k])*100, 2) for r,k in
                              ((best,"hit"), (peak,"hit"), (peak,"fixed"), (peak,"schedule")))
                              + (sum(float(r["minus_fixed"]) > 0 for r in group),), expected)
            self.assertTrue(all(float(r["minus_schedule"]) < 0 for r in group))

    def test_timing_channels_share_one_replicate(self):
        rows = records("reports/reconstruction/timing_folds.csv")
        data = records("reports/decision_expanded/timing_replicates.csv")
        for row in data:
            for k, policy in (("hit", row["model"]), ("fixed", "fixed"), ("schedule", "schedule")):
                hits = [float(r["hit"]) for r in rows if (r["policy"], r["source"], r["fold"])
                        == (policy, row["source"], row["fold"])]
                self.assertEqual(len(hits), 2 if row["source"] == "M03" else 1)
                self.assertAlmostEqual(float(row[k]), mean(hits))

    def test_timing_denominators(self):
        data = records("reports/reconstruction/s02_fields.csv")
        rows = [r for r in data if r["policy"] == "schedule"]
        self.assertEqual(len(rows), 66)
        self.assertEqual([sum(int(r[k]) for r in rows) for k in ("choices", "origins", "peaks")],
                         [1482, 601535, 12416])
        by_policy = {r["policy"]: r for r in records("reports/reconstruction/timing_summary.csv")
                     if r["source"] == "S02"}
        for k, expected in (("schedule", (69.75, 1.815)), ("B06", (53.72, 1.517))):
            r = by_policy[k]
            self.assertEqual((round(100*float(r["hit"]), 2), round(100*float(r["yield_per_origin"]), 3)),
                             expected)

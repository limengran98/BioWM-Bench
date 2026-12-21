"""Contract checks for the public catalog and the two task naming schemes."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import unittest

from biowm.catalog import PAPER_TASKS, coverage, reference_results


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "biowm", "benchmark", *args],
        capture_output=True, text=True, timeout=30,
    )


class CatalogTest(unittest.TestCase):
    def test_coverage_uses_primary_series_and_distinct_totals(self):
        rows = [line.split() for line in coverage().splitlines()[1:]]
        self.assertEqual([r[0] for r in rows[:-1]], list("ABCDEFGH"))
        self.assertEqual([int(r[-2]) for r in rows[:-1]], [104, 24, 3, 80, 23, 2, 98, 16])
        self.assertEqual([int(r[-1]) for r in rows[:-1]], [392, 48, 9, 328, 134, 28, 348, 64])
        self.assertEqual(rows[-1], ["Total", "23", "15", "350", "1351"])

    def test_paired_table_matches_catalog_and_report(self):
        path = Path(__file__).resolve().parents[1] / "reports/reconstruction/paired_statistics.tsv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        catalog = {r["result_id"]: (r["source_id"], r["task"], r["method_id"])
                   for r in reference_results(archive_v1=True)["results"]}
        self.assertEqual(len(rows), len(catalog))
        self.assertEqual({r["id"]: (r["source"], r["task"], r["code"]) for r in rows}, catalog)
        self.assertEqual(sum(int(r["n"]) for r in rows), 967)
        self.assertEqual(len({(r["source"], r["code"]) for r in rows}), 142)
        wins = []
        for key in dict.fromkeys(r["task"] for r in rows):
            comparisons = [(float(r["original_minus_model_mean"]) > 0,
                            float(r["added_minus_model_mean"]) > 0)
                           for r in rows if r["task"] == key]
            wins.append((sum(a for a, b in comparisons), sum(b for a, b in comparisons),
                         sum(a and b for a, b in comparisons)))
        self.assertEqual(wins, [(67, 57, 50), (0, 6, 0), (0, 3, 0), (60, 49, 45),
                                (11, 0, 0), (0, 0, 0), (1, 0, 0)])

    def test_planning_matrix_still_exports_csv(self):
        result = subprocess.run(
            [sys.executable, "-m", "biowm", "matrix", "--source", "S04", "--task", "A1"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("source_id,task,target,method_id,"))
        self.assertIn("\nS04,A1,", result.stdout)

    def test_paper_filters_match_the_archive(self):
        for letter, key in zip("ABCDEFGH", ["A1", "A2", "A3", "A4", "B", "C", "D", "H"]):
            with self.subTest(letter=letter):
                self.assertEqual(PAPER_TASKS[letter][0], key)
                result = command("reference", "--paper-task", letter)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), reference_results(task=key))

    def test_filter_by_method_and_source(self):
        fields = ("--source", "S04", "--method", "B03")
        legacy = command("reference", "--task", "A4", *fields)
        paper = command("reference", "--paper-task", "D", *fields)
        self.assertEqual(legacy.stdout, paper.stdout)
        result = json.loads(paper.stdout)
        self.assertEqual(result["matching_results"], 1)
        self.assertEqual(result["results"][0]["result_id"], "F150")
        self.assertEqual(result["metadata"]["formal_results"], 350)

    def test_measurement_catalog_matches_folds(self):
        from scripts.build_measurement_catalog import build

        extended = reference_results()
        rows = extended["results"]
        self.assertEqual(len({r["result_id"] for r in rows}), 350)
        self.assertEqual(len({(r["source_id"], r["method_id"]) for r in rows}), 142)
        self.assertEqual(len({(r["source_id"], r["method_id"], r["task"]) for r in rows}), 275)
        self.assertEqual([r for r in rows if r["result_id"].startswith("R")], build())
        self.assertEqual(extended["metadata"]["task_counts"]["D"], 98)
        self.assertEqual(len(reference_results(task="D", source="S06", method="B03")["results"]), 4)
        original = json.loads(command("reference", "--archive-v1").stdout)
        self.assertEqual(original, reference_results(archive_v1=True))
        for paper, archived in zip(rows[:238], original["results"], strict=True):
            if archived["task"] == "A2":
                self.assertEqual(archived["primary_series"], "原方案")
                self.assertEqual(paper["result_id"], archived["result_id"])
                self.assertEqual(paper["primary_series"], "共同起点")
                self.assertEqual(paper["series"], {"共同起点": archived["series"]["共同起点"]})
            else:
                self.assertEqual(paper, archived)
        self.assertEqual(command("summary", "--archive-v1").stdout.split()[-2:], ["238", "967"])

    def test_population_cli_has_one_score_per_setting(self):
        paper = json.loads(command("reference", "--paper-task", "B").stdout)["results"]
        self.assertEqual(paper, json.loads(command("reference", "--task", "A2").stdout)["results"])
        self.assertEqual(len(paper), 24)
        self.assertEqual(len({(r["source_id"], r["method_id"]) for r in paper}), 24)
        for row in paper:
            self.assertEqual(list(row["series"]), ["共同起点"])
            self.assertEqual(row["primary_series"], "共同起点")
            self.assertNotIn("原评测", row["setting"])

    def test_conflicting_or_unknown_tasks_are_rejected(self):
        self.assertEqual(command("reference", "--task", "B", "--paper-task", "B").returncode, 2)
        result = command("score", "--paper-task", "Z", "--model", "example",
                         "--track", "controlled", "--predictions", "x", "--bundle", "y")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

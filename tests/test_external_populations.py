"""Integrity checks that need no private experimental matrices or GPU."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from scripts import external_populations as ep
from biowm.external_benchmark import support

ROOT = Path(__file__).resolve().parents[1]


class PopulationContract(unittest.TestCase):
    def test_coverage_and_recorded_references(self):
        records = json.loads((ROOT / "docs/population-validation.json").read_text())["folds"]
        self.assertEqual(len(records), 59)
        self.assertEqual({r["key"] for r in records}, set(ep.KEYS))
        with ep.PAIRS.open(encoding="utf-8-sig") as f:
            controls = {(r["key"], int(r["fold"])): float(r["control"])
                        for r in csv.DictReader(f) if r["method"] == "devo" and r["key"] in ep.KEYS}
        self.assertEqual(len(controls), len(records))
        for row in records:
            self.assertAlmostEqual(row["control"], controls.pop((row["key"], row["fold"])), places=7)
            self.assertAlmostEqual(row["control"], row["score"], places=7)
        self.assertFalse(controls)
        matrix = support()
        for row in matrix:
            self.assertEqual(set(row["archived_sources"]), set(row["external"]) | set(row["checkout"]))
        self.assertEqual(sum(len(r["archived_sources"]) for r in matrix), 43)
        self.assertEqual(sum(len(r["external"]) for r in matrix), 30)

    def test_input_export_and_submission_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            x = np.zeros((2, 3, 8, 2))
            spec = {"conditions": ["PBS", "A", "B"]}
            # Query PBS is visible. Neither query nor support responses can be exported.
            test = x.copy()
            test[:, 1:] = 99.
            donor = SimpleNamespace(data=lambda k: (spec, {}, lambda role: test if role == "test" else x, "digest"))
            data = ep.visible(SimpleNamespace(donors=donor), "E_O10", 1)
            self.assertFalse(any(np.any(v == 99) for v in data.values() if v.dtype.kind == "f"))
            np.savez(tmp/"fold-1.npz", **data)
            pred = tmp/"pred"
            ep.run(SimpleNamespace(command="baseline", inputs=tmp, output=pred))
            path = pred/"fold-1.npy"
            np.testing.assert_array_equal(ep.prediction(path, x, "E_O10"), x)
            for bad in (x[0], x.astype("i"), x + np.nan, x + 1):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    ep.prediction(path, x, "E_O10")


if __name__ == "__main__":
    unittest.main()

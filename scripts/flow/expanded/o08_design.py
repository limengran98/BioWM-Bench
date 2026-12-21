"""Freeze O08 leave-one-combination-out matrices in a new directory.

The archived three-fold benchmark is first rebuilt with its own prepare().
LOCO keeps all three measured wells of its target out of fitting. All six
permutations reuse these same rows and paired vehicles. A training vehicle
well can still be represented by other cells, never by an evaluation cell.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import permutations
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from biowm import o08_benchmark as b
from biowm.o02_benchmark import file_sha256 as sha


HERE = Path(__file__).resolve().parent
PAYLOAD = HERE.parents[2]/"persistent/biowm-share/payload"
ARCHIVE = PAYLOAD/"runs/O08/b-combinations-v1"
MANIFEST = PAYLOAD/"data/manifests/O08.json"
ROLES = ("query", "support-1", "support-2")
PERMUTATIONS = list(permutations(ROLES))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(test, message):
    if not test:
        raise ValueError(message)


def reproduce(work):
    """Keep the exact expression_data output of prepare, avoiding a second MTX parse."""
    original_reader = b.expression_data
    data = []

    def capture(files):
        result = original_reader(files)
        data.append(result)
        return result

    with patch.object(b, "expression_data", capture):
        b.prepare(MANIFEST, work)
    raw, = data
    archive_spec = ARCHIVE/"run-spec.json"
    spec = read(archive_spec)
    check(read(work/"run-spec.json") == spec, "Rebuilt O08 split, features or cell IDs differ from archive")
    check(spec["prepared_on_seed"] == b.SEED and spec["budget_levels_per_combination"] == [0, 1, 2],
          "Unexpected O08 protocol")
    verified = []
    for i in ("1", "2", "3"):
        ptr = read(ARCHIVE/f"dataset-fold-{i}.json")
        check(ptr["fold"] == i and ptr["input_spec_sha256"] == sha(archive_spec), "Invalid original receipt")
        matrices = ptr["matrix_sha256"]
        check(len(matrices) == 7 and set(matrices) == {p.name for p in work.glob(f"fold-{i}.*.npz")},
              "Unexpected original files")
        for name, digest in matrices.items():
            path = ARCHIVE/name
            check(sha(path) == digest, f"Archived file hash differs: {name}")
            with np.load(path, allow_pickle=False) as before, np.load(work/name, allow_pickle=False) as rebuilt:
                check(set(before) == set(rebuilt), name)
                for key in before:
                    x, y = before[key], rebuilt[key]
                    check(x.dtype == y.dtype and np.array_equal(x, y), f"Rebuild mismatch for {name}/{key}")
            verified.append(name)
    print("Original three folds reproduced, including all 21 matrices and frozen IDs.", flush=True)
    return raw, spec, verified


class Design:
    def __init__(self, data, spec):
        self.x, self.genes, cells, self.ids, self.valid, _ = data
        self.labels = np.array([b.arm(c) for c in cells])
        self.wells = np.array([c["Well"] for c in cells])
        self.by_id = {identifier: i for i, identifier in enumerate(self.ids)}
        check(len(self.by_id) == len(self.ids), "Duplicate raw cell ID")
        arm_wells = defaultdict(set)
        for label, well in zip(self.labels, self.wells, strict=True):
            arm_wells[label].add(well)
        self.arms = {label: sorted(group, key=b.well_order) for label, group in arm_wells.items()}
        self.vehicles = self.arms[b.CONTROL]
        self.combos = sorted(name for name in self.arms if "+" in name)
        self.original = spec["folds"]
        self.parents, self.by_well = {}, {}
        for i, fold in self.original.items():
            for name in fold["all_heldout_combinations"]:
                check(name not in self.parents, "Combination assigned to two original folds")
                self.parents[name] = int(i)
            fit = self.rows(fold["training_cell_ids"])
            self.by_well[int(i)] = {w: fit[self.wells[fit] == w] for w in fold["training_wells"]}
        check(len(self.combos) == 25 and sorted(self.parents) == self.combos, "Unexpected combination panel")

    def rows(self, ids):
        return np.asarray([self.by_id[c] for c in ids], dtype=np.int64)

    def evaluation(self, name, k, parent):
        """Reuse each archived pair where available, in its original role and order."""
        fold = self.original[str(parent)]
        seen = name in fold["scored_two_seen_combinations"]
        rng = np.random.default_rng([b.SEED, k, 1])
        panels = {}
        for j, role in enumerate(ROLES):
            pos = (parent-1+j) % 3
            well, vehicle = self.arms[name][pos], self.vehicles[pos]
            saved = fold["evaluation_points"][role]
            check(saved["control_well"] == vehicle, "Unexpected DMSO control position")
            if seen:
                candidate = self.rows(saved["cell_ids"])
                keep = self.labels[candidate] == name
                target = candidate[keep]
                controls = self.rows(saved["controls"])[keep]
            else:
                target = b.sample_well(well, self.wells, self.valid, b.MEASURE_PER_WELL, rng)
                pool = np.flatnonzero((self.wells == vehicle) & self.valid)
                controls = rng.choice(pool, len(target), replace=False)
            check(len(target) == len(controls) == min(b.MEASURE_PER_WELL,
                  np.count_nonzero((self.wells == well) & self.valid)), f"Wrong measured size in {well}")
            check(set(self.wells[target]) == {well} and set(self.wells[controls]) == {vehicle},
                  f"Unexpected assessment wells in {role}")
            panels[role] = (target, controls)
        union = np.concatenate([idx for pair in panels.values() for idx in pair])
        check(len(set(union)) == len(union) and self.valid[union].all(), "Duplicated or empty evaluation rows")
        return panels, union

    def training(self, name, k, parent, excluded):
        # Keep the original query vehicle well entirely held out. For the two
        # other vehicle wells exclude evaluation IDs from both sampling AND HVGs.
        held = set(self.arms[name]) | {self.vehicles[parent-1]}
        wells = sorted(set(self.wells) - held)
        allowed = np.isin(self.wells, wells) & self.valid
        allowed[excluded] = False
        eligible = np.flatnonzero(allowed)
        rng = np.random.default_rng([b.SEED, k, 2])
        chunks, removed, added = [], 0, 0
        for well in wells:
            # The next original fold trained on every newly returned treatment
            # well. Reuse those exact draws instead of taking a third sample.
            prior = self.by_well[parent] if well in self.by_well[parent] else self.by_well[parent % 3+1]
            original = prior[well]
            sample = original[allowed[original]]
            removed += len(original)-len(sample)
            if well in self.vehicles:
                pool = np.flatnonzero((self.wells == well) & allowed)
                count = min(len(pool), b.TRAIN_PER_WELL)-len(sample)
                fill = rng.choice(np.setdiff1d(pool, sample), count, replace=False)
                sample = np.sort(np.concatenate([sample, fill]))
                added += count
            else:
                check(np.array_equal(sample, original), "Treatment training draw changed")
            check(len(sample) > 0 and set(self.wells[sample]) == {well}, f"Invalid training well {well}")
            chunks.append(sample)
        fit = np.concatenate(chunks)
        check(len(wells) == 92 and len(set(fit)) == len(fit) and allowed[fit].all(), "Invalid training rows")
        check(name not in self.labels[eligible] and name not in self.labels[fit], "Target in training")
        check(not np.intersect1d(eligible, excluded).size and not np.intersect1d(fit, excluded).size,
              "Training or feature selection leaks evaluation cells")
        return wells, eligible, fit, removed, added

    def freeze(self, output, name, k):
        parent = self.parents[name]
        panels, excluded = self.evaluation(name, k, parent)
        wells, eligible, fit, removed, added = self.training(name, k, parent, excluded)
        seen = {drug for label in set(self.labels[fit]) for drug in label.split("+")} - {b.CONTROL}
        unseen = sorted(set(name.split("+")) - seen)
        count = 2-len(unseen)
        check(count in (1, 2) and count == self.original[str(parent)]["initially_seen_constituents"][name],
              f"Unexpected constituent availability for {name}")
        stratum = "two_seen" if count == 2 else "one_unseen"
        measured = self.x[eligible]
        mean = measured.mean(axis=0)
        variance = np.asarray(measured.power(2).mean(axis=0)-np.square(mean)).ravel()
        features = np.lexsort((self.genes, -variance))[:b.GENES]
        del measured
        check(len(features) == 256 and np.isfinite(variance).all(), "Invalid training variances")
        projected = self.x[:, features]
        def save(stage, **arrays):
            b.write_array(output/f"fold-{k}.{stage}.npz", **arrays)
        save("fit", expression=projected[fit].toarray(), conditions=self.labels[fit],
             wells=self.wells[fit], training_mean=np.asarray(mean).ravel()[features])
        points = {}
        for role, (target, controls) in panels.items():
            points[role] = dict(wells=[str(self.wells[target[0]])], control_well=str(self.wells[controls[0]]),
                                cell_ids=self.ids[target].tolist(), controls=self.ids[controls].tolist())
            save(role+"-inputs", conditions=self.labels[target], wells=self.wells[target],
                 controls=projected[controls].toarray())
            save(role+"-truth", expression=projected[target].toarray())
        for order in PERMUTATIONS:
            ids = [set(points[r]["cell_ids"] + points[r]["controls"]) for r in order]
            check(sum(map(len, ids)) == len(set.union(*ids)) == len(excluded), "Rotation changed the evaluation set")
        detail = dict(training_wells=wells, training_cell_ids=self.ids[fit].tolist(),
                      features=self.genes[features].tolist(), all_heldout_combinations=[name],
                      initially_seen_constituents={name: count}, scored_two_seen_combinations=[name] if count == 2 else [],
                      scored_one_unseen_combinations=[name] if count == 1 else [], scored_combinations=[name],
                      evaluation_points=points, original_fold=parent, combination=name, stratum=stratum,
                      unseen_constituents=unseen, excluded_evaluation_ids=self.ids[excluded].tolist(),
                      feature_pool_cells=len(eligible),
                      feature_pool_sha256=hashlib.sha256(eligible.astype("<i8").tobytes()).hexdigest())
        row = dict(fold=k, combination=name, original_fold=parent, stratum=stratum, seen_constituents=count,
                   unseen_constituents="+".join(unseen), training_wells=len(wells), training_cells=len(fit),
                   feature_pool_cells=len(eligible), dmso_ids_removed=removed, dmso_ids_replaced=added,
                   reused_archived_measurements=int(count == 2), measured_ids=len(excluded), fit_overlap=0,
                   feature_pool_overlap=0, verified_permutations=len(PERMUTATIONS))
        for role, pt in points.items():
            row[role+"_well"], row[role+"_dmso"], row[role+"_rows"] = pt["wells"][0], pt["control_well"], len(pt["cell_ids"])
        return detail, row


def run(output):
    output = output.resolve()
    check(not output.is_relative_to(PAYLOAD.resolve()), "Use a new output outside the frozen archive")
    check(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Output is not empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".o08-build-") as tmp:
        staging = Path(tmp)/"publish"
        staging.mkdir()
        raw, original, verified = reproduce(Path(tmp))
        panel = Design(raw, original)
        spec = dict(original, folds={}, design="leave_one_combination_out", role_permutations=PERMUTATIONS,
                    stratify_by="initially_seen_constituents", original_spec_sha256=sha(ARCHIVE/"run-spec.json"),
                    feature_fit="All nonempty training-well cells excluding every evaluation cell, before per-well caps",
                    sampling="Reuse original per-well training cells, then cyclic next fold for returned wells. "
                             "Replace excluded vehicle cells within well up to cap. Preserve all available original "
                             "target and control pairs. Extra measurements and vehicle refill use [seed, fold, 1/2].")
        rows = []
        for k, name in enumerate(panel.combos, 1):
            detail, row = panel.freeze(staging, name, k)
            spec["folds"][str(k)] = detail
            rows.append(row)
            print("LOCO", k, name, row["stratum"], row["training_cells"], flush=True)
        strata = Counter(r["stratum"] for r in rows)
        check(strata == {"two_seen": 20, "one_unseen": 5}, "Unexpected panel strata")
        b.write_json(staging/"run-spec.json", spec, freeze=True)
        digest = sha(staging/"run-spec.json")
        for k in spec["folds"]:
            matrices = {p.name: sha(p) for p in sorted(staging.glob(f"fold-{k}.*.npz"))}
            check(len(matrices) == 7, "Incomplete matrix set")
            b.write_json(staging/f"dataset-fold-{k}.json", dict(acquisition_manifest=str(MANIFEST.resolve()),
                         fold=k, input_spec_sha256=digest, matrix_sha256=matrices), freeze=True)
        with (staging/"design.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        b.write_json(staging/"audit.json", dict(original_alignment="PASS", verified_original_matrices=verified,
                     original_spec_sha256=spec["original_spec_sha256"], input_spec_sha256=digest,
                     script_sha256=sha(Path(__file__)), prepare_sha256=sha(Path(b.__file__)), numpy=np.__version__,
                     folds=len(rows), strata=dict(strata), permutations_per_fold=len(PERMUTATIONS),
                     all_evaluation_ids_excluded_from_fit_and_features=True,
                     treatment_names="Exact source labels, including PCI-34501 and PCI-34051.",
                     estimand="Report two_seen and one_unseen separately. Six orders reuse the same three wells."))
        staging.rename(output)
    print("Frozen", output, dict(strata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"o08_loco")
    run(parser.parse_args().output)

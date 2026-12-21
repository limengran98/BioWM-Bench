"""Score external distributions, protein predictions, selection orders and timings."""
from collections import defaultdict
from hashlib import sha256 as digest
from random import Random
from statistics import mean, stdev

import numpy as np

from .external_benchmark import load_arrays, new_directory, require_same_ids, sha256
from .metrics import budget_auc


def energy(truth, prediction):
    """Empirical energy V-statistic, including diagonal distances."""
    def distance(x, y):
        delta = x[:, None, :] - y[None, :, :]
        return float(np.sqrt(np.einsum("ijk,ijk->ij", delta, delta)).mean())

    x, y = truth.astype(float), prediction.astype(float)
    value = 2 * distance(x, y) - distance(x, x) - distance(y, y)
    if not np.isfinite(value):
        raise ValueError("Prediction outside the supported numeric range")
    return max(0., value)


def panel_energy(truth, points):
    return mean(energy(x, y) for x, y in zip(truth, points, strict=True))


def population_score(data, labels, points):
    by_well, by_day = defaultdict(list), defaultdict(list)
    targets = np.split(labels["future"], np.cumsum(labels["size"])[:-1])
    for well, future, sample in zip(data["well"], targets, points, strict=True):
        by_well[well].append(energy(future, sample))
    for well, values in by_well.items():
        by_day[well.split("_")[0]].append(mean(values))
    return mean(mean(values) for values in by_day.values())


def protein_score(data, labels, points):
    errors = np.abs(points - labels["target"]) / data["scale"]
    scores = []
    for column in errors.T:
        observed = np.isfinite(column)
        wells = data["well"][observed]
        count = np.bincount(wells)
        total = np.bincount(wells, weights=column[observed])
        scores.append(float(np.mean(total[count > 0] / count[count > 0])))
    return mean(scores)


def timing_choice(train, inputs):
    """Select one frame per channel using equal training-unit weights."""
    result = np.zeros(len(inputs["id"]), dtype=int)
    for channel in np.unique(inputs["channel"]):
        selected = (train["channel"] == channel) & (train["peaks"] > 0)
        _, unit = np.unique(train["unit"][selected], return_inverse=True)
        n = train["peaks"][selected]
        weight = 1 / np.bincount(unit, weights=n)[unit]
        rates = weight @ train["hits"][selected]
        result[inputs["channel"] == channel] = 1 + np.argmax(rates >= rates.max() - 1e-10)
    return result


def timing_score(data, labels, frame):
    hits = labels["hits"][np.arange(len(frame)), frame - 1]
    totals = defaultdict(lambda: [0, 0])
    for channel, strain, unit, h, n in zip(data["channel"], data["strain"], data["unit"],
                                             hits, labels["peaks"], strict=True):
        row = totals[channel, strain, unit]
        row[0] += int(h)
        row[1] += int(n)
    strains, channels = defaultdict(list), defaultdict(list)
    for (channel, strain, unit), (h, n) in totals.items():
        if n:
            strains[channel, strain].append(h / n)
    for (channel, strain), rates in strains.items():
        channels[channel].append(mean(rates))
    return mean(mean(rates) for rates in channels.values())


def plate_order(fold, ids, coverage=False):
    """Reproduce the original random sequence, optionally taking first visits first."""
    seed = digest(f"fixed_measured_replay_learning_v1/plate{fold}".encode()).digest()
    order = [(i, j) for i in range(len(ids)) for j in (0, 1)]
    Random(int.from_bytes(seed, "big")).shuffle(order)
    ranks = np.zeros((len(ids), 2), dtype=int)
    for i, j in order:
        if coverage and ranks[i].any():
            continue
        ranks[i, j] = np.count_nonzero(ranks) + 1
        if ranks[i, j] == 16:
            break
    return ranks


def selection_curve(inputs, labels, ranks):
    """One fixed vehicle predictor and one update rule for both measurement orders."""
    curve = []
    for budget in (0, 4, 8, 16):
        points = inputs["controls"].copy()
        for i, row in enumerate(ranks):
            updates = []
            for j in np.flatnonzero((row > 0) & (row <= budget)):
                key = f"feedback_{j + 1}"
                updates.append((labels[key][i] - labels[key + "_controls"][i]).mean(0))
            if updates:
                points[i] += np.mean(updates, 0)
        curve.append(panel_energy(labels["query"], points))
    return curve


def baseline(task, fold, inputs, read):
    if task == "B":
        return {"population": inputs["initial"]}
    if task == "C":
        return {"protein": np.broadcast_to(inputs["center"], (len(inputs["id"]), len(inputs["center"])))}
    if task == "E":
        support = read("reveal-1")
        shift = (support["support"] - support["controls"]).mean(1, keepdims=True)
        return {"query_0": inputs["controls"], "query_1": inputs["controls"] + shift}
    if task == "F":
        return {f"{name}_{step}": inputs[key] for step in range(3)
                for name, key in (("query", "controls"), ("retention", "retention_controls"))}
    if task == "G":
        return {"rank": plate_order(fold, inputs["id"])}
    if task == "H":
        return {"frame": timing_choice(read("train"), inputs)}
    raise ValueError(f"Unsupported task {task}")


def score(task, data, labels, values):
    if task == "B":
        return population_score(data, labels, values["population"]), {}
    if task == "C":
        return protein_score(data, labels, values["protein"]), {}
    if task == "H":
        return timing_score(data, labels, values["frame"]), {}
    if task == "G":
        curve = selection_curve(data, labels, values["rank"])
        return curve[-1], {"budgets": [0, 4, 8, 16], "query_energy": curve}
    steps = [0, 1, 2] if task == "F" else [0, 1]
    query = [panel_energy(labels["query"], values[f"query_{b}"]) for b in steps]
    details = {"budgets": steps, "query_energy": query}
    if task == "F":
        details["retention_energy"] = [panel_energy(labels["retention"], values[f"retention_{b}"]) for b in steps]
    return budget_auc(list(zip(steps, query)), max_budget=steps[-1]), details


def read_submission(path, ids, expected, horizon=None):
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(expected) + 1 or set(data.files) != {"id", *expected}:
            raise ValueError(f"{path.name}: expected id and {', '.join(expected)}")
        keys = data["id"]
        if keys.shape != ids.shape or keys.dtype.kind not in "iu":
            raise ValueError(f"{path.name}: expected one integer ID per input")
        order = np.argsort(keys)
        if not np.array_equal(keys[order], ids):
            raise ValueError(f"{path.name}: include each frozen ID exactly once")
        output = {}
        for name, template in expected.items():
            points = data[name]
            integer = name in ("frame", "rank")
            if (points.shape != template.shape or points.dtype.kind not in ("iu" if integer else "iuf")
                    or not np.isfinite(points).all()):
                raise ValueError(f"{path.name}: invalid {name}, expected finite {template.shape} values")
            if name == "frame" and ((points < 1).any() or (points > horizon).any()):
                raise ValueError(f"{path.name}: frame must be an integer in 1..{horizon}")
            if name == "rank" and not np.array_equal(np.sort(points[points != 0]), np.arange(1, 17)):
                raise ValueError(f"{path.name}: give ranks 1..16 exactly once and zero for unused slots")
            if not integer and np.max(np.abs(points.astype(float))) > 1e100:
                raise ValueError(f"{path.name}: prediction outside the supported numeric range")
            output[name] = points[order].astype(np.int64 if integer else np.float64)
    return output


def write_panel_baseline(bundle, manifest, output):
    spec = manifest["release"]
    with new_directory(output) as staging:
        for fold in spec["folds"]:
            def read(view):
                return load_arrays(bundle, manifest, fold, view)
            inputs = read("inputs")
            values = baseline(spec["paper_task"], fold, inputs, read)
            np.savez_compressed(staging / f"fold-{fold}.npz", id=inputs["id"], **values)


def evaluate_panel(bundle, manifest, predictions, model, track, external_data):
    spec = manifest["release"]
    task = spec["paper_task"]
    folds, hashes = [], {}
    for fold, proof in spec["folds"].items():
        def read(view):
            return load_arrays(bundle, manifest, fold, view)
        # Verify the entire visible protocol, including training and feedback files
        # which are unnecessary for a frozen reference such as the vehicle control.
        for view in {"B": ("train",), "C": ("train",), "F": ("reveal-1", "reveal-2")}.get(task, ()):
            name = f"fold-{fold}/{view}.npz"
            if sha256(bundle / name) != manifest["files"][name]:
                raise ValueError(f"bundle checksum mismatch: {name}")
        inputs, labels = read("inputs"), read("labels")
        require_same_ids(labels["id"], inputs["id"])
        template = baseline(task, fold, inputs, read)
        path = predictions / f"fold-{fold}.npz"
        values = read_submission(path, inputs["id"], template, labels["hits"].shape[1] if task == "H" else None)
        hashes[fold] = sha256(path)
        ref, _ = score(task, inputs, labels, template)
        if abs(ref - proof["reference"]) > 1e-8:
            raise ValueError(f"fold {fold}: reference differs from the frozen report ({ref})")
        result, details = score(task, inputs, labels, values)
        advantage = result - ref if task == "H" else ref - result
        folds.append(dict(fold=int(fold), examples=len(inputs["id"]), model=result, reference=ref,
                          advantage=advantage, **details))
    summary = {}
    for key in ("model", "reference", "advantage"):
        series = [row[key] for row in folds]
        summary[key] = {"mean": mean(series), "sample_sd": stdev(series)}
    return dict(release_id=spec["release_id"], task=spec["task"], paper_task=task, source_id=spec["source_id"],
                model=model, track=track, external_data=external_data, metric=spec["metric"],
                higher_is_better=task == "H", reference=spec["reference"], scored_folds=len(folds),
                bundle_manifest_sha256=sha256(bundle / "manifest.json"), predictions_sha256=hashes,
                folds=folds, summary=summary)

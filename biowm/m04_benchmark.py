"""Freeze M04 unpaired fluorescence populations on the measured well clocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import lru_cache
import hashlib
from pathlib import Path
import struct
import zipimport

import numpy as np
import pandas as pd

from .bergen_benchmark import write_json
from .evidence import read_document
from .interfaces import (DataCard, ObservationBlock, ObservedTarget, SourceCounts, SourceFile,
                         SplitMember, TaskCard, build_prediction_request, validate_splits)
from .o02_benchmark import file_sha256, write_array


SOURCE = "M04"
ORIGIN = "doi:10.17632/gfjz9zktjw.1"
VERSION = "Mendeley-gfjz9zktjw-v1"
CONVERSION = "m04-a2-well-clock-v1"
VARIANT = "unpaired_fluorescence_well_clock"
LICENSE = "Mendeley public release"
COHORT = ("yMM1604", "pMM0847", "pHXK1")
COHORT_KEYS = ("strain", "plasmid", "reporter")
MEASUREMENT = "nuclear_fluorescence"
FEATURES = ("iRFP_nuclear_mean", "mScarlet_nuclear_mean", "mCitrine_nuclear_mean")
FIT_FRAMES = (1, 5, 9, 13, 17, 21, 25)
QUERY_FRAMES = (37, 49)
MIN_POPULATION = 32
READER_SHA256 = "cf57c100b45968d411e51cfcaa2427061c5ddeb9b8e4c00f0ff46c2d96586e7f"


@lru_cache(maxsize=1)
def matlab_reader(wheel):
    if file_sha256(wheel) != READER_SHA256:
        raise ValueError("Use the verified prfmodel 0.2.0 wheel")
    # Load just the MAT container reader. The archived tables use MCOS v3 object references.
    importer = zipimport.zipimporter(f"{wheel}/prfmodel/examples")
    reader = {}
    exec(importer.get_code("_matlab"), reader)
    return reader


def read_columns(raw, wheel, wanted):
    reader = matlab_reader(wheel)
    reader["_validate_header"](raw, "M04 source table")
    offset = struct.unpack_from("<Q", raw, 116)[0]
    cells = reader["_read_subsystem_cells"](raw, offset)
    metadata = np.asarray(cells[0]).tobytes()
    header = np.frombuffer(metadata[:40], "<u4")
    if header[0] != 3:
        raise ValueError("Expected the M04 MCOS v3 release")

    def region(index):
        return np.frombuffer(metadata[header[index]:header[index + 1]], "<u4")

    names = reader["_read_property_names"](metadata, int(header[2]), int(header[1]))
    classes = region(2).reshape(-1, 4)
    objects = region(4).reshape(-1, 6)
    # In MCOS v3, references index the serialized object table and use both property segments.
    nested = reader["_read_property_blocks"](region(3), names) if header[3] < header[4] else [{}]
    saved = reader["_read_property_blocks"](region(5), names)

    def object_class(index):
        return names[classes[objects[index, 0], 1] - 1]

    def properties(index):
        row = objects[index]
        return {name: reader["_resolve"](value, cells, names)
                for name, value in (nested[row[3]] | saved[row[4]]).items()}

    index = reader["_read_table_object_ids"](raw, offset)["data"]
    if object_class(index) != "table":
        raise ValueError("Application data is not a MATLAB table")
    table = properties(index)
    rows = int(table["nrows"])
    fields = dict(zip(map(str, np.ravel(table["varnames"])), np.ravel(table["data"]), strict=True))

    def decode(value):
        value = np.asarray(value).ravel()
        if value.dtype != np.uint32 or value.shape != (6,) or value[0] != 0xDD000000:
            if len(value) != rows:
                raise ValueError("Inconsistent numeric table column length")
            return value
        _, dimensions, length, width, index, class_id = map(int, value)
        if (dimensions, length, width) != (2, 1, 1) or objects[index, 0] != class_id:
            raise ValueError("Inconsistent MCOS column reference")
        saved = properties(index)
        kind = object_class(index)
        if kind == "categorical":
            categories = np.asarray(saved["categoryNames"]).ravel()
            codes = np.asarray(saved["codes"]).ravel().astype(np.int64)
            if len(codes) != rows or np.any(codes > len(categories)):
                raise ValueError("Inconsistent categorical data")
            return pd.Categorical.from_codes(codes - 1, categories)
        if kind == "string":
            packed = np.asarray(saved["any"], dtype="<u8").ravel()
            if int(packed[2]) != rows or rows + 4 > len(packed):
                raise ValueError("Inconsistent packed string data")
            ends = 2 * np.cumsum(packed[4:4 + rows])
            encoded = packed[4 + rows:].tobytes()
            if int(ends[-1]) > len(encoded):
                raise ValueError("Inconsistent packed string lengths")
            intervals = zip(np.r_[np.uint64(0), ends[:-1]], ends)
            return pd.Categorical([encoded[int(a):int(b)].decode("utf-16-le") for a, b in intervals])
        raise ValueError(f"Unsupported M04 column class {kind}")

    return pd.DataFrame({name: decode(fields[name]) for name in wanted})


def read_file(job):
    path, record, wheel = job
    raw = path.read_bytes()
    if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"{path.name} differs from its verified acquisition receipt")
    index = ("experiment", "well", "position")
    table = read_columns(raw, wheel, (*COHORT_KEYS, *index, "sourceFile", "ID", "frame", "time", "drop_frame", *FEATURES))
    matching = (table[list(COHORT_KEYS)] == list(COHORT)).all(axis=1)
    selected = table[matching]
    expected_exp = "_".join(path.stem.split("_")[:2])
    populations = []
    for (experiment, well, position), field in selected.groupby(list(index), observed=True, sort=True):
        if (experiment != expected_exp or field["sourceFile"].nunique() != 1
                or not str(field["sourceFile"].iloc[0]).startswith(f"{experiment}_well{well}_")
                or field["ID"].duplicated().any()):
            raise ValueError(f"Inconsistent M04 identity in {experiment}/{well}/{position}")
        snapshots = {}
        for frame in (*FIT_FRAMES, *QUERY_FRAMES):
            measured = field[field["frame"] == frame]
            if measured.empty:
                continue
            raw_values = measured[list(FEATURES)].to_numpy(dtype=np.float32)
            clock = measured["time"].to_numpy()
            drop = measured["drop_frame"].to_numpy()
            if not np.isfinite(clock).all() or np.any(clock != clock[0]) or not np.isin(drop, (0, 1)).all():
                raise ValueError(f"Inconsistent measurement clock or QC in {experiment}/{well}/{frame}")
            keep = (drop == 0) & np.isfinite(raw_values).all(axis=1)
            snapshots[frame] = (float(clock[0]), raw_values[keep], len(measured), int((drop != 0).sum()))
        clocks = [row[0] for row in snapshots.values()]
        if np.any(np.diff(clocks) <= 0):
            raise ValueError(f"Non-increasing clock in {experiment}/{well}/{position}")
        populations.append((f"{experiment}/{well}/{int(position)}", snapshots))
    return len(table), populations


def archive_files(manifest):
    source = read_document(manifest)
    if (source["source_id"], source["acquisition_status"], len(source["files"])) != (SOURCE, "acquired", 79):
        raise ValueError("M04 requires all 79 published source tables")
    files = {record["file"]: record for record in source["files"]}
    if len(files) != 79 or any(Path(name).name != name or not name.endswith(".mat") for name in files):
        raise ValueError("Unexpected source table membership")
    base = manifest.parent.parent / "raw" / SOURCE
    return [(base / name, entry) for name, entry in sorted(files.items())]


def freeze(manifest, wheel, output, workers):
    files = archive_files(manifest)
    visible, truth, wells = {}, {}, {}
    rows = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, records in pool.map(read_file, ((path, entry, wheel) for path, entry in files)):
            rows += count
            for well, snapshots in records:
                if well in wells:
                    raise ValueError(f"Duplicate archived well {well}")
                well_spec = {"date": well.split("_", 1)[0], "frames": {}}
                for frame, (minute, sample, total, dropped) in snapshots.items():
                    key = f"{well}/{frame}"
                    well_spec["frames"][str(frame)] = {"minute": minute, "key": key, "rows": total,
                                                       "qc_excluded": dropped, "valid": len(sample)}
                    (visible if frame in FIT_FRAMES else truth)[key] = sample
                wells[well] = well_spec
    dates = sorted({well["date"] for well in wells.values()})
    if len(dates) != 31 or len(wells) != 200 or rows != 27555759:
        raise ValueError("M04 coverage differs from the independently audited archive")
    folds = {}
    for i in range(2):
        query_days = dates[i::2]
        members = [SplitMember(name, "test" if info["date"] in query_days else "train", {"date": info["date"]})
                   for name, info in sorted(wells.items())]
        validate_splits(members, ("date",))
        folds[str(i + 1)] = {member.id: member.partition for member in members}
    write_array(output / "visible.npz", **visible)
    write_array(output / "truth.npz", **truth)
    write_json(output / "run-spec.json", {"source": SOURCE, "task": "A2", "version": VERSION,
               "conversion": CONVERSION, "variant": VARIANT, "track": "controlled",
               "archives": {path.name: entry["sha256"] for path, entry in files}, "reader_sha256": READER_SHA256,
               "wells": wells, "full_release_rows": rows, "features": FEATURES, "clock": "measured minute",
               "cohort": dict(zip(COHORT_KEYS, COHORT)), "training_frames": FIT_FRAMES, "target_frames": QUERY_FRAMES,
               "scoring": "energy distance in training-standardized fluorescence; query within well, wells within acquisition day",
               "input": "only the first measured frame; no intervention labels or future measurements",
               "selection": "common cohort on all acquisition dates; at least 32 finite unflagged rows per used frame",
               "folds": folds,
               "arrays": {name: file_sha256(output / name) for name in ("visible.npz", "truth.npz")}}, freeze=True)
    write_json(output / "dataset.json", {"acquisition_manifest": str(manifest.resolve()),
               "run_spec_sha256": file_sha256(output / "run-spec.json")}, freeze=True)
    print(f"{SOURCE} froze {len(wells)} wells over {len(dates)} days from {len(files)} verified MAT tables", flush=True)


def frame_key(spec, well, frame):
    return spec["wells"][well]["frames"].get(str(frame))


def case_metadata(spec, fold, partition):
    members = spec["folds"][str(fold)]
    for well, role in members.items():
        if role != partition:
            continue
        origin = frame_key(spec, well, FIT_FRAMES[0])
        if origin is None or origin["valid"] < MIN_POPULATION:
            continue
        frames = FIT_FRAMES[1:] if partition == "train" else QUERY_FRAMES
        for frame in frames:
            target = frame_key(spec, well, frame)
            if target is not None and target["valid"] >= MIN_POPULATION:
                yield well, origin, target


@lru_cache(maxsize=4)
def checked_preparation(manifest):
    descriptor = read_document(manifest)
    spec_path = manifest.parent / "run-spec.json"
    if file_sha256(spec_path) != descriptor["run_spec_sha256"]:
        raise ValueError("The frozen M04 protocol changed")
    spec = read_document(spec_path)
    files = archive_files(Path(descriptor["acquisition_manifest"]))
    hashes = {path.name: entry["sha256"] for path, entry in files}
    if (spec["source"], spec["variant"], spec["archives"]) != (SOURCE, VARIANT, hashes):
        raise ValueError("Prepared snapshots differ from the verified source")
    if any(file_sha256(manifest.parent / name) != expected for name, expected in spec["arrays"].items()):
        raise ValueError("The prepared M04 population matrices changed")
    return spec, files


class M04Adapter:
    def data_card(self, manifest):
        spec, files = checked_preparation(manifest)
        source_files = tuple(SourceFile(entry["upstream_url"], path, entry["sha256"], "published microscope table")
                             for path, entry in files)
        dates = {row["date"] for row in spec["wells"].values()}
        windows = sum(1 for fold in spec["folds"] for _ in case_metadata(spec, fold, "test"))
        return DataCard(SOURCE, ORIGIN, VERSION, CONVERSION, LICENSE, source_files,
                        SourceCounts(independent_experiments=len(dates), samples=len(spec["wells"]),
                                     prediction_windows=windows, task_instances=1),
                        "Saccharomyces cerevisiae", {name: "published fluorescence intensity" for name in FEATURES},
                        "min", ("date", "well"), "Unpaired detections at measured frames.",
                        "No actions exposed in this population task.", "Actual microscopy time in each well.",
                        "Repeated reporter background identified in the source fields.",
                        "Published drop flags and nonfinite detections are excluded per frame.", ("A2",), manifest)

    def task_card(self, manifest, task, variant):
        if (task, variant) != ("A2", VARIANT):
            raise KeyError((task, variant))
        checked_preparation(manifest)
        return TaskCard(task, variant, CONVERSION, "population", "held_out_time_and_acquisition_date",
                        "energy_distance", {"grouping": "acquisition date / well / measured future frame"},
                        (MEASUREMENT,), (), (), FEATURES, "min", (), (0.0,), {})

    def examples(self, manifest, task, variant, partition, *, fold=1):
        self.task_card(manifest, task, variant)
        if partition not in {"train", "test"}:
            raise ValueError("Use a train or test partition")
        spec, _ = checked_preparation(manifest)
        label_file = "visible.npz" if partition == "train" else "truth.npz"
        with np.load(manifest.parent / "visible.npz", allow_pickle=False) as visible, np.load(
                 manifest.parent / label_file, allow_pickle=False) as labels:
            for well, origin, target in case_metadata(spec, fold, partition):
                start = float(origin["minute"])
                future = (float(target["minute"]),)
                identity = target["key"]
                observation = ObservationBlock(MEASUREMENT, start, start, visible[origin["key"]], FEATURES)
                request = build_prediction_request(identity, "population", start, future, (observation,), (), {},
                                                   observation_channels=(MEASUREMENT,), action_channels=(),
                                                   context_keys=(), target_features=FEATURES)
                yield request, ObservedTarget(identity, well, "population", future, FEATURES, (labels[identity],))


def adapter():
    return M04Adapter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reader-wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(args.manifest, args.reader_wheel, args.output, args.workers)


if __name__ == "__main__":
    main()

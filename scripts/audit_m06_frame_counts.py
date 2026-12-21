"""Check the M06 published frame counts, recording clock, and next-frame columns."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import md5, sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile


ARCHIVE_MD5 = "428b992dd780c0b824e43b21d362c2cb"
KEY = ("Experiment", "Position", "Frame")
CURRENT = ("Total.Cells", "N.Cells.In", "N.Cells.Out")
CLOCK = ("Time.Absolute", "Time.Relative")
TRACKED_INSIDE = "N.Cells.Tracked.In"
NEXT_FRAME = ("N.Cells.Tracked.In.t+1", "N.Cells.Tracked.In.t.1")
CADENCE_SECONDS = 360


def audit(path):
    archive_digest = md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    if archive_digest != ARCHIVE_MD5:
        raise ValueError("M06 data archive differs from the Zenodo v1 release")

    source_tables = {}
    observations = {}
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not (name.startswith("Data/Data.") and name.endswith(".txt")):
                continue
            data = archive.read(name)
            rows = csv.DictReader(StringIO(data.decode("utf-8-sig")), delimiter="\t")
            if not set((*KEY, *CURRENT, *CLOCK)).issubset(rows.fieldnames):
                continue
            future_columns = set(NEXT_FRAME).intersection(rows.fieldnames)
            if TRACKED_INSIDE not in rows.fieldnames or len(future_columns) != 1:
                raise ValueError(f"Expected one next-frame count column in {name}")
            future_column, = future_columns
            table_keys = set()
            blank_keys = 0
            for row in rows:
                ids = [row[column] for column in KEY]
                if ids == ["", "", ""]:
                    blank_keys += 1
                    continue
                key = tuple(int(value) for value in ids)
                if key in table_keys:
                    raise ValueError(f"Repeated experiment, position and frame in {name}: {key}")
                table_keys.add(key)
                total, inside, outside = (int(row[column]) for column in CURRENT)
                if min(total, inside, outside) < 0 or inside + outside != total:
                    raise ValueError(f"Inconsistent cell counts in {name}: {key}")
                time = tuple(int(row[column]) for column in CLOCK)
                tracked = tuple(None if row[column] in {"", "NA"} else int(row[column])
                                for column in (TRACKED_INSIDE, future_column))
                record = (*time, total, inside, outside, *tracked)
                if observations.setdefault(key, record) != record:
                    raise ValueError(f"Published tables disagree on the same frame: {key} in {name}")
            source_tables[name] = {"sha256": sha256(data).hexdigest(), "keyed_rows": len(table_keys),
                                   "blank_key_rows": blank_keys, "next_frame_column": future_column}

    fields = defaultdict(list)
    for (experiment, position, frame), record in sorted(observations.items()):
        fields[experiment, position].append((frame, *record))
    experiments = {}
    all_intervals = Counter()
    comparisons = Counter()
    for (experiment, position), series in fields.items():
        summary = experiments.setdefault(experiment, {"positions": [], "frames": 0, "positions_with_pre_switch_time": 0})
        summary["positions"].append(position)
        summary["frames"] += len(series)
        summary["positions_with_pre_switch_time"] += int(series[0][2] < 0)
        for earlier, later in zip(series, series[1:]):
            frame_step, elapsed, relative_elapsed = (later[i] - earlier[i] for i in range(3))
            if elapsed <= 0 or elapsed != relative_elapsed:
                raise ValueError(f"Inconsistent recording clock: {experiment}, {position}, {earlier[0]}")
            all_intervals[elapsed] += 1
            if frame_step == 1 and elapsed != CADENCE_SECONDS:
                comparisons["frame_step_one_with_non_nominal_clock"] += 1
            future_tracked_inside, current_tracked_inside = earlier[-1], later[-2]
            if frame_step == 1 and future_tracked_inside is not None and current_tracked_inside is not None:
                comparisons["next_frame_count_pairs"] += 1
                comparisons["equal_next_frame_count_pairs"] += int(future_tracked_inside == current_tracked_inside)
                comparisons["pairs_with_non_nominal_clock"] += int(elapsed != CADENCE_SECONDS)

    return {
        "source": "M06",
        "release": "https://zenodo.org/records/10471016",
        "paper": "https://elifesciences.org/articles/88750v1",
        "archive_md5": archive_digest,
        "source_tables": source_tables,
        "key": list(KEY),
        "keyed_export_rows": sum(row["keyed_rows"] for row in source_tables.values()),
        "blank_key_rows": sum(row["blank_key_rows"] for row in source_tables.values()),
        "unique_frames": len(observations),
        "experiment_position_pairs": len(fields),
        "experiment_count": len(experiments),
        "experiments": experiments,
        "nominal_cadence_seconds": CADENCE_SECONDS,
        "observed_intervals_by_seconds": dict(sorted(all_intervals.items())),
        "comparisons": dict(comparisons),
        "current_frame_counts": list(CURRENT),
        "requires_next_observed_frame": [*NEXT_FRAME, "N.Cells.New", "Growth.Rate.t"],
        "analysis_script_lines": {"current_frame_counts": [242, 254], "next_frame_growth": [285, 369]},
        "scope": "Field-level counts only. Use the experimental run as the outer group and positions as technical replicates.",
        "benchmark_status": "Same-cell tasks require tracking identities. A2 requires measured per-cell samples or distributions.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official M06 Supplementary.File.2.zip")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2))


if __name__ == "__main__":
    main()

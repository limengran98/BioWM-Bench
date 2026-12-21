"""Compare the 2019 and 2022 S14 calcium-imaging tables and trace-to-movie keys."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import struct

import numpy as np


ORIGINAL = "f862a0afaf18847d9427aa71345bb8e7e9cd148c54812017136f870b393a5ae1"
FOLLOWUP = "e5cbd926df2fcb20198e3294f1c995c8b1a224198c03767e0e50c8c837a96f61"
READER = "517308ccdbec62201eb72ff49b0eb77e64502ae9d52c7b6602aabae1930133bd"
READER_URL = ("https://raw.githubusercontent.com/popylar-org/prfmodel/"
              "26ee836dda6171ee50c3e2308760c478679ace5f/src/prfmodel/examples/_matlab.py")
CLOCKS = ("stim_start_frames", "stim_stop_frames")


def pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return data


def largest_tables(data, reader, selections):
    reader._validate_header(data, "published calcium-imaging table")
    position, = struct.unpack("<Q", data[reader._SUBSYSTEM_OFFSET])
    cells = reader._read_subsystem_cells(data, position)
    metadata = np.asarray(cells[0]).ravel().tobytes()
    header = np.frombuffer(metadata[:reader._METADATA_STRING_START], dtype="<u4")
    names = reader._read_property_names(metadata, int(header[2]), int(header[1]))
    required = set(reader._REQUIRED_PROPERTIES)
    candidates = []
    for properties in reader._read_object_properties(cells).values():
        if not required <= properties.keys():
            continue
        lookup = {key: reader._resolve(properties[key], cells, names) for key in required}
        columns = [str(reader._to_scalar(value)) for value in np.asarray(lookup["varnames"]).ravel()]
        nrows = int(np.asarray(lookup["nrows"]).item())
        candidates.append((nrows, dict(zip(columns, np.asarray(lookup["data"]).ravel(), strict=True))))
    results = []
    for selection in selections:
        choices = [(size, table) for size, table in candidates if set(selection) <= table.keys()]
        most_rows = max(size for size, _ in choices)
        table, = (found for size, found in choices if size == most_rows)
        entries = []
        for name in selection:
            values = np.asarray(table[name])
            if values.shape[0] != most_rows:
                raise ValueError(f"Unexpected row dimension for published field {name}")
            rows = values.reshape(most_rows, -1)
            entries.append([reader._to_scalar(item) for item in (rows[:, 0] if rows.shape[1] == 1 else rows)])
        results.append((list(table), [dict(zip(selection, row, strict=True)) for row in zip(*entries, strict=True)]))
    return results


def date_key(value):
    timestamp = str(int(value))
    if len(timestamp) == 6:
        timestamp = "20" + timestamp
    return datetime.strptime(timestamp, "%Y%m%d").date().isoformat()


def group(row):
    return date_key(row["date"]), int(row["FOV_id"])


def clock_signature(row):
    clocks = []
    for key in CLOCKS:
        value = row[key]
        if isinstance(value, str):
            value = [float(part) for part in re.split(r"[,;\s]+", value.strip().strip("[]")) if part]
        frames = np.asarray(value if value is not None else (), dtype=np.float64).ravel()
        clocks.append(tuple(frames[np.isfinite(frames)]))
    return tuple(clocks)


def audit(original, followup, decoder):
    pinned(decoder, READER)
    module = spec_from_file_location("verified_matlab_table_reader", decoder)
    reader = module_from_spec(module)
    module.loader.exec_module(reader)
    _, original_rows = largest_tables(pinned(original, ORIGINAL), reader, (("date", "neuron_id", "movie_1_data"),))[0]
    trace_fields = ("date", "FOV_id", "mouse_id", "neuron_id", "trace", *CLOCKS)
    movie_fields = ("date", "FOV_id", "movie_name", "preprocessed", *CLOCKS)
    (trace_columns, traces), (movie_columns, movies) = largest_tables(pinned(followup, FOLLOWUP), reader,
                                                                          (trace_fields, movie_fields))
    movie_groups = defaultdict(list)
    for row in movies:
        movie_groups[group(row)].append(clock_signature(row))
    grouped_traces = defaultdict(list)
    matches, date_fov_matches, finite_lengths = Counter(), Counter(), []
    clock_missing = 0
    for row in traces:
        by_field = movie_groups.get(group(row), [])
        date_fov_matches[len(by_field)] += 1
        grouped_traces[date_key(row["date"])].append(row)
        clock = clock_signature(row)
        if all(clock):
            matches[sum(clock == entry for entry in by_field)] += 1
        else:
            clock_missing += 1
        valid = np.flatnonzero(np.isfinite(row["trace"]))
        if not len(valid) or len(valid) != valid[-1] - valid[0] + 1:
            raise ValueError("Expected a single contiguous observed sequence per S14 follow-up trace")
        finite_lengths.append(len(valid))
    initial_dates = Counter(date_key(row["date"]) for row in original_rows)
    return {"source": "S14", "task": "A1", "original_doi": "10.17632/ddsj9pjhf6.2",
            "followup_doi": "10.17632/mwxrm8g5jz.1", "followup_publication": "https://doi.org/10.1523/JNEUROSCI.0151-22.2022",
            "original_sha256": ORIGINAL, "followup_sha256": FOLLOWUP, "reader_sha256": READER, "reader_source": READER_URL,
            "original_date_counts": dict(initial_dates), "shared_original_dates_in_followup_traces": sorted(initial_dates.keys() & grouped_traces.keys()),
            "shared_original_dates_in_followup_movie_metadata": sorted(initial_dates.keys() & {group(row)[0] for row in movies}),
            "largest_followup_trace_table": {"rows": len(traces), "columns": trace_columns,
                 "unique_neuron_ids": len({row["neuron_id"] for row in traces}), "date_fovs": len({group(row) for row in traces}),
                 "trace_finite_frames_range": [min(finite_lengths), max(finite_lengths)],
                 "trace_rows_without_finite_onsets_and_offsets": clock_missing,
                 "by_date": {date: {"rows": len(rows), "field_of_view_count": len({row["FOV_id"] for row in rows}),
                                    "unique_neuron_ids": len({row["neuron_id"] for row in rows})}
                             for date, rows in sorted(grouped_traces.items())}},
            "largest_followup_movie_table": {"rows": len(movies), "columns": movie_columns,
                "date_fovs": len(movie_groups), "rows_flagged_preprocessed": sum(row["preprocessed"] == 1 for row in movies)},
            "matches_per_trace_by_date_and_fov": dict(date_fov_matches),
            "matches_per_trace_with_finite_clocks_by_date_fov_and_exact_onset_offset": dict(matches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Pinned 2019 MAT file")
    parser.add_argument("followup", type=Path, help="Pinned 2022 MAT file")
    parser.add_argument("decoder", type=Path, help="Pinned prfmodel MATLAB table reader")
    args = parser.parse_args()
    print(json.dumps(audit(args.original, args.followup, args.decoder), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

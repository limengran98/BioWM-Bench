"""Check whether the first S14 release provides measurements beyond the second."""

import argparse
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from audit_s14_followup_mat import ORIGINAL, READER, date_key, largest_tables, pinned


FIRST_RELEASE = "0fcbe3708a74ab9b854791524b112486866c910d214011ff72cb7f084860aeaf"
PREFIX_FRAMES = 32
MOVIE_COLUMNS = ("movie_1_data", "movie_2_data")
CLUSTER_COLUMNS = (
    "cluster_assignment", "movie_1_clustering_data", "movie_1_feature_vector",
    "movie_1_max_z_score", "movie_1_snr",
)


def prefix_key(trace):
    prefix = trace[:PREFIX_FRAMES]
    if not np.isfinite(prefix).all() or np.ptp(prefix) == 0:
        return None
    return np.where(prefix == 0, 0, prefix).astype("<f8", copy=False).tobytes()


def same_movie(first, second):
    candidates = defaultdict(list)
    for index, trace in enumerate(second):
        key = prefix_key(trace)
        if key is not None:
            candidates[key].append(index)
    return [
        [index for index in candidates.get(prefix_key(trace), [])
         if np.array_equal(trace, second[index], equal_nan=True)]
        for trace in first
    ]


def audit_cluster_cohort(rows, movie_1_matches):
    v1_rows = {match[0] for match in movie_1_matches if len(match) == 1}
    memberships = {
        "finite_cluster_assignment": {
            i for i, row in enumerate(rows) if np.isfinite(row["cluster_assignment"])
        },
        "finite_clustering_trajectory": {
            i for i, row in enumerate(rows) if np.isfinite(row["movie_1_clustering_data"]).all()
        },
        "finite_sparse_pc_features": {
            i for i, row in enumerate(rows) if np.isfinite(row["movie_1_feature_vector"]).all()
        },
        "passes_author_response_score_filters": {
            i for i, row in enumerate(rows) if row["movie_1_max_z_score"] > 6 and row["movie_1_snr"] > 5
        },
    }
    features = np.stack([rows[i]["movie_1_feature_vector"] for i in sorted(memberships["finite_sparse_pc_features"])])
    complete_movie_2 = {i for i, row in enumerate(rows) if np.isfinite(row["movie_2_data"]).all()}
    return {
        "first_release_unique_matches": len(v1_rows),
        "membership_checks": {
            label: {"rows": len(indices), "rows_differing_from_v1": len(v1_rows ^ indices)}
            for label, indices in memberships.items()
        },
        "feature_max_absolute_column_mean": float(np.abs(features.mean(axis=0)).max()),
        "feature_max_column_l2_distance_from_one": float(np.abs(np.linalg.norm(features, axis=0) - 1).max()),
        "complete_paired_movies": len(complete_movie_2),
        "complete_paired_movies_by_date": dict(sorted(Counter(date_key(rows[i]["date"])
                                                              for i in complete_movie_2).items())),
        "complete_paired_movies_in_v1": len(v1_rows & complete_movie_2),
        "pairs_with_exact_movie_1_and_2_equality": sum(
            np.array_equal(rows[i]["movie_1_data"], rows[i]["movie_2_data"]) for i in complete_movie_2
        ),
    }


def audit(v1, v2, decoder):
    first = {name: value for name, value in loadmat(BytesIO(pinned(v1, FIRST_RELEASE))).items()
             if not name.startswith("__")}
    if list(first) != ["d"] or first["d"].shape != (194, 1370):
        raise ValueError("Unexpected schema for the first S14 release")
    traces = first["d"]
    if not all(prefix_key(trace) is not None for trace in traces):
        raise ValueError("First-release trace does not support exact prefix lookup")

    pinned(decoder, READER)
    spec = spec_from_file_location("verified_matlab_table_reader", decoder)
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    selected = ("date", "mouse_id", "neuron_id", *MOVIE_COLUMNS, *CLUSTER_COLUMNS)
    columns, rows = largest_tables(pinned(v2, ORIGINAL), reader, (selected,))[0]
    if len(rows) != 625:
        raise ValueError("Unexpected row count for the second S14 release")
    dates = [date_key(row["date"]) for row in rows]
    report = {
        "source": "S14",
        "first_release": {"doi": "https://doi.org/10.17632/ddsj9pjhf6.1",
                          "sha256": FIRST_RELEASE, "variables": {"d": list(traces.shape)},
                          "fully_finite_rows": int(np.isfinite(traces).all(axis=1).sum())},
        "second_release": {"doi": "https://doi.org/10.17632/ddsj9pjhf6.2", "sha256": ORIGINAL,
                           "columns": columns, "rows": len(rows),
                           "date_counts": dict(sorted(Counter(dates).items())),
                           "mouse_id_values_equal_to_date": sum(row["mouse_id"] == row["date"] for row in rows),
                           "neuron_id_date_prefix_count": sum(int(row["neuron_id"]) // 10**10 == int(row["date"])
                                                              for row in rows)},
        "decoder_sha256": READER,
        "method": "Index finite and varying 32-frame prefixes, then require exact equality across all 1370 values, "
                  "with a shared NaN mask. Row order is unrestricted.",
        "matches": {},
    }
    for column in MOVIE_COLUMNS:
        second = np.stack([row[column] for row in rows])
        if second.shape != (len(rows), traces.shape[1]):
            raise ValueError(f"Unexpected trace dimensions for {column}")
        matches = same_movie(traces, second)
        if column == "movie_1_data":
            report["cluster_cohort"] = audit_cluster_cohort(rows, matches)
        report["matches"][column] = {
            "v1_rows_by_number_of_v2_matches": dict(sorted(Counter(map(len, matches)).items())),
            "distinct_v2_rows": len({index for match in matches for index in match}),
            "unique_match_counts_by_date": dict(sorted(Counter(dates[match[0]] for match in matches if len(match) == 1).items())),
            "unique_row_crosswalk": [{"v1_row_1based": row_index, "v2_row_1based": match[0] + 1,
                                      "v2_date": dates[match[0]], "v2_neuron_id": int(rows[match[0]]["neuron_id"])}
                                     for row_index, match in enumerate(matches, 1) if len(match) == 1],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("decoder", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.v1, args.v2, args.decoder), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

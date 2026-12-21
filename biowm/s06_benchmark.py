"""Evaluate dual-reporter A1 forecasts from the released Figure 3 time series."""

from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files, main


ARCHIVES = ("Figure_1.zip", "Figure_2.zip", "Figure_3.zip", "Figure_4.zip", "Figure_5.zip", "Figure_6_7_8.zip")
SERIES = tuple(f"Figure_3/Data/ALL_{name}.csv" for name in ("UK", "S1P", "His"))
KEYS = ("Date", "Slide", "Position", "Original_Object")
CLOCK = "Time_in_min"
CONDITIONS = ("Ligand", "Condition", "Inhibitor")


class S06(GroupedPrefix):
    source = "S06"
    origin = "doi:10.5281/zenodo.5836623"
    version = "Zenodo-5836623-JCS-2022"
    conversion = "s06-figure3-a1-v1"
    variant = "figure3_same_cell_dual_reporters"
    license = "CC BY 4.0"
    species = "Homo sapiens"
    features = ("CN_AktRB", "CN_ERK")
    units = ("published Akt reporter ratio", "published ERK reporter ratio")
    scope = "HeLa reporter cells in the three Figure 3 trajectory tables."
    frame_minutes = 3.5
    folds = 4
    parser_packages = {"pandas": pd.__version__}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, ARCHIVES))
        path = next(file.local_path for file in files if file.local_path.name == "Figure_3.zip")
        columns = [*KEYS, CLOCK, *self.features, *CONDITIONS]
        with ZipFile(path) as archive:
            tables = [pd.read_csv(archive.open(member), usecols=columns,
                                  dtype={col: str for col in [*KEYS, *CONDITIONS]}) for member in SERIES]
        data = pd.concat(tables, ignore_index=True)
        if data[list(KEYS)].isna().any().any() or data.duplicated([*KEYS, CLOCK]).any():
            raise ValueError("Figure 3 has missing or duplicated cell-frame identifiers")
        clock = np.sort(data[CLOCK].unique())
        if len(clock) != 24 or not np.allclose(clock, 2.5 + self.frame_minutes * np.arange(24)):
            raise ValueError("Figure 3 trajectories differ from the released 3.5-minute grid")
        records = []
        for day, part in data.groupby("Date", sort=True):
            ordered = part.sort_values([*KEYS, CLOCK], kind="stable")
            rows = ordered.loc[:, list(KEYS)].drop_duplicates()
            if len(ordered) != len(rows) * len(clock) or not np.array_equal(
                    ordered[CLOCK].to_numpy().reshape(-1, len(clock)), np.broadcast_to(clock, (len(rows), len(clock)))):
                raise ValueError(f"incomplete published cell clock on {day}")
            ids = tuple("/".join(row[1:]) for row in rows.itertuples(index=False, name=None))
            values = ordered.loc[:, list(self.features)].to_numpy(dtype=np.float32).reshape(len(ids), len(clock), 2)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite source values on {day}")
            records.append(Acquisition(day, ids, float(clock[0]), values))
        if len(records) != 12:
            raise ValueError("the pinned Figure 3 tables contain twelve acquisition dates")
        count = sum(len(record.cell_ids) for record in records)
        audit = {"benchmark_members": SERIES, "samples": len(records), "paired_cells": count,
                 "conditions": len(data[list(CONDITIONS)].drop_duplicates()), "observed_cell_frame_rows": len(data),
                 "group_key": "Date", "cell_key": KEYS}
        return files, records, audit


def adapter():
    return S06()


if __name__ == "__main__":
    main(adapter())

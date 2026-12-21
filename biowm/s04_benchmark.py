"""Evaluate same-cell ERK forecasts with entire imaging dates held out."""

from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files, main


TABLE = "Data/20200625_20200703_20201002_optoFGFR_RNAiPerturbations_2minInt_18mJcm2.csv"
DATES = ("20200625", "20200703", "20201002")
KEYS = ("Date", "UniqueID", "RealTime")
RESPONSE = "ratioERK"
CONDITIONS = ("Stimulation", "siRNA")


class S04(GroupedPrefix):
    source = "S04"
    origin = "doi:10.17632/st36dd7k23.2"
    version = "Mendeley-st36dd7k23-v2"
    conversion = "s04-optofgfr-date-a1-v1"
    variant = "optofgfr_same_cell_erk"
    license = "CC BY 4.0"
    species = "Mus musculus"
    features = (RESPONSE,)
    units = ("published ERK-KTR ratio",)
    scope = "NIH3T3 optoFGFR screen, with the three technical replicates grouped by imaging date."
    frame_minutes = 1.0
    folds = len(DATES)
    parser_packages = {"pandas": pd.__version__}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, ("Data.zip",)))
        columns = [*KEYS, RESPONSE, *CONDITIONS]
        with ZipFile(files[0].local_path) as archive, archive.open(TABLE) as table:
            data = pd.read_csv(table, usecols=columns,
                               dtype={name: str for name in (*KEYS[:2], *CONDITIONS)})
        if data[columns].isna().any().any() or data.duplicated(list(KEYS)).any():
            raise ValueError("The ERK screen has missing fields or duplicate cell-frame keys")
        if tuple(sorted(data["Date"].unique())) != DATES:
            raise ValueError("The ERK screen must contain the three released acquisition dates")
        identity = data[[*KEYS[:2], *CONDITIONS]].drop_duplicates()
        if identity["UniqueID"].duplicated().any():
            raise ValueError("A published ERK track crosses imaging dates or conditions")
        clock = np.arange(55)
        if not np.array_equal(np.sort(data["RealTime"].unique()), clock) or not np.isfinite(data[RESPONSE]).all():
            raise ValueError("The ERK screen differs from the released one-minute grid or has invalid ratios")
        records = []
        for day, part in data.groupby("Date", sort=True):
            wide = part.pivot(index="UniqueID", columns="RealTime", values=RESPONSE).reindex(columns=clock)
            values = wide.to_numpy(dtype=np.float32)[:, :, None]
            records.append(Acquisition(day, tuple(wide.index), float(clock[0]), values))
        counts = {str(day): int(len(part[list(CONDITIONS)].drop_duplicates()))
                  for day, part in identity.groupby("Date", sort=True)}
        observed = len(data)
        audit = {"benchmark_member": TABLE, "samples": len(records), "group_key": "Date",
                 "group_type": "technical_replicate_imaging_date", "cell_key": KEYS[:2],
                 "conditions": len(identity[list(CONDITIONS)].drop_duplicates()),
                 "conditions_per_acquisition": counts, "observed_cell_frame_rows": observed,
                 "missing_cell_frame_rows": sum(record.values.size for record in records) - observed,
                 "excluded_metadata": "Receptor intensity was measured at the end of the experiment."}
        return files, records, audit


def adapter():
    return S04()


if __name__ == "__main__":
    main(adapter())

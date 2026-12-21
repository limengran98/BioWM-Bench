"""Read the four released S07 acquisitions and evaluate measured prefixes."""

from functools import lru_cache
from io import BytesIO
from pathlib import PureWindowsPath
from zipfile import ZipFile

import h5py
import numpy as np

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files, main


ARCHIVE = "tay-lab/Spatial_NF-kB_Signaling-v0.0-beta.zip"
ACQUISITIONS = {
    "DifferentDuration_TNF100_DC2": "20191203",
    "FixedSource_TNF100_DC3": "20200903",
    "FixedSource_TNF10_DC3": "20200906",
    "FixedSource_TNF30_DC3": "20200909",
}


def matlab_text(dataset):
    return "".join(chr(int(value)) for value in dataset[:].ravel())


def read_acquisition(source, date, frame_minutes):
    directory = PureWindowsPath(matlab_text(source["folder"])).name
    if directory.split("_", 1)[0] != date or float(source["interval"][0, 0]) != frame_minutes:
        raise ValueError(f"Unexpected S07 folder or time interval for acquisition {date}")
    table = source["R"]
    track_ids, traces, fields = [], [], set()
    for column in range(table.shape[1]):
        label = source[table[0, column]]
        records = source[table[1, column]]
        if label.attrs.get("MATLAB_empty", 0):
            if not records.attrs.get("MATLAB_empty", 0):
                raise ValueError(f"Cell records lack a field identifier in {date}")
            continue
        field = matlab_text(label)
        if not field or field in fields or records.shape[0] != 3:
            raise ValueError(f"Invalid field of view in acquisition {date}")
        fields.add(field)
        for cell in range(records.shape[1]):
            track = matlab_text(source[records[0, cell]])
            coordinates = source[records[1, cell]][:]
            frames = coordinates[0]
            if (not track or not len(frames) or not np.isfinite(frames).all() or
                    np.any(frames < 1) or np.any(frames != frames.astype(np.int64)) or np.any(np.diff(frames) <= 0)):
                raise ValueError(f"Invalid frame clock for {date}/{field}/{track}")
            track_ids.append(f"{field}/{track}")
            traces.append((frames.astype(np.intp) - 1, coordinates[1]))
    if not traces or len(set(track_ids)) != len(track_ids):
        raise ValueError(f"Missing or repeated cell identifiers in {date}")
    frames = max(int(index[-1]) for index, _ in traces) + 1
    values = np.full((len(traces), frames, 1), np.nan, dtype=np.float32)
    for row, (index, signal) in enumerate(traces):
        values[row, index, 0] = np.where(np.isfinite(signal), signal, np.nan)
    return Acquisition(date, tuple(track_ids), 0.0, values), len(fields)


class S07(GroupedPrefix):
    source = "S07"
    origin = "doi:10.5281/zenodo.6858118"
    version = "Zenodo-6858118-v0.0-beta"
    conversion = "s07-a1-measured-prefix-v1"
    variant = "published_cell_reporter_prefix"
    license = "Zenodo other-open"
    species = "Mus musculus"
    features = ("NF-kB_activity",)
    units = ("published trace value",)
    scope = "Measured reporter traces in four separately dated source acquisitions. Inputs use only observed signal prefixes."
    frame_minutes = 6.0
    folds = 4
    parser_packages = {"h5py": h5py.__version__}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, (ARCHIVE,)))
        groups, fields = [], {}
        with ZipFile(files[0].local_path) as package:
            for name, date in sorted(ACQUISITIONS.items()):
                member, = (path for path in package.namelist() if path.endswith(f"/{name}.zip"))
                with ZipFile(BytesIO(package.read(member))) as nested:
                    with h5py.File(BytesIO(nested.read(f"{name}.mat"))) as acquisition:
                        group, fields[date] = read_acquisition(acquisition, date, self.frame_minutes)
                groups.append(group)
        coverage = {"samples": len(groups), "conditions": len(ACQUISITIONS), "fields_of_view": fields,
                    "measurement": "released R cell frame and activity columns",
                    "grouping": "embedded acquisition date, then field of view, then cell track"}
        return files, groups, coverage


def adapter():
    return S07()


if __name__ == "__main__":
    main(adapter())

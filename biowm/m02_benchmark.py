"""Evaluate longitudinal cell-length forecasts in the Julou MoMA archive."""

from collections import defaultdict
from functools import lru_cache
from pathlib import PurePosixPath
import re
import tarfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files, main


WORKBOOK = "Julou_2020_lacInduction_assays.xlsx"
ARCHIVE = "Julou_2020_lacInduction_GL_Preproc.tar.gz"
CLOCK_AUTHORITY = "https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000952"


def assay_dates(path):
    with ZipFile(path) as workbook:
        shared = ["".join(t.text or "" for t in item.iterfind(".//{*}t"))
                  for item in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    rows = list(sheet.iterfind(".//{*}row"))

    def fields(row):
        result = {}
        for cell in row:
            value = cell.findtext("{*}v")
            if value is not None:
                column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                result[column] = shared[int(value)] if cell.get("t") == "s" else value
        return result

    header = fields(rows[0])
    if (header["A"], header["N"]) != ("date", "interval_min"):
        raise ValueError("unrecognized M02 acquisition-date worksheet")
    days = {}
    for row in rows[1:]:
        values = fields(row)
        if "A" not in values:
            continue
        stamp = values["A"]
        dates = re.findall(r"\b\d{8}\b", stamp)
        if len(dates) != 1 and ("mislabelled" not in stamp or len(dates) != 2):
            raise ValueError(f"unrecognized M02 date annotation {stamp}")
        day = dates[-1]
        if values.get("N", "3") != "3" or day in days:
            raise ValueError(f"invalid or duplicate clock for M02 acquisition {day}")
        days[day] = stamp
    if len(days) != 36:
        raise ValueError("the pinned workbook must describe 36 acquisitions")
    return days


def read_lane(stream):
    tracks = {}
    selected = None
    frame_column = length_column = None
    for raw in stream:
        line = raw.decode("utf-8-sig").strip()
        if not line:
            continue
        if line.startswith("#frame"):
            header = line[1:].split("\t")
            frame_column, length_column = header.index("frame"), header.index("length(pixel)")
        elif line.startswith(">CELL "):
            lane, cell, *_ = line.removeprefix(">CELL ").split("\t")
            selected = (lane, cell)
            if selected in tracks:
                raise ValueError(f"duplicated MoMA track {selected}")
            tracks[selected] = ([], [])
        elif not line.startswith("#"):
            if selected is None or frame_column is None:
                raise ValueError("MoMA frame rows precede the corresponding headers")
            values = line.split("\t")
            frame, length = int(values[frame_column]), float(values[length_column])
            frames, lengths = tracks[selected]
            if frame < 0 or (frames and frame <= frames[-1]):
                raise ValueError(f"misordered frames for MoMA track {selected}")
            frames.append(frame)
            lengths.append(length if np.isfinite(length) and length > 0 else np.nan)
    return [(f"{lane}/{cell}", frames, lengths) for (lane, cell), (frames, lengths) in tracks.items() if frames]


class M02(GroupedPrefix):
    source = "M02"
    origin = "doi:10.5281/zenodo.3894719"
    version = "Zenodo-3894719-v1"
    conversion = "m02-moma-length-a1-v1"
    variant = "carbon_switch_lineage"
    license = "CC BY 4.0"
    species = "Escherichia coli K-12"
    features = ("cell_length_pixels",)
    units = ("pixels in the published MoMA length column",)
    scope = "Image-derived length tracks under the published carbon-switch conditions."
    frame_minutes = 3.0
    folds = 6
    parser_packages = {}

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, (WORKBOOK, ARCHIVE)))
        paths = {file.local_path.name: file.local_path for file in files}
        day_labels = assay_dates(paths[WORKBOOK])
        by_day = defaultdict(list)
        lane_count = 0
        with tarfile.open(paths[ARCHIVE], "r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith("_frames.txt"):
                    continue
                _, day, lane_name = PurePosixPath(member.name).parts
                if day not in day_labels:
                    raise ValueError(f"MoMA member has no matching assay {day}")
                with archive.extractfile(member) as stream:
                    by_day[day].extend((f"{lane_name}/{cell}", frames, lengths)
                                       for cell, frames, lengths in read_lane(stream))
                lane_count += 1
        if set(by_day) != set(day_labels) or lane_count != 1057:
            raise ValueError("MoMA frames differ from the published lane and assay inventory")
        records = []
        for day, tracks in sorted(by_day.items()):
            count = len(tracks)
            ids = tuple(track[0] for track in tracks)
            if len(set(ids)) != count:
                raise ValueError(f"nonunique MoMA cell and lane IDs on {day}")
            frame_count = max(frames[-1] for _, frames, _ in tracks) + 1
            matrix = np.full((count, frame_count, 1), np.nan, dtype=np.float32)
            for row, (_, frames, lengths) in enumerate(tracks):
                matrix[row, frames, 0] = lengths
            records.append(Acquisition(day, ids, 0.0, matrix))
        audit = {"lane_files": lane_count, "samples": lane_count,
                 "clock_authority": CLOCK_AUTHORITY, "archive_column": "length(pixel)",
                 "assay_date_label_resolution": {day: label for day, label in day_labels.items() if day != label}}
        return files, records, audit


def adapter():
    return M02()


if __name__ == "__main__":
    main(adapter())

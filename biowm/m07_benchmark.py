"""Archived single-cell fluorescence prefixes with one acquisition date held out."""

from functools import lru_cache
import json
from zipfile import ZipFile

import numpy as np

from .grouped_prefix import Acquisition, GroupedPrefix, checked_files


ARCHIVE = "datasets.zip"
SHA256 = "03a788ddeaa08d3b9ef1511208c8c37263cc5bd55af7e9b41f4f3068ab5ab529"
ACQUISITIONS = {
    "2022-04-13_TrainingSet2": (3456, 185),
    "2022-04-15_TrainingSet3": (4133, 287),
    "2022-04-19_TrainingSet4": (4141, 212),
    "2022-04-21_TrainingSet5": (5527, 229),
    "2022-04-22_TrainingSet6": (4158, 233),
    "2022-04-23_TrainingSet7": (4151, 240),
    "2022-04-24_TrainingSet8": (4143, 199),
}


class M07(GroupedPrefix):
    source = "M07"
    origin = "doi:10.5281/zenodo.8114649"
    version = "Zenodo-8114649-datasets"
    conversion = "m07-fluorescence-a1-v1"
    variant = "fluorescence_acquisition_day_holdout"
    license = "CC-BY-4.0"
    species = "Escherichia coli"
    features = ("fluo1",)
    units = ("archive fluorescence intensity",)
    scope = "Retrospective same-cell fluorescence forecasting across seven archived acquisition dates."
    frame_minutes = 5.0
    folds = len(ACQUISITIONS)

    @lru_cache(maxsize=1)
    def load(self, manifest):
        files = tuple(checked_files(manifest, self.source, (ARCHIVE,)))
        if files[0].sha256 != SHA256:
            raise ValueError("M07 fluorescence archive differs from the pinned release")
        groups = []
        with ZipFile(files[0].local_path) as archive:
            for name, (cells, frames) in ACQUISITIONS.items():
                directory = f"datasets/{name}_dataset"
                metadata = json.loads(archive.read(f"{directory}/metadata.json"))
                if (metadata["data_type"], metadata["experiment"].rstrip("/").rsplit("/", 1)[-1]) != ("raw_dataset", name):
                    raise ValueError(f"Unexpected M07 acquisition metadata for {name}")
                with archive.open(f"{directory}/fluo1.npy") as stream:
                    values = np.load(stream, allow_pickle=False)
                if values.shape != (cells, frames, 1) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"Unexpected M07 fluorescence array for {name}")
                groups.append(Acquisition(name.split("_", 1)[0], tuple(map(str, range(1, cells + 1))), 0.0, values))
        return files, groups, {"samples": len(groups), "published_acquisitions": ACQUISITIONS,
                               "paper": "https://doi.org/10.1038/s41467-024-46361-1",
                               "archive": "https://doi.org/10.5281/zenodo.8114649",
                               "split_rule": "leave one whole acquisition date out",
                               "observation_rule": "untransformed fluo1 from the eight observed frames",
                               "cohort_rule": "all archived complete reporter traces"}


def adapter():
    return M07()

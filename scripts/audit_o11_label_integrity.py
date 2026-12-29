"""Audit O11's published observation labels without loading expression values."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path

import h5py
import numpy as np


ARCHIVES = {
    "FrangiehIzar2021_RNA.h5ad": "cc42ef38bcf703a00e0c77c7945dd53159b12d814c438ae8afeaed9bc71f48d1",
    "FrangiehIzar2021_protein.h5ad": "1f85827b5afad11a30d8ac99399772231110a1c3723bed6ecf7981a12cc3dbcc",
}
NOTEBOOK_REVISION = "b69f72a070a92bcbaf41e7f9897b11598109ab48"
NOTEBOOK_ROOT = f"https://github.com/sanderlab/scPerturb/blob/{NOTEBOOK_REVISION}/dataset_processing/notebooks"
NOTEBOOKS = {
    "data_access_and_preprocessing_JS.ipynb": "1c63d27f4a1c7cbd5c8ca73d5de8e33ef9c4e4f835ccfeb861d225a51fb21c60",
    "data_processing_JS.ipynb": "09837dd5ce1cc98648a9153ca337598e940262a51b475be92141e5f8ec61ae16",
}


class TableHeaders(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_header = False
        self.in_cell = False
        self.names = []

    def handle_starttag(self, tag, attrs):
        if tag == "thead":
            self.in_header = True
        if tag == "th" and self.in_header:
            self.in_cell = True

    def handle_endtag(self, tag):
        if tag == "thead":
            self.in_header = False
        if tag == "th":
            self.in_cell = False

    def handle_data(self, value):
        if self.in_cell and value.strip():
            self.names.append(value.strip())


def check_digest(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"File differs from the audited release: {path.name}")


def notebook_provenance(directory):
    notebooks = []
    for name, expected in NOTEBOOKS.items():
        path = directory / name
        check_digest(path, expected)
        notebooks.append(json.loads(path.read_text(encoding="utf-8"))["cells"])
    access, harmonization = notebooks
    preview = access[5]
    if "RNA_metadata.csv" not in "".join(preview["source"]):
        raise ValueError("The notebook preview must come from the original RNA metadata")
    headers = TableHeaders()
    html, = (out["data"]["text/html"] for out in preview["outputs"] if "text/html" in out.get("data", {}))
    headers.feed("".join(html))
    if len(headers.names) != 6 or "..." in headers.names:
        raise ValueError("Expected all six original metadata headers in the preview")
    split, rewrite = ("".join(harmonization[index]["source"]) for index in (6, 7))
    if '.split(",")' not in split or '";".join' not in rewrite or 'find_pert(x)' not in rewrite:
        raise ValueError("The notebook no longer shows the delimiter mismatch")
    return {
        "original_RNA_metadata_preview_headers": headers.names,
        "original_metadata_file": "RNA_metadata.csv",
        "acquisition_mapping_fields_in_preview": [],
        "notebooks": {name: {"url": f"{NOTEBOOK_ROOT}/{name}", "sha256": digest} for name, digest in NOTEBOOKS.items()},
        "harmonization_issue": "https://github.com/sanderlab/scPerturb/issues/35",
    }


def read_categorical(column):
    codes = column["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Unresolved category in {column.name}")
    return column["categories"].asstr()[:][codes]


@lru_cache(maxsize=None)
def count_assignments(value):
    if "," in value:
        raise ValueError("Expected guide lists after the published semicolon rewrite")
    guides = [guide for guide in value.split(";") if guide not in {"", "nan"}]
    assigned = {guide.split("_", 1)[0] for guide in guides if "_SITE" not in guide}
    published_label = "control" if not guides or "_SITE" in value else value.split("_", 1)[0]
    return len(guides), len(assigned), published_label


def audit(raw_dir, notebook_dir):
    views = []
    for name, expected in ARCHIVES.items():
        path = raw_dir / name
        check_digest(path, expected)
        with h5py.File(path, "r") as archive:
            obs = archive["obs"]
            columns = [read_categorical(obs[key]) for key in ("perturbation_2", "guide_id", "perturbation")]
            views.append((obs[obs.attrs["_index"]][:], obs["MOI"][:], *columns))
    if any(not np.array_equal(left, right) for left, right in zip(*views, strict=True)):
        raise ValueError("The released modalities differ in cell order or audited observation columns")
    identifiers, moi, conditions, assignments, labels = views[0]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Expected unique released cell identifiers")

    counts = defaultdict(Counter)
    for moi_count, condition, assignment, label in zip(moi, conditions, assignments, labels, strict=True):
        guides, targets, published_label = count_assignments(assignment)
        group = counts[condition]
        group["cells"] += 1
        group["single_guide_by_moi"] += int(moi_count == 1)
        group["multi_guide_by_moi"] += int(moi_count > 1)
        group["multi_guide_by_released_list"] += int(guides > 1)
        group["more_than_one_reported_target"] += int(targets > 1)
        group["more_than_one_reported_target_labeled_control"] += int(targets > 1 and label == "control")
        group["any_reported_target_labeled_control"] += int(targets > 0 and label == "control")
        group["single_guide_with_reported_target_labeled_control"] += int(moi_count == 1 and targets > 0 and label == "control")
        group["reported_list_count_differs_from_moi"] += int(guides != moi_count)
        group["published_delimiter_replay_matches"] += int(published_label == label)
    total = Counter()
    for group in counts.values():
        total.update(group)
    return {"source": "O11", "revision": "scPerturb v1.3", "archives_sha256": ARCHIVES,
            "modalities_match": ["cell_index", "MOI", "perturbation_2", "guide_id", "perturbation"],
            "distinct_released_perturbation_labels": len(set(labels)), "counts": dict(total),
            "counts_by_condition": {condition: dict(values) for condition, values in sorted(counts.items())},
            "scope": "Reported assignments only. This audit produces aggregate counts and no replacement labels.",
            "original_metadata_provenance": notebook_provenance(notebook_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--notebook-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.raw_dir, args.notebook_dir), indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()

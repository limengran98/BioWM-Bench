"""Trace explicit S13 workbook labels to the published animal summary vocabulary."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl

from acquire_share import local_checksum


RAW_SHA256 = "35d9e5179eec87933d2c8a68f7d12b17d4047574b41c8614aa09328ee1930f76"
SUMMARY_MD5 = "69e8b763511c88cfcef4b5b5619624c8"
STRAINS = "129|AJ|B6|CAST|NOD|NZO|PWK|WSB"
ANIMAL_TAG = re.compile(rf"(?:^|[_\s]|DIR[PN])((?:{STRAINS})[FM]\d+)(?=$|[_.\-\s]|DIR[PN])", re.I)
ANIMAL_SHEETS = ("Raw_data_matlab_noNZOm.xlsx", "Raw_data_matlab_with_NZOM.xlsx")


def published_labels(path):
    tables = {}
    with ZipFile(path) as archive:
        for name in ANIMAL_SHEETS:
            member = "Supplemental_data/initial_processing/" + name
            book = openpyxl.load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
            try:
                rows = iter(book["Matlab_by_animal"].values)
                header = next(rows)
                strain, sex, identifier = (header.index(label) for label in ("Strain", "Sex", "ID"))
                counts = Counter()
                for row in rows:
                    if row[identifier] is None:
                        continue
                    if (str(row[strain]) not in STRAINS.split("|") or row[sex] not in ("F", "M")
                            or type(row[identifier]) is not int or row[identifier] <= 0):
                        raise ValueError(f"Unexpected animal label in {member}")
                    counts[f"{row[strain]}{row[sex]}{row[identifier]}"] += 1
                tables[name] = counts
            finally:
                book.close()
    left, right = (set(tables[name]) for name in ANIMAL_SHEETS)
    if not left or left != right:
        raise ValueError("S13 published animal summary tables disagree on their ID vocabulary")
    return left, {name: {"labeled_rows": sum(counts.values()), "unique_labels": len(counts)}
                  for name, counts in tables.items()}


def raw_workbooks(path):
    with ZipFile(path) as archive:
        members = Counter(Path(member).name for member in archive.namelist())
        book = openpyxl.load_workbook(BytesIO(archive.read("raw_data/raw_data_index.xlsx")), read_only=True, data_only=True)
        try:
            rows = iter(book["NIS_output_files"].values)
            header = next(rows)
            date, file = (header.index(label) for label in ("Date created and experiment performed on", "name"))
            output = {}
            for row in rows:
                name, timestamp = row[file], row[date]
                if name in output or members[name] != 1 or not isinstance(timestamp, datetime):
                    raise ValueError(f"Expected one indexed S13 workbook and date for {name}")
                tags = [tag.upper() for tag in ANIMAL_TAG.findall(name)]
                output[name] = {"recorded_date": timestamp.date().isoformat(), "explicit_labels": tags}
            return dict(sorted(output.items()))
        finally:
            book.close()


def summarize(workbooks, labels):
    occurrences = defaultdict(list)
    for name, item in workbooks.items():
        tags = set(item["explicit_labels"])
        item["labels_in_published_summaries"] = sorted(tags & labels)
        item["labels_absent_from_published_summaries"] = sorted(tags - labels)
        for tag in sorted(tags & labels):
            occurrences[tag].append(name)
    repeated = {label: {"workbooks": names, "dates": sorted({workbooks[name]["recorded_date"] for name in names})}
                for label, names in sorted(occurrences.items()) if len(names) > 1}
    return {"workbooks_indexed": len(workbooks), "workbooks_with_explicit_label": sum(bool(r["explicit_labels"]) for r in workbooks.values()),
            "workbooks_with_published_label": sum(bool(r["labels_in_published_summaries"]) for r in workbooks.values()),
            "explicit_labels_in_published_summaries": len(occurrences),
            "labels_present_in_multiple_workbooks": len(repeated),
            "labels_present_on_multiple_indexed_dates": sum(len(item["dates"]) > 1 for item in repeated.values()),
            "repeated_matched_labels": repeated}


def native_ids(raw, names):
    details = {}
    with ZipFile(raw) as archive:
        members = {Path(member).name: member for member in archive.namelist()}
        for name in sorted(names):
            content = archive.read(members[name])
            with ZipFile(BytesIO(content)) as container:
                core = ElementTree.fromstring(container.read("docProps/core.xml"))
                created = core.findtext("{http://purl.org/dc/terms/}created")
            book = openpyxl.load_workbook(BytesIO(content), read_only=True, data_only=True)
            try:
                channels = {}
                for channel in ("Fura_bound", "Fura_free"):
                    values = book[channel].iter_rows(max_col=1, values_only=True)
                    if next(values) != ("Name",):
                        raise ValueError(f"Missing native movie ID in {name}/{channel}")
                    channels[channel] = dict(sorted(Counter(value for (value,) in values if value).items()))
                details[name] = {"xlsx_core_created": created, "native_movies_by_channel": channels}
            finally:
                book.close()
    return details


def report(payload, supplemental):
    manifest = json.loads((payload / "data/manifests/S13.json").read_bytes())
    entry, = manifest["files"]
    raw = Path(entry["path"])
    supplemental_sha, supplemental_md5 = local_checksum(supplemental, "md5")
    if (manifest["source_id"] != "S13" or entry["sha256"] != RAW_SHA256
            or local_checksum(raw, "sha256")[0] != RAW_SHA256 or supplemental_md5 != SUMMARY_MD5):
        raise ValueError("S13 animal label audit needs the official raw and supplemental archives")
    labels, summaries = published_labels(supplemental)
    workbooks = raw_workbooks(raw)
    results = summarize(workbooks, labels)
    cross_date = {name for row in results["repeated_matched_labels"].values() if len(row["dates"]) > 1
                  for name in row["workbooks"]}
    return {"source": "S13", "status": "source_audit_pending", "raw_archive_sha256": RAW_SHA256,
            "supplemental_archive_md5": SUMMARY_MD5, "supplemental_archive_sha256": supplemental_sha,
            "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10547476/",
            "raw_release": "https://doi.org/10.5061/dryad.j0zpc86jc", "supplemental_release": "https://doi.org/10.5281/zenodo.7776230",
            "animal_summary_tables": summaries, "label_audit": results, "workbooks": workbooks,
            "native_id_cross_checks_for_cross_date_labels": native_ids(raw, cross_date),
            "scope": "Compare fully spelled strain, sex and numeric tags only. Reused strings across workbook names are "
                     "possible assignment overlaps. The files supply no ROI-to-animal mapping or proof of label identity across dates."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--supplemental", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.payload, args.supplemental), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

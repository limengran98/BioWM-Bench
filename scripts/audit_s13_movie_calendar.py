"""Compare the public S13 workbook, native movie and derived table dates."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import openpyxl

from audit_s13_animal_labels import RAW_SHA256, STRAINS, SUMMARY_MD5, local_checksum, raw_workbooks


DATE_TOKEN = re.compile(r"(?<!\d)(\d{1,2})[.-](\d{1,2})[.-](20\d{2}|\d{2})(?!\d)")
STRAIN_TOKEN = re.compile(rf"(?:^|[_.\s-]|DIR[PN])({STRAINS})(?=$|[_.\s-]|[FM](?:S?(?=$|[_.\s-])|\d))", re.I)
SPECTRAL_MEMBER = "Supplemental_data/initial_processing/Spectral_density_data_noNZOm.xlsx"
SPECTRAL_SHEET = "untransformed_top2_zscores"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC10547476/"
RAW_RELEASE = "https://doi.org/10.5061/dryad.j0zpc86jc"
SUPPLEMENT_RELEASE = "https://doi.org/10.5281/zenodo.7776230"


def dates(name):
    found = set()
    for month, day, year in DATE_TOKEN.findall(name):
        year = int(year) + (2000 if len(year) == 2 else 0)
        try:
            found.add(date(year, int(month), int(day)).isoformat())
        except ValueError:
            continue
    return sorted(found)


def strains(name):
    return sorted({tag.upper() for tag in STRAIN_TOKEN.findall(name)})


def workbook_rows(raw, audit):
    index = raw_workbooks(raw)
    rows = {}
    if audit["source"] != "S13" or audit["archive_sha256"] != RAW_SHA256 or len(index) != len(audit["workbooks"]):
        raise ValueError("The raw time and ROI evidence must bind the published S13 archive")
    with ZipFile(raw) as bundle:
        for record in audit["workbooks"]:
            member = record["file"]
            filename = Path(member).name
            date_in_index = index[filename]["recorded_date"]
            if filename in rows or date_in_index != record["index_date"]:
                raise ValueError(f"The audited S13 index disagrees for {filename}")
            frames_by_movie = Counter()
            for pair in record["pairs"].values():
                if not (pair["matching_clocks"] and pair["matching_roi_columns"]):
                    continue
                for item in pair["clock"]["movies"]:
                    frames_by_movie[item["movie"]] += item["frames"]
            with ZipFile(BytesIO(bundle.read(member))) as book:
                xml = ElementTree.fromstring(book.read("docProps/core.xml"))
                created = xml.findtext("{http://purl.org/dc/terms/}created")
            created_date = datetime.fromisoformat(created.replace("Z", "+00:00")).date().isoformat() if created else None
            movie_dates = {movie: dates(movie) for movie in sorted(frames_by_movie)}
            movie_strains = {movie: strains(movie) for movie in movie_dates}
            rows[filename] = {"index_date": date_in_index, "workbook_filename_dates": dates(filename),
                              "workbook_created_date": created_date, "workbook_filename_strains": strains(filename),
                              "matched_axes_movie_frames": dict(sorted(frames_by_movie.items())), "movie_filename_dates": movie_dates,
                              "movie_filename_strains": movie_strains}
    if set(rows) != set(index):
        raise ValueError("The calendar audit must account for all indexed S13 workbooks")
    return rows


def spectral_calendar(supplemental):
    with ZipFile(supplemental) as archive:
        workbook = openpyxl.load_workbook(BytesIO(archive.read(SPECTRAL_MEMBER)), read_only=True, data_only=True)
        try:
            sheet = iter(workbook[SPECTRAL_SHEET].values)
            header = next(sheet)
            fields = [header.index(name) for name in ("animal", "date", "Strain", "condition")]
            rows = [tuple(row[i] for i in fields) for row in sheet if any(value is not None for value in row)]
        finally:
            workbook.close()
    if not rows or any(not isinstance(animal, str) or len(dates(str(day))) != 1 or str(strain) not in STRAINS.split("|")
                       for animal, day, strain, _ in rows):
        raise ValueError("S13 spectral table has missing or unrecognized animal/date values")
    by_date = defaultdict(list)
    for animal, day, strain, condition in rows:
        by_date[dates(day)[0]].append((animal, str(strain), str(condition)))
    return {day: {"rows": len(contents), "animal_strings": len({animal for animal, _, _ in contents}),
                  "strains": sorted({strain for _, strain, _ in contents}),
                  "condition_rows": dict(sorted(Counter(condition for _, _, condition in contents).items()))}
            for day, contents in sorted(by_date.items())}


def summarize(rows):
    single_movie_day, conflicting, conservative = {}, {}, defaultdict(list)
    for name, row in rows.items():
        movie_dates = list(row["movie_filename_dates"].values())
        days = {day for choices in movie_dates for day in choices}
        if not movie_dates or any(len(choices) != 1 for choices in movie_dates) or len(days) != 1:
            continue
        day, = days
        single_movie_day[name] = day
        if day != row["index_date"]:
            conflicting[name] = {"index_date": row["index_date"], "movie_date": day,
                                 "workbook_name_supports_movie_date": row["workbook_filename_dates"] == [day],
                                 "workbook_created_date_agrees": row["workbook_created_date"] == day}
        token = row["workbook_filename_strains"]
        if day == row["index_date"] and len(token) == 1 and all(item == token for item in row["movie_filename_strains"].values()):
            conservative[day].append((name, token[0]))
    overlaps = [day for day, cases in conservative.items() if len({strain for _, strain in cases}) != 1]
    by_strain = defaultdict(list)
    for day, cases in conservative.items():
        if day not in overlaps:
            for name, strain in cases:
                by_strain[strain].append({"workbook": name, "native_movie_date": day})
    return single_movie_day, conflicting, sorted(overlaps), dict(sorted(by_strain.items()))


def report(payload, supplemental):
    manifests = payload / "data/manifests"
    manifest = json.loads((manifests / "S13.json").read_bytes())
    entry, = manifest["files"]
    raw = Path(entry["path"])
    supplemental_sha, supplemental_md5 = local_checksum(supplemental, "md5")
    if (manifest["source_id"] != "S13" or entry["sha256"] != RAW_SHA256 or
            local_checksum(raw, "sha256")[0] != RAW_SHA256 or supplemental_md5 != SUMMARY_MD5):
        raise ValueError("S13 calendar audit requires the pinned public archives")
    prior = (manifests / "S13.raw-workbook-audit.json").read_bytes()
    rows = workbook_rows(raw, json.loads(prior))
    days, conflicts, overlap, strain_screen = summarize(rows)
    spectral = spectral_calendar(supplemental)
    for day, record in spectral.items():
        matched = [row for name, row in rows.items() if days.get(name) == day]
        record["raw_workbooks_with_confirming_movie_date"] = len(matched)
        record["strains_in_workbook_and_movie_names_on_date"] = sorted({strain for row in matched
            for strain in row["workbook_filename_strains"] if all(strain in terms for terms in row["movie_filename_strains"].values())})
    return {"source": "S13", "status": "source_audit_pending", "raw_archive_sha256": RAW_SHA256,
            "supplemental_archive_sha256": supplemental_sha, "raw_axis_audit_sha256": sha256(prior).hexdigest(),
            "paper": PAPER, "raw_release": RAW_RELEASE, "supplemental_release": SUPPLEMENT_RELEASE,
            "workbooks": len(rows), "workbooks_with_one_native_movie_date": len(days), "native_movie_dates": len(set(days.values())),
            "index_and_native_date_conflicts": conflicts, "spectral_sheet": SPECTRAL_SHEET, "spectral_dates": spectral,
            "date_groups_with_multiple_strains_in_name_screen": overlap, "strain_name_screen": strain_screen,
            "calendar_evidence": rows, "scope": "Movie dates use the names recorded on matched raw channel axes. Creation timestamps are workbook metadata. "
            "The strain screen checks matching strings and dates only. It does not identify individual animals or the stimulus clock."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--supplemental", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.payload, args.supplemental), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

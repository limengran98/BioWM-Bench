"""Reconcile O05 libraries across GEO, NCBI RunInfo, and ENA."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode


SERIES = "GSE141064"
STUDY = "SRP233365"
PROJECT = "PRJNA591913"
SOFT = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141064/soft/GSE141064_family.soft.gz"
RUNINFO = f"https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/runinfo?acc={STUDY}"
ENA_FIELDS = ("run_accession,experiment_accession,sample_accession,secondary_sample_accession,"
              "sample_alias,experiment_alias,collection_date,first_public,last_updated")
ENA = "https://www.ebi.ac.uk/ena/portal/api/filereport?" + urlencode(
    {"accession": PROJECT, "result": "read_run", "fields": ENA_FIELDS})


def geo_libraries(path):
    records = {}
    record = None
    series = None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            field, _, value = line.strip().partition(" = ")
            if field == "!Series_geo_accession":
                series = value
            if field == "^SAMPLE":
                if value in records:
                    raise ValueError(f"Repeated GEO sample {value}")
                records[value] = record = {}
            if field != "!Sample_relation" or record is None:
                continue
            name, _, link = value.partition(": ")
            if name in ("SRA", "BioSample"):
                if name in record:
                    raise ValueError(f"Repeated {name} relation")
                record[name] = link.rsplit("=" if name == "SRA" else "/", 1)[-1]
    if series != SERIES or len(records) != 1012 or any(set(row) != {"SRA", "BioSample"} for row in records.values()):
        raise ValueError("The GEO family does not match the O05 library inventory")
    return records


def table(path, key, delimiter):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter=delimiter))
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError(f"Missing or repeated {key} in {path.name}")
    return indexed


def audit(soft, runinfo, ena):
    geo = geo_libraries(soft)
    ncbi = table(runinfo, "SampleName", ",")
    european = table(ena, "sample_alias", "\t")
    if geo.keys() != ncbi.keys() or geo.keys() != european.keys():
        raise ValueError("The three archive inventories differ")
    for gsm, relations in geo.items():
        n, e = ncbi[gsm], european[gsm]
        observed = (e["run_accession"], e["experiment_accession"], e["sample_accession"], e["secondary_sample_accession"])
        expected = (n["Run"], relations["SRA"], relations["BioSample"], n["Sample"])
        if (observed != expected or n["Experiment"] != relations["SRA"] or n["BioSample"] != relations["BioSample"]
                or e["experiment_alias"] != gsm or (n["SRAStudy"], n["BioProject"]) != (STUDY, PROJECT)):
            raise ValueError(f"Conflicting archival identity for {gsm}")
    return {
        "source": "O05",
        "task": "A3",
        "status": "independent_acquisition_mapping_missing",
        "geoseries": SERIES,
        "sra_study": STUDY,
        "bioproject": PROJECT,
        "inputs": {path.name: {"url": url, "sha256": sha256(path.read_bytes()).hexdigest()}
                   for path, url in ((soft, SOFT), (runinfo, RUNINFO), (ena, ENA))},
        "joined_geo_libraries": len(geo),
        "distinct_sra_accessions": {key: len({row[key] for row in ncbi.values()})
                                     for key in ("Run", "Experiment", "Sample", "BioSample", "Submission")},
        "populated_ena_collection_dates": sum(bool(row["collection_date"].strip()) for row in european.values()),
        "populated_ncbi_subject_ids": sum(bool(row["Subject_ID"].strip()) for row in ncbi.values()),
        "populated_ncbi_library_names": sum(bool(row["LibraryName"].strip()) for row in ncbi.values()),
        "ena_first_public_dates": dict(Counter(row["first_public"] for row in european.values())),
        "ncbi_distinct_release_timestamps": len({row["ReleaseDate"] for row in ncbi.values()}),
        "ncbi_distinct_load_timestamps": len({row["LoadDate"] for row in ncbi.values()}),
        "scope": "The archival identifiers link libraries and sequencing records. Independent biological acquisition groups and final Figure 4 pair membership still require sample-level provenance.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("soft", type=Path, help="GEO family SOFT archive")
    parser.add_argument("runinfo", type=Path, help="NCBI RunInfo CSV")
    parser.add_argument("ena", type=Path, help="ENA read-run report TSV")
    args = parser.parse_args()
    print(json.dumps(audit(args.soft, args.runinfo, args.ena), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

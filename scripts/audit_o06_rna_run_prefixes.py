"""Compare published O06 cell identifiers across bounded public read prefixes."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from tarfile import open as open_tar
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zlib

GEO_SHA256 = "84d9494cc8bc452e0ec84f230546c8c71a90f6d7939da70a3377b493174bb1a0"
RUNS = {"SRR18735447", "SRR18735448", "SRR18735449", "SRR18735450"}
EXPERIMENT = "SRX14835578"
SAMPLE = "SAMN27548468"
PREFIX_BYTES = 2 * 1024 * 1024
PAIRED_LABELS_SHA256 = "22454fcb327fb61bc8684c2492a57a992722316103961b5a6d39f69834d7ff54"
FIELDS = ("run_accession", "experiment_accession", "sample_accession",
          "library_layout", "read_count", "fastq_ftp", "fastq_bytes", "submitted_ftp")


def tracing_rna_barcodes(path):
    if sha256(path.read_bytes()).hexdigest() != GEO_SHA256:
        raise ValueError("Unexpected O06 GEO release")
    with open_tar(path) as archive:
        member, = [m for m in archive.getmembers() if m.name.endswith("_Tracing_RNA_barcodes.tsv.gz")]
        with archive.extractfile(member) as stream:
            labels = gzip.decompress(stream.read()).splitlines()
    if any(not re.fullmatch(rb"[ACGT]{16}-1", label) for label in labels):
        raise ValueError("Unexpected O06 published RNA barcode format")
    ids = {label[:-2] for label in labels}
    if len(ids) != len(labels):
        raise ValueError("Duplicate published O06 RNA cell barcode")
    return ids


def range_prefix(url, file_bytes):
    destination = urlparse(url)
    if destination.scheme != "https" or destination.hostname != "ftp.sra.ebi.ac.uk":
        raise ValueError("Unexpected ENA FASTQ endpoint")
    headers = {"Range": f"bytes=0-{PREFIX_BYTES - 1}", "Accept-Encoding": "identity"}
    with urlopen(Request(url, headers=headers), timeout=25) as response:
        content_range = f"bytes 0-{PREFIX_BYTES - 1}/{file_bytes}"
        if response.geturl() != url or response.status != 206 or response.headers.get("Content-Range") != content_range:
            raise ValueError(f"ENA did not serve the requested bounded prefix: {response.status}")
        prefix = response.read(PREFIX_BYTES + 1)
    if len(prefix) != PREFIX_BYTES:
        raise ValueError("Unexpected compressed prefix length")
    return prefix


def run_barcodes(prefix, known):
    decoded = zlib.decompressobj(wbits=31).decompress(prefix, max_length=50 * 1024 * 1024)
    lines = decoded.split(b"\n")
    complete = (len(lines) - 1) // 4
    seen = Counter()
    lengths = Counter()
    for i in range(0, complete * 4, 4):
        header, sequence, separator, qualities = lines[i:i + 4]
        if not header.startswith(b"@") or not separator.startswith(b"+") or len(sequence) != len(qualities):
            raise ValueError("Invalid ENA FASTQ record in prefix")
        lengths[len(sequence)] += 1
        cell_id = sequence[:16]
        if cell_id in known:
            seen[cell_id] += 1
    if not seen:
        raise ValueError("No published cell identifiers matched in this read prefix")
    return {
        "complete_reads_sampled": complete,
        "read_length_counts": dict(sorted(lengths.items())),
        "reads_matching_published_cells": sum(seen.values()),
        "distinct_published_cells_observed": len(seen),
    }, set(seen)


def audit(inventory, geo, paired_labels):
    with inventory.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("Unexpected ENA inventory schema")
        rows = {row["run_accession"]: row for row in reader}
    if rows.keys() != RUNS:
        raise ValueError("ENA inventory differs from the four published Tracing RNA runs")
    known = tracing_rna_barcodes(geo)
    if sha256(paired_labels.read_bytes()).hexdigest() != PAIRED_LABELS_SHA256:
        raise ValueError("Unexpected published two-window label crosswalk")
    with paired_labels.open(encoding="utf-8", newline="") as stream:
        paired = {row["tracing_barcode"].encode("ascii") for row in csv.DictReader(stream)}
    if len(paired) != 2965 or not paired <= known:
        raise ValueError("Unexpected row set in the two-window label crosswalk")
    observed, counts = {}, {}
    for run, row in sorted(rows.items()):
        if (row["experiment_accession"], row["sample_accession"], row["library_layout"]) != (
            EXPERIMENT, SAMPLE, "PAIRED"
        ):
            raise ValueError("ENA run differs from the tracing RNA library")
        urls = row["fastq_ftp"].split(";")
        file_sizes = row["fastq_bytes"].split(";")
        (remote, size), = [(url, n) for url, n in zip(urls, file_sizes, strict=True)
                           if url.endswith(f"/{run}_1.fastq.gz")]
        url = f"https://{remote}"
        prefix = range_prefix(url, int(size))
        count, identities = run_barcodes(prefix, known)
        counts[run] = {
            "read_1_url": url,
            "whole_archive_bytes": int(size),
            "range_bytes": [0, PREFIX_BYTES - 1],
            "compressed_prefix_sha256": sha256(prefix).hexdigest(),
            **count,
        }
        observed[run] = identities
    shared = set.intersection(*observed.values())
    return {
        "source": "O06",
        "geo_sha256": GEO_SHA256,
        "samn": SAMPLE,
        "srx": EXPERIMENT,
        "published_rna_cell_count": len(known),
        "counts_by_run": counts,
        "shared_cell_counts_by_run_pair": {
            f"{left}__{right}": len(observed[left] & observed[right])
            for left, right in combinations(sorted(observed), 2)
        },
        "shared_published_cells_in_all_four_run_prefixes": len(shared),
        "shared_published_two_window_cells_in_all_four_run_prefixes": len(shared & paired),
        "published_two_window_cell_count": len(paired),
        "published_two_window_labels_sha256": PAIRED_LABELS_SHA256,
        "scope": (
            "This audit samples an initial bounded range of each read 1 archive and reports "
            "aggregate matches to published cell identifiers. Counts are lower bounds for "
            "the four complete archives. Barcode strings and reads are not retained."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("geo", type=Path)
    p.add_argument("paired_labels", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    result = audit(args.inventory, args.geo, args.paired_labels)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print({key: value for key, value in result.items() if key.startswith("shared_")})


if __name__ == "__main__":
    main()

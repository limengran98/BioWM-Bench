"""Compare the linked-workbook cache in S11 Figure 4 with the published cells."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile


SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"s": SHEET}
ARCHIVE_SHA256 = "10c1e8232bb64c86ffe0bf5658e37b6d6887505b2dac0c3cb52677e2276803da"
ARTICLE = "https://link.springer.com/article/10.15252/msb.20156458"
FIGURE4 = ("https://static-content.springer.com/esm/art%3A10.15252%2Fmsb.20156458/MediaObjects/"
           "44320_2015_BFMSB156458_MOESM10_ESM.zip")


def cells(elements, shared):
    values = {}
    for cell in elements:
        value = cell.find("s:v", NS)
        if value is None:
            continue
        address, kind = cell.attrib["r"], cell.get("t", "n")
        if address in values:
            raise ValueError(f"Repeated workbook cell {address}")
        if kind == "s":
            values[address] = shared[int(value.text)]
        else:
            values[address] = Decimal(value.text) if kind == "n" else value.text
    return values


def audit(archive):
    archive_bytes = archive.read_bytes()
    if sha256(archive_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("S11 Figure 4 differs from the pinned publisher package")
    with ZipFile(BytesIO(archive_bytes)) as release:
        member, = (name for name in release.namelist() if name.endswith(".xlsx"))
        workbook_bytes = release.read(member)
    with ZipFile(BytesIO(workbook_bytes)) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        relationships = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        paths = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        sheets = {sheet.attrib["name"]: sheet for sheet in workbook.findall("s:sheets/s:sheet", NS)}
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(text.text or "" for text in item.findall(".//s:t", NS)) for item in strings]
        link_path = "xl/externalLinks/externalLink1.xml"
        link = book.read(link_path)
        cache = ET.fromstring(link)
        pointer, = ET.fromstring(book.read("xl/externalLinks/_rels/externalLink1.xml.rels"))
        target = unquote(urlsplit(pointer.attrib["Target"]).path).replace("\\", "/")
        names = [sheet.attrib["val"] for sheet in cache.findall(".//s:sheetName", NS)]
        cached_sheets = []
        for sheet in cache.findall(".//s:sheetData", NS):
            entries = cells(sheet.findall(".//s:cell", NS), ())
            if not entries:
                continue
            name = names[int(sheet.attrib["sheetId"])]
            sheet_path = paths[sheets[name].attrib[f"{{{REL}}}id"]]
            published = ET.fromstring(book.read(f"xl/{sheet_path}"))
            compared = cells(published.findall(".//s:c", NS), shared)
            sample_ids = [value for address, value in entries.items()
                          if re.fullmatch(r"[A-Z]+1", address) and address != "A1" and isinstance(value, str)]
            numeric = [address for address, value in entries.items() if isinstance(value, Decimal)]
            times = [address for address in numeric if address.rstrip("0123456789") == "A"]
            mismatches = sorted(address for address, value in entries.items() if value != compared.get(address))
            cached_sheets.append({"sheet_index_in_link": int(sheet.attrib["sheetId"]), "header_labels": len(sample_ids),
                                  "distinct_header_labels": len(set(sample_ids)),
                                  "numeric_cells": len(numeric), "numeric_time_cells": len(times),
                                  "cached_cells": len(entries), "same_value_same_coordinate": len(entries) - len(mismatches),
                                  "different_or_missing_published_cells": mismatches})
    return {"source": "S11", "task": "A1", "article": ARTICLE, "figure4_publisher_archive": FIGURE4,
            "archive_sha256": ARCHIVE_SHA256, "workbook_member": member, "workbook_sha256": sha256(workbook_bytes).hexdigest(),
            "published_worksheet_states": dict(Counter(sheet.get("state", "visible") for sheet in sheets.values())),
            "cached_link_part": link_path, "external_cache_sha256": sha256(link).hexdigest(),
            "linked_workbook_filename": PurePosixPath(target).name, "worksheet_names_in_link": len(names),
            "nonempty_cached_sheets": cached_sheets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Pinned S11 Figure 4 publisher ZIP")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

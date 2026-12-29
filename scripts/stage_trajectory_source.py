"""Construct a local acquisition tree for external A/D scoring from authorized files.

Run from the checkout. Files are referenced by symlink and never uploaded.
"""
import argparse
import hashlib
import json
from pathlib import Path

from biowm.external_benchmark import new_directory, panel_specs, read_json, sha256
from biowm.registry import DEFAULT_CONFIG_DIR


# The two eLife workbooks have no publisher checksums in acquisition.json.
# Pin the exact files used for the fold validation in docs/trajectory-validation.csv.
WORKBOOK_SHA256 = {
    "elife-82017-data1-v2.xlsx": "44a83aa6ea9aea5c8f80374e3e1d2f3b27d4890d70728359ee95c6a4afa8524c",
    "elife-82017-data2-v2.xlsx": "f6cce0048da3a886c1ecabcbba02f62e7020de69a1379033ba31a4db097df78f",
}


def receipt(destination, record):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def record_file(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Missing file or wrong byte count: {path}")
    checksum = entry["upstream_checksum"]
    digest = sha256(path)
    if path.name in WORKBOOK_SHA256 and digest != WORKBOOK_SHA256[path.name]:
        raise ValueError(f"Workbook differs from the verified M03 release: {path}")
    if checksum:
        kind, expected = checksum.split(":")
        if kind == "sha256":
            observed = digest
        elif kind == "md5":
            # Upstream distribution check only. Also record the local SHA-256.
            md5 = hashlib.md5(usedforsecurity=False)
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    md5.update(block)
            observed = md5.hexdigest()
        else:
            raise ValueError(f"Unsupported upstream checksum for {path}")
        if observed != expected:
            raise ValueError(f"Upstream checksum mismatch: {path}")
    return dict(file=path.name, path=str(path), bytes=entry["bytes"], upstream_url=entry["url"], sha256=digest)


def cancer_members(raw, store, manifests):
    """S09 uses the same three prefilter files as the paired protein task."""
    spec = panel_specs()["S09"]["A3"]
    # Published member checksums and audited complete-track counts.
    complete = (36797, 53384, 52558)
    for fold, detail in spec["folds"].items():
        name = f"d{fold}.mat"
        member = "cancerdata/" + name
        path = raw / name
        if path.stat().st_size != detail["bytes"] or sha256(path) != detail["sha256"]:
            raise ValueError(f"Expected the original S09 member {member}")
        audit = store / "source-audit"
        target = audit / "S09-recovered-members/Data_files" / member
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path)
        receipt(audit / "S09-upstream/Data_files-members/cancerdata" / f"d{fold}.receipt.json",
                dict(source_id="S09", member=member, archive="Data_files.zip", upstream_url=spec["archive"]["url"],
                     bytes=detail["bytes"], sha256=detail["sha256"], published_archive_md5="6a326ae201dd50b9fda8454b613d1156"))
        wells = [dict(well=w, tracks=n) for w, n, m in detail["wells"]]
        prefix = sum(m for w, n, m in detail["wells"])
        counts = dict(tracks=sum(w["tracks"] for w in wells), contiguous_151_frame_prefix=prefix,
                      complete_190_frames=complete[int(fold)-1],
                      eligible_prefix_missing_final_frame=prefix-complete[int(fold)-1])
        empty = sorted(set(range(1, 97)) - {w["well"] for w in wells})
        receipt(manifests / f"S09.cancer-prefilter.d{fold}.audit.json",
                dict(source_id="S09", replicate=int(fold), frames=190, member_sha256=detail["sha256"],
                     counts=counts, present_wells=len(wells), empty_wells=empty, wells=wells))
    return [dict(file="Data_files.zip", upstream_url=spec["archive"]["url"], members_only=True)]


def build(source, raw, output):
    raw = raw.resolve(strict=True)
    plan = read_json(DEFAULT_CONFIG_DIR / "acquisition.json")["sources"][source]
    with new_directory(output) as staging:
        payload = staging / "payload"
        manifests = payload / "data/manifests"
        if source == "S09":
            rows = cancer_members(raw, staging, manifests)
        else:
            rows = [record_file(raw / f["name"], f) for f in plan["files"]]
            folder = payload / "data/raw" / source
            folder.parent.mkdir(parents=True, exist_ok=True)
            folder.symlink_to(raw, target_is_directory=True)
        receipt(manifests / f"{source}.json", dict(source_id=source, acquisition_status="acquired",
                                                 planned_files=len(rows), verified_files=len(rows), files=rows))
    return output / "payload"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sources = [s for s, entries in panel_specs().items() if entries.get("A1", {}).get("preparation") == "trajectory"]
    parser.add_argument("--source", required=True, choices=sorted(sources))
    parser.add_argument("--raw", type=Path, required=True, help="Directory of original source files")
    parser.add_argument("--output", type=Path, required=True, help="Fresh local staging directory")
    args = parser.parse_args()
    print(build(args.source, args.raw, args.output))

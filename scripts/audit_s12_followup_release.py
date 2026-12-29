"""Inventory the numeric trajectories published with the S12 follow-up study."""

import argparse
from collections import Counter
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


REPOSITORY = "https://github.com/Mathiasheltberg/GeneticResonanceInp53_CellSystems"
COMMIT = "afbe877b16527e4a976e418c3fa98e4c610bcb9b"
TABLES = {
    "Figure2/Nutlin_1uM.txt": "9856ebfa448466a7fde596a65317d663b44d2560",
    "Figure3/2_5h_AllCells.txt": "c9fbf4fd4b67005058fa5e63784fa20eb492cca8",
    "Figure3/4h_AllCells.txt": "6d91dc31450c37832b7a581a7353ad12d116f570",
    "Figure3/5_5h_AllCells.txt": "d19fa7c77be7da0c1584aaf6e50968d8467e8aad",
    "Figure3/7h_AllCells.txt": "760d60d313693f6a9f9d491a914ee32c34c06a1d",
    "Figure3/11h_AllCells.txt": "1bb14165fbadd55b4de2cb1d425322b3c5026b5c",
}
NOTEBOOKS = {
    "Figure2/MakeFinalFigure_SingleTraces.ipynb": "ce16abac60fb92d1139fb0f51ce4541c565ac356",
    "Figure3/Figure3_ToTun.ipynb": "73c49c7c0689e2903e302af1a93942a3269c8f0e",
}


def read_blob(root, name, expected):
    data = (root / name).read_bytes()
    header = f"blob {len(data)}\0".encode()
    if sha1(header + data, usedforsecurity=False).hexdigest() != expected:
        raise ValueError(f"Git blob differs from the pinned public release: {name}")
    return data


def audit(root):
    readers = {}
    for name, digest in NOTEBOOKS.items():
        data = read_blob(root, name, digest)
        figure = Path(name).parent.name
        sources = ["".join(cell["source"]) for cell in json.loads(data)["cells"]]
        consumed = [table for table in TABLES if Path(table).parent.name == figure]
        if any(not any(Path(table).name in source for source in sources) for table in consumed):
            raise ValueError(f"Published notebook does not name the expected tables: {name}")
        readers[name] = {"git_blob_sha1": digest, "referenced_tables": consumed}

    tables = {}
    for name, digest in TABLES.items():
        data = read_blob(root, name, digest)
        matrix = np.loadtxt(BytesIO(data), delimiter="," if name.startswith("Figure2/") else None, ndmin=2)
        finite = np.isfinite(matrix)
        measured = Counter(finite.sum(axis=1).tolist())
        rows = {tuple(value if present else None for value, present in zip(row, mask))
                for row, mask in zip(matrix, finite)}
        tables[name] = {
            "git_blob_sha1": digest,
            "sha256": sha256(data).hexdigest(),
            "bytes": len(data),
            "trajectory_rows": matrix.shape[0],
            "sample_columns": matrix.shape[1],
            "finite_measurements": int(finite.sum()),
            "nonfinite_measurements": int(matrix.size - finite.sum()),
            "rows_by_finite_measurement_count": dict(sorted(measured.items())),
            "duplicate_rows_within_table": matrix.shape[0] - len(rows),
        }

    return {
        "source": "S12",
        "followup_release": f"{REPOSITORY}/tree/{COMMIT}/DataToUpload",
        "original_paper": "https://doi.org/10.1016/j.cels.2024.09.001",
        "followup_paper": "https://doi.org/10.1016/j.cels.2025.101514",
        "original_software": "https://zenodo.org/records/13338246",
        "tables": tables,
        "published_readers": readers,
        "trajectory_rows": sum(table["trajectory_rows"] for table in tables.values()),
        "finite_measurements": sum(table["finite_measurements"] for table in tables.values()),
        "original_matrix_eligibility": (
            "The follow-up paper identifies the released measurements as its separate study at basal steady state. "
            "The matrices provide no per-row acquisition identifiers. The original experiment needs its measured "
            "trajectories, condition and clock mapping, and independent acquisition membership."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="DataToUpload from the pinned follow-up commit")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))


if __name__ == "__main__":
    main()

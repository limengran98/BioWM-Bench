"""Inspect the M09 numeric release and the linked CellDissect examples."""

import argparse
from collections import Counter
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import h5py
from scipy.io import whosmat


PAPER_COMMIT = "a2eae065cd31b68de58fa4523d5e97295b35dbb3"
PROTOCOL_COMMIT = "b2dadda29aa0f551cf20b16fb7768cb738de4253"
PAPER_REPO = "https://github.com/neuertlab/Jashnsaz_iScience_2020"
PROTOCOL_REPO = "https://github.com/neuertlab/Jashnsaz_STARProtocols_2021"
PAPER_FILES = {
    "FisherInformationMatrix-sim_data.mat": (
        "Jashnsaz_et_al_dir03_FisherInformationMatrix/Models_TrueParams_simData/sim_data.mat",
        "4477ed8bd8143c63256240f6967d544a3457f5bf", "simulated input-response profiles",
    ),
    "FisherInformationMatrix-RESULTS.mat": (
        "Jashnsaz_et_al_dir03_FisherInformationMatrix/RESULTS.mat",
        "acb5c0c39c784dc6a33c5950ffeb904faca5d42f", "Fisher information and experiment selection outputs",
    ),
    "Bayesian-sim_data.mat": (
        "Jashnsaz_et_al_dir04_Bayesian/Models_TrueParams_simData/sim_data.mat",
        "47d20d9eb1daf8e335b270d9d665451c88b0ba5f", "simulated profiles for Bayesian fits",
    ),
}
NOTEBOOK_PATH = "Jashnsaz_et_al_dir08_3node_model/Jashnsaz_et_al_3node_model.ipynb"
NOTEBOOK_BLOB = "b84a0cd2a2fb9a1afa3d35980e65354882fb86c5"
OSF_DIGESTS = {
    "CellDissect_codes.zip": "08e96205128e706e9951b96689ffd3cfff70b8b8c4402be951acf69a1914e775",
    "CellDissect-manual.docx": "59d20d31f4284676e95214c5b14daedfbe3906859cfc10148ef0474639714799",
}


def checked_blob(path, expected):
    data = path.read_bytes()
    digest = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} differs from the pinned Git blob")
    return data, {"bytes": len(data), "sha256": sha256(data).hexdigest(), "git_blob": digest}


def mat_variables(data):
    stream = BytesIO(data)
    try:
        variables = whosmat(stream)
    except NotImplementedError:
        stream.seek(0)
        with h5py.File(stream, "r") as file:
            return {name: {"storage_shape": list(value.shape), "type": str(value.dtype)}
                    for name, value in file.items() if isinstance(value, h5py.Dataset)}
    return {name: {"shape": list(shape), "type": dtype} for name, shape, dtype in variables}


def cell_dissection(folder):
    for name, expected in OSF_DIGESTS.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the OSF release")

    with ZipFile(folder / "CellDissect_codes.zip") as archive:
        invalid = archive.testzip()
        if invalid:
            raise ValueError(f"OSF archive CRC differs for {invalid}")
        members = [item for item in archive.infolist() if not item.is_dir()]
        examples = {item.filename: {"bytes": item.file_size, "variables": mat_variables(archive.read(item))}
                    for item in members if item.filename.startswith(("GUI Code/", "test/"))
                    and item.filename.endswith(".mat")}
    return {
        "url": "https://osf.io/kwbe6/",
        "release_sha256": OSF_DIGESTS,
        "archive_files_by_suffix": dict(sorted(Counter(
            PurePosixPath(item.filename).suffix.lower() for item in members).items())),
        "example_files": examples,
        "scope": "Example nuclear or cell images, label planes, and segmentation statistics. The example variables lack the recording clock and links to M09 stimulus programs and experimental batches.",
    }


def audit(folder):
    files = {}
    for name, (url_path, blob, scope) in PAPER_FILES.items():
        data, evidence = checked_blob(folder / name, blob)
        files[url_path] = {**evidence, "variables": mat_variables(data), "scope": scope}

    data, notebook = checked_blob(folder / "protocol-3node.ipynb", NOTEBOOK_BLOB)
    cells = json.loads(data)["cells"]
    simulation_cells = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            if "pd.DataFrame({'Time': t})" in source and "odeint(model,S0,t) + noise" in source:
                simulation_cells.append(index)
    if len(simulation_cells) != 2:
        raise ValueError("The expected simulated training and test tables were not found")

    return {
        "source": "M09",
        "paper": "https://doi.org/10.1016/j.isci.2020.101565",
        "paper_tree": f"{PAPER_REPO}/tree/{PAPER_COMMIT}",
        "matlab_files": files,
        "protocol_notebook": {**notebook, "url": f"{PROTOCOL_REPO}/blob/{PROTOCOL_COMMIT}/{NOTEBOOK_PATH}",
                              "code_cells": sum(cell["cell_type"] == "code" for cell in cells),
                              "simulated_training_and_test_cells_zero_based": simulation_cells},
        "osf_software": cell_dissection(folder),
        "benchmark_status": "Measured single-cell time series and matched program, clock and acquisition identities remain unlocated in the inspected release components.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the pinned author releases")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

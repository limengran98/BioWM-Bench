"""Build fold-specific model inputs, staged observations and separate scoring labels."""
import json
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from .external_benchmark import new_directory, sha256


def unpack_panel(spec):
    source, task = spec["source_id"], spec["paper_task"]
    path = Path(__file__).with_name("panels") / spec["panel"]["file"]
    if sha256(path) != spec["panel"]["sha256"]:
        raise ValueError(f"{source}: packaged panel checksum mismatch")
    with np.load(path, allow_pickle=False) as raw:
        for fold in spec["folds"]:
            prefix = fold + "_"
            data = {k[len(prefix):]: raw[k] for k in raw if k.startswith(prefix)}
            if task == "B":
                n = len(data["test_well"])
                train = {k[6:]: v for k, v in data.items() if k.startswith("train_")}
                inputs = dict(id=np.arange(n), initial=data["test_initial"].reshape(n, 128, 3),
                              hours=data["test_hours"], well=data["test_well"],
                              features=data["features"], scale=data["scale"])
                labels = dict(future=data["test_future"], size=data["test_future_size"])
                extra = {"train": train}
            elif task == "H":
                training = data.pop("training")
                train = {k: v[training] for k, v in data.items()}
                labels = {k: data.pop(k)[~training] for k in ("hits", "peaks")}
                inputs = {k: v[~training] for k, v in data.items()}
                inputs["id"] = np.arange(len(inputs["unit"]))
                extra = {"train": train}
            else:
                inputs = dict(id=data["group"], genes=data["genes"], fit=data["fit"],
                              controls=data["query_controls"])
                labels = {"query": data["query"]}
                extra = {}
                if task == "E":
                    extra["reveal-1"] = {"support": data["support"], "controls": data["support_controls"]}
                elif task == "F":
                    inputs.update(retention_fit=data["retention_fit"], retention_controls=data["retention_controls"])
                    labels["retention"] = data["retention"]
                    for step in (1, 2):
                        key = f"feedback_{step}"
                        extra[f"reveal-{step}"] = {"feedback": data[key], "controls": data[key + "_controls"]}
                else:
                    for step in (1, 2):
                        key = f"feedback_{step}"
                        labels[key + "_controls"] = data[key + "_controls"]
                        labels[key] = data[key]
            yield fold, {"inputs": inputs, "labels": dict(id=inputs["id"], **labels), **extra}


def protein_folds(spec, archive, work):
    """Use only the three pinned prefilter files. Never extract arbitrary ZIP paths."""
    from .s09_paired import read_paired

    entry = spec["archive"]
    if archive is None:
        from .external_prepare import download_archive
        archive = work / entry["file"]
        download_archive(archive, entry)
    if not archive.is_dir():
        if archive.stat().st_size != entry["bytes"] or sha256(archive) != entry["sha256"]:
            raise ValueError("Expected the pinned S09 Data_files.zip archive")
        with ZipFile(archive) as data:
            for fold, proof in spec["folds"].items():
                key = f"cancerdata/d{fold}.mat"
                if data.getinfo(key).file_size != proof["bytes"]:
                    raise ValueError(f"Invalid size for {key}")
                with data.open(key) as src, (work / f"d{fold}.mat").open("xb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
        archive = work
    columns = spec["marker_columns"]
    groups = {}
    for fold, proof in spec["folds"].items():
        path = archive / f"d{fold}.mat"
        if path.stat().st_size != proof["bytes"] or sha256(path) != proof["sha256"]:
            raise ValueError(f"Wrong S09 member: {path.name}")
        audit = {"replicate": int(fold), "wells": [
            dict(well=w, tracks=n, contiguous_151_frame_prefix=m) for w, n, m in proof["wells"]]}
        groups[fold], _ = read_paired(SimpleNamespace(local_path=path), audit, columns, full_history=True)
    for fold, test in groups.items():
        train = [g for k, g in groups.items() if k != fold]
        targets = np.concatenate([g.targets for g in train])
        q1, center, q3 = np.nanquantile(targets, (0.25, 0.5, 0.75), axis=0)
        scale = (q3 - q1) / (2 * NormalDist().inv_cdf(0.75))
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid S09 training scale")
        ids = np.arange(len(test.wells))
        yield fold, {
            "train": dict(history=np.concatenate([g.features for g in train]), target=targets,
                          replicate=np.repeat([g.id for g in train], [len(g.wells) for g in train]),
                          well=np.concatenate([g.wells for g in train])),
            "inputs": dict(id=ids, history=test.features, well=test.wells, markers=[c[0] for c in columns],
                           center=center, scale=scale),
            "labels": dict(id=ids, target=test.targets),
        }


def prepare_panel(spec, archive, output):
    import tempfile

    with new_directory(output) as staging, tempfile.TemporaryDirectory(dir=staging.parent) as work:
        rows = unpack_panel(spec) if "panel" in spec else protein_folds(spec, archive, Path(work))
        files = {}
        for fold, views in rows:
            folder = staging / f"fold-{fold}"
            folder.mkdir()
            for name, values in views.items():
                path = folder / (name + ".npz")
                np.savez(path, **values)
                files[path.relative_to(staging).as_posix()] = sha256(path)
        (staging / "manifest.json").write_text(json.dumps({"release": spec, "files": files}, indent=2) + "\n")

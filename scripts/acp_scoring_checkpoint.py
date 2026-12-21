"""Keep a fitted ACP fold and its random state until its score is registered."""

from hashlib import sha256
import os
import random

import numpy as np
import torch


def binding(output, source, method, fold, seed, batch_size, windows):
    hashes = {name: sha256((output / name).read_bytes()).hexdigest()
              for name in ("run-spec.json", "runtime-lock.json")}
    return {"version": 1, "source": source, "method": method, "fold": fold, "seed": seed,
            "batch_size": batch_size, "training_windows": windows, **hashes}


def save(path, provenance, model, device):
    if device.type != "cuda":
        raise ValueError("ACP post-fit checkpoints require a CUDA scoring device")
    np_state = np.random.get_state()
    weights = model.state_dict()
    for name, value in weights.items():
        weights[name] = value.detach().cpu()
    payload = {
        "binding": provenance, "weights": weights,
        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device), "python_rng": random.getstate(),
        "numpy_rng": (np_state[0], np_state[1].tolist(), *np_state[2:]),
    }
    temporary = path.with_suffix(".pt.tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def restore(path, provenance, model, device):
    if not path.is_file():
        return False
    if device.type != "cuda":
        raise ValueError("ACP post-fit checkpoints require a CUDA scoring device")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["binding"] != provenance:
        raise ValueError(f"ACP post-fit checkpoint does not match the frozen fold at {path}")
    model.load_state_dict(payload["weights"], strict=True)
    name, array, position, gaussian, cached = payload["numpy_rng"]
    np.random.set_state((name, np.asarray(array, dtype=np.uint32), position, gaussian, cached))
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["cpu_rng"])
    torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return True

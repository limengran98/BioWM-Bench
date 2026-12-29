"""CellFlow 0.0.10 adapter for paired populations in a single pilot fold."""

import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _matrix(x, d):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != d or not np.isfinite(x).all():
        raise ValueError(f"Expected a nonempty finite cell matrix with {d} columns")
    return x


def fit(pairs, steps, batch, seed, width, out):
    """Fit from (source, target, numeric condition) groups. Return predict(source, cov)."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import anndata as ad
    import jax
    import optax
    import pandas as pd
    from cellflow.model import CellFlow
    from flax import serialization

    steps, batch, seed, width = map(int, (steps, batch, seed, width))
    if not pairs or min(steps, batch, width) < 1:
        raise ValueError("Provide training pairs and positive steps, batch and width")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    device = jax.devices("gpu")[0]
    d = pairs[0][0].shape[1]
    covs = np.asarray([c for _, _, c in pairs], dtype=np.float32)
    if covs.ndim != 2 or covs.shape[1] < 2 or not np.isfinite(covs).all():
        raise ValueError("Expected finite covariates starting with source and target time")
    keep = np.flatnonzero(np.ptp(covs, axis=0) > 0)
    # Only the training fold determines the time scales. Do not clip future time.
    minimum = covs[:, keep].min(axis=0)
    span = np.ptp(covs[:, keep], axis=0)
    cov_dim = covs.shape[1]
    keys = [f"v{i:04d}" for i in keep]

    def encode(c):
        c = np.asarray(c, dtype=np.float32)
        if c.shape != (cov_dim,) or not np.isfinite(c).all():
            raise ValueError(f"Expected {cov_dim} finite condition values")
        return dict(zip(keys, (c[keep] - minimum) / span, strict=True))

    # One always-present primary token plus linked numeric coordinates. This
    # prevents a zero-time vector from being masked, even for a single condition.
    groups = {name: [name] for name in ["transition", *keys]}
    blocks, frames = [], []
    for i, (source, target, c) in enumerate(pairs):
        blocks.extend((_matrix(source, d), _matrix(target, d)))
        ctrl = np.arange(len(source) + len(target)) < len(source)
        frames.append(pd.DataFrame({
            "pair_id": i, "control": ctrl, "transition": (~ctrl).astype(np.float32),
            **encode(c),
        }))
    obs = pd.concat(frames, ignore_index=True)
    obs.index = obs.index.astype(str)
    training = ad.AnnData(X=np.concatenate(blocks), obs=obs)
    lr = 1e-3
    dims = (width, width)
    freq = min(64, max(4, width // 2 * 2))
    with jax.default_device(device):
        model = CellFlow(training, solver="otfm")
        model.prepare_data(sample_rep="X", control_key="control",
                           perturbation_covariates=groups, split_covariates=["pair_id"])
        model.prepare_model(
            pooling="mean", layers_before_pool=(), layers_after_pool=(),
            condition_embedding_dim=width, cond_output_dropout=0.0,
            time_freqs=freq, time_encoder_dims=dims, hidden_dims=dims, decoder_dims=dims,
            conditioning_kwargs={}, optimizer=optax.adam(lr), seed=seed,
        )
        model.train(num_iterations=steps, batch_size=batch, valid_freq=steps + 1)
        loss = np.asarray(model.trainer.training_logs["loss"], dtype=float)
        if len(loss) != steps or not np.isfinite(loss).all():
            raise FloatingPointError("Incomplete or nonfinite CellFlow loss history")
        params = jax.device_get(model.solver.vf_state_inference.params)
        if not all(np.isfinite(a).all() for a in jax.tree.leaves(params)):
            raise FloatingPointError("Nonfinite CellFlow parameters")
        (out / "cellflow_params.msgpack").write_bytes(serialization.to_bytes(params))
    log = {
        "versions": {k: version(k) for k in ("cellflow-tools", "jax", "optax", "flax")},
        "device": str(device), "steps": steps, "batch": batch, "seed": seed,
        "trainer_sampler_seed": 0, "width": width, "time_freqs": freq,
        "optimizer": "adam", "lr": lr, "solver": "otfm", "pooling": "mean",
        "features": d, "pairs": len(pairs), "train_rows": len(obs),
        "cov_dim": cov_dim, "cov_kept": keep.tolist(), "cov_min": minimum.tolist(),
        "cov_span": span.tolist(), "loss_first": float(loss[0]),
        "loss_last": float(loss[-1]), "loss_tail_mean": float(loss[-20:].mean()),
        "elapsed_s": time.monotonic() - start,
    }
    (out / "cellflow_train.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    def predict(source, cov):
        x = _matrix(source, d)
        # The split key only matches the supplied control to the query. It is
        # never encoded as a condition or looked up in the training fold.
        q = {"pair_id": 0, "control": True, "transition": 1.0, **encode(cov)}
        source_obs = pd.DataFrame({"pair_id": 0, "control": True},
                                  index=pd.RangeIndex(len(x)).astype(str))
        query = ad.AnnData(X=x, obs=source_obs)
        with jax.default_device(device):
            result = model.predict(query, pd.DataFrame([q]), sample_rep="X")
            (values,) = result.values()
            pred = np.asarray(values, dtype=np.float32)
        if pred.shape != x.shape or not np.isfinite(pred).all():
            raise FloatingPointError(f"Invalid CellFlow prediction {pred.shape} for {x.shape}")
        return pred

    return predict

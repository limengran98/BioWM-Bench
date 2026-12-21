"""Fit the native MIOFlow drift on M04's unpaired, well-specific clocks."""

from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .m04_benchmark import FEATURES
from .m04_population import main
from .o02_benchmark import (GAGA_SETTINGS, MIOFLOW_MODEL, MIOFLOW_REVISION, MIOFLOW_TRAINING,
                            PCA_COMPONENTS, PHATE_SETTINGS)
from .prefix_models import runtime_lock


METHOD = "B10"
MANIFOLD_CELLS = 4096
DYNAMICS_EPOCHS = 1
ENERGY_WEIGHT = 0.01
ENERGY_STEPS = 10
GRAD_CLIP = 1.0


def runtime():
    from mioflow import mioflow

    if MIOFLOW_REVISION not in Path(mioflow.__file__).parts:
        raise ValueError("Use the pinned MIOFlow source revision")
    device, lock = runtime_lock(METHOD, "cuda")
    packages = ("pandas", "scipy", "scikit-learn", "phate", "graphtools", "POT", "torchdiffeq", "torchsde")
    lock["packages"].update({package: metadata.version(package) for package in packages})
    return device, lock


class WellIntervals:
    """Supply one independent draw per population to the upstream optimizer."""

    def __init__(self, cases, rng):
        self.cases = cases
        self.rng = rng

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        initial, target, elapsed = self.cases[index]
        count = min(len(initial), len(target), MIOFLOW_TRAINING["sample_size"])
        start = self.rng.choice(len(initial), count, replace=False)
        end = self.rng.choice(len(target), count, replace=False)
        return {"X_start": initial[start], "X_end": target[end], "t_start": 0.0, "t_end": elapsed}


class FluorescenceFlow(nn.Module):
    def __init__(self, gaga, pca, drift):
        super().__init__()
        self.gaga = gaga
        self.drift = drift
        self.register_buffer("projection", torch.from_numpy(pca.components_.copy()).float())
        self.register_buffer("feature_mean", torch.from_numpy(pca.mean_.copy()).float())
        self.register_buffer("input_mean", torch.from_numpy(gaga.input_scaler.mean_.copy()).float())
        self.register_buffer("input_scale", torch.from_numpy(gaga.input_scaler.scale_.copy()).float())
        self.register_buffer("latent_mean", torch.zeros(gaga.latent_dim))
        self.register_buffer("latent_scale", torch.ones(gaga.latent_dim))

    def encode(self, measurements):
        projected = (measurements - self.feature_mean) @ self.projection.T
        embedding = self.gaga.encode((projected - self.input_mean) / self.input_scale)
        return (embedding - self.latent_mean) / self.latent_scale

    def forward(self, initial, elapsed):
        from torchdiffeq import odeint

        self.drift.reset_momentum()
        path = odeint(self.drift, self.encode(initial), initial.new_tensor([0.0, elapsed]))
        projected = self.gaga.decode(path[-1] * self.latent_scale + self.latent_mean)
        return (projected * self.input_scale + self.input_mean) @ self.projection + self.feature_mean


def fit(train, device, seed, *, manifold_cells=MANIFOLD_CELLS):
    import phate
    from mioflow import train_mioflow
    from mioflow.core.models.ode_model import ODEFunc
    from mioflow.gaga import fit_gaga
    from sklearn.decomposition import PCA

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    collection = np.concatenate([values for source, target, _ in train for values in (source, target)])
    selection = rng.choice(len(collection), manifold_cells, replace=False)
    geometry = collection[selection]
    pca = PCA(n_components=min(PCA_COMPONENTS, geometry.shape[1]), svd_solver="full").fit(geometry)
    projected = pca.transform(geometry)
    phate_coords = phate.PHATE(random_state=seed, **PHATE_SETTINGS).fit_transform(projected)
    settings = {**GAGA_SETTINGS, "device": str(device)}
    gaga = fit_gaga(projected, phate_coords, **settings).eval()
    drift = ODEFunc(input_dim=gaga.latent_dim, hidden_dim=MIOFLOW_MODEL["hidden_dim"])
    model = FluorescenceFlow(gaga, pca, drift).to(device)
    with torch.no_grad():
        embedded = model.encode(torch.from_numpy(geometry).to(device))
        model.latent_mean.copy_(embedded.mean(dim=0))
        model.latent_scale.copy_(embedded.std(dim=0, correction=0).clamp_min(1e-6))
        ordered = [train[index] for index in rng.permutation(len(train))]
        cases = [(model.encode(torch.from_numpy(source).to(device)),
                  model.encode(torch.from_numpy(target).to(device)), elapsed) for source, target, elapsed in ordered]

    # The upstream optimizer expects intervals, each with its own real elapsed time.
    # Keep each measured population pair separate when times coincide.
    history = train_mioflow(drift, WellIntervals(cases, rng), num_epochs=DYNAMICS_EPOCHS, batch_size=None,
                            learning_rate=MIOFLOW_TRAINING["learning_rate"], device=device,
                            lambda_energy=ENERGY_WEIGHT, energy_time_steps=ENERGY_STEPS, grad_clip=GRAD_CLIP)
    if not all(np.isfinite(values).all() for values in history.values()):
        raise ValueError("MIOFlow produced a nonfinite training history")
    return model.eval(), history


def predict(model, initial, elapsed, device):
    return model(torch.from_numpy(initial).to(device), elapsed)


if __name__ == "__main__":
    main(method=METHOD, method_file=__file__, runtime=runtime, fit=fit, predict=predict,
         parameters={"description": __doc__, "revision": MIOFLOW_REVISION, "hidden_dim": MIOFLOW_MODEL["hidden_dim"],
                     "embed_fit_cells": MANIFOLD_CELLS, "pca_components": len(FEATURES), "phate": PHATE_SETTINGS,
                     "gaga": {name: value for name, value in GAGA_SETTINGS.items() if name != "device"},
                     "training_schedule": "one shuffled pass over all permitted well/time pairs",
                     "sample_size": MIOFLOW_TRAINING["sample_size"], "epochs": DYNAMICS_EPOCHS,
                     "learning_rate": MIOFLOW_TRAINING["learning_rate"], "energy_weight": ENERGY_WEIGHT,
                     "energy_grid_steps": ENERGY_STEPS, "gradient_clip_norm": GRAD_CLIP})

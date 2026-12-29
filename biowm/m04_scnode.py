"""Adapt scNODE to M04 well-specific observation clocks and unpaired labels."""

from importlib import metadata
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

from .m04_population import main
from .o02_benchmark import SCNODE_REVISION, SCNODE_SETTINGS, SCNODE_TRAINING
from .prefix_models import runtime_lock


METHOD = "B09"
PRETRAIN_BATCH = 256
MAX_STEP_HOURS = 0.125
BLUR = 0.05
SCALING = 0.5
BETAS = (0.95, 0.99)


def runtime():
    from optim import running

    if SCNODE_REVISION not in Path(running.__file__).parts:
        raise ValueError("Use the pinned scNODE source revision")
    device, lock = runtime_lock(METHOD, "cuda")
    lock["packages"].update({name: metadata.version(name) for name in ("geomloss", "torchdiffeq", "scipy")})
    return device, lock


def encode(model, observations):
    center, scale = model.latent_encoder(observations)
    return center + torch.randn_like(center) * scale


def evolve(model, initial, elapsed):
    # Substeps integrate the ODE. Only the two measured endpoints contribute labels.
    steps = ceil(elapsed / MAX_STEP_HOURS)
    times = torch.linspace(0, elapsed, steps + 1, device=initial.device, dtype=initial.dtype)
    return model.diffeq_decoder(initial, times)[:, [0, -1], :]


def update(optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite scNODE population loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def fit(train, device, seed):
    from optim.loss_func import SinkhornLoss
    from optim.running import constructscNODEModel

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = constructscNODEModel(train[0][0].shape[1], **SCNODE_SETTINGS).to(device)
    settings = SCNODE_TRAINING
    reconstruction_data = np.concatenate([population for initial, target, _ in train for population in (initial, target)])
    vae_parameters = [*model.latent_encoder.parameters(), *model.obs_decoder.parameters()]
    initializer = torch.optim.Adam(vae_parameters, lr=settings["lr"], betas=BETAS)
    reconstruction_losses = []
    for _ in range(settings["pretrain_iters"]):
        indices = rng.choice(len(reconstruction_data), PRETRAIN_BATCH, replace=False)
        cells = torch.from_numpy(reconstruction_data[indices]).to(device)
        reconstruction = model.obs_decoder(encode(model, cells))
        reconstruction_losses.append(update(initializer, mse_loss(reconstruction, cells)))

    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], betas=BETAS)
    losses = []
    batch_size = settings["batch_size"]
    for index in rng.permutation(len(train)):
        initial, observed, elapsed = train[index]
        start = initial[rng.choice(len(initial), batch_size, replace=len(initial) < batch_size)]
        target = observed[rng.choice(len(observed), batch_size, replace=len(observed) < batch_size)]
        start_cells = torch.from_numpy(start).to(device)
        target_cells = torch.from_numpy(target).to(device)
        forward = evolve(model, encode(model, start_cells), elapsed)
        reconstructed = model.obs_decoder(forward)
        obs_loss = SinkhornLoss([start_cells, target_cells], reconstructed, blur=BLUR, scaling=SCALING)
        latent_loss = SinkhornLoss([encode(model, start_cells), encode(model, target_cells)],
                                   forward, blur=BLUR, scaling=SCALING)
        losses.append(update(optimizer, obs_loss + settings["latent_coeff"] * latent_loss))
    return model.eval(), {"reconstruction": reconstruction_losses, "dynamics": losses}


def predict(model, initial, elapsed, device):
    cells = torch.from_numpy(initial).to(device)
    return model.obs_decoder(evolve(model, encode(model, cells), elapsed)[:, -1, :])


if __name__ == "__main__":
    main(method=METHOD, method_file=__file__, runtime=runtime, fit=fit, predict=predict,
         parameters={"description": __doc__, "revision": SCNODE_REVISION, "architecture": SCNODE_SETTINGS,
                     "pretrain_iters": SCNODE_TRAINING["pretrain_iters"], "pretrain_batch": PRETRAIN_BATCH,
                     "latent_coefficient": SCNODE_TRAINING["latent_coeff"], "batch": SCNODE_TRAINING["batch_size"],
                     "learning_rate": SCNODE_TRAINING["lr"], "adam_betas": BETAS,
                     "dynamics_schedule": "one pass in a frozen shuffled order through all permitted well/time pairs",
                     "max_ode_step_hours": MAX_STEP_HOURS, "sinkhorn_blur": BLUR, "sinkhorn_scaling": SCALING})

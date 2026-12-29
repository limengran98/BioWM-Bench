"""Resume a S09 B07 fold at the next batch of the frozen trajectory fit."""

import os
from time import monotonic

import torch

from .bergen_benchmark import EPOCHS, STEP_SIZE
from .prefix_models import BATCH_SIZE
from .trajectory_models import ForecastWindow


def save_checkpoint(path, checkpoint):
    pending = path.with_suffix(".pt.tmp")
    with pending.open("wb") as stream:
        torch.save(checkpoint, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def fit_b07(model, window, labels, fold, seed, path, recipe, *, batch_size=BATCH_SIZE, interval=300):
    device = labels.device
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=STEP_SIZE)
    batches_per_epoch = (len(labels) + batch_size - 1) // batch_size
    planned = EPOCHS * batches_per_epoch
    identity = {**recipe, "fold": fold, "seed": seed, "windows": len(labels), "epochs": EPOCHS,
                "batch_size": batch_size, "learning_rate": STEP_SIZE}
    cursor, updates, elapsed = 0, 0, 0.0
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        cursor, updates, elapsed = state["cursor"], state["updates"], state["training_seconds"]
        if state["identity"] != identity or not 0 <= updates <= cursor <= planned:
            raise ValueError(f"S09 B07 training checkpoint disagrees with fold {fold}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"S09 B07 fold {fold} resuming after {cursor:,} batches and {updates:,} optimizer updates", flush=True)

    started = monotonic()
    deadline = started + interval

    def save(next_batch, status, now):
        seconds = elapsed + now - started
        save_checkpoint(path, {"identity": identity, "cursor": next_batch, "updates": updates,
                              "training_seconds": seconds, "model": model.state_dict(),
                              "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                              "cuda_rng": torch.cuda.get_rng_state(device)})
        print(f"S09 B07 fold {fold} {status}: {updates:,} optimizer updates, {planned:,} planned batches, "
              f"{seconds:.0f} training seconds", flush=True)

    for epoch in range(EPOCHS):
        # Recreate the original permutations, including for fully traversed epochs.
        order = torch.randperm(len(labels), generator=generator, device=device)
        epoch_start = epoch * batches_per_epoch
        if cursor >= epoch_start + batches_per_epoch:
            continue
        for batch, indexes in enumerate(order.split(batch_size), start=epoch_start):
            if batch < cursor:
                continue
            subset = ForecastWindow(window.observations[indexes], window.observed[indexes],
                                    window.actions[indexes], window.times)
            expected = labels[indexes]
            visible = expected.isfinite()
            if visible.any():
                forecast = model(subset)["point"]
                loss = (forecast[visible] - expected[visible]).square().mean()
                if not loss.isfinite():
                    raise ValueError("nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                updates += 1
            now = monotonic()
            if now >= deadline and batch + 1 < planned:
                save(batch + 1, "training", now)
                deadline = monotonic() + interval
    save(planned, "training finished", monotonic())

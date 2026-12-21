"""Fit and replay State on real-time unpaired M04 populations."""

import numpy as np
import torch

from .m04_benchmark import FEATURES
from .m04_population import main
from .o10_benchmark import LAYERS, METHOD, STATE_REVISION, WIDTH, make_state_model
from .population_state import BATCH, CELL_SET, LEARNING_RATE, STEPS, WEIGHT_DECAY, runtime


def fit(train, device, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_state_model(len(FEATURES), CELL_SET, 1, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    losses = []
    for _ in range(STEPS):
        batch = [train[index] for index in rng.integers(len(train), size=BATCH)]
        initial = np.stack([source[rng.choice(len(source), CELL_SET, replace=False)] for source, _, _ in batch])
        future = np.stack([target[rng.choice(len(target), CELL_SET, replace=False)] for _, target, _ in batch])
        controls = torch.from_numpy(initial).to(device)
        targets = torch.from_numpy(future).to(device)
        elapsed = controls.new_tensor([hours for _, _, hours in batch]).reshape(-1, 1, 1)
        predicted = model({"ctrl_cell_emb": controls, "pert_emb": elapsed.expand(-1, CELL_SET, 1)})
        loss = model._compute_distribution_loss(predicted.reshape_as(targets), targets).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite State population loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


def predict(model, initial, hours, device):
    cell_sets = torch.from_numpy(initial.reshape(-1, CELL_SET, len(FEATURES))).to(device)
    times = cell_sets.new_full((*cell_sets.shape[:2], 1), hours)
    return model({"ctrl_cell_emb": cell_sets, "pert_emb": times}).reshape(initial.shape)


if __name__ == "__main__":
    main(method=METHOD, method_file=__file__, runtime=runtime, fit=fit, predict=predict,
         parameters={"revision": STATE_REVISION, "description": __doc__, "hidden_width": WIDTH, "layers": LAYERS,
                     "cell_set": CELL_SET, "batch": BATCH, "steps": STEPS, "learning_rate": LEARNING_RATE,
                     "weight_decay": WEIGHT_DECAY})

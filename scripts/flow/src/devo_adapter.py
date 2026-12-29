"""Small from-scratch Devo pilot. Put the upstream Devo (73c5521) on PYTHONPATH.

The caller supplies fold-specific coordinates and time scaling. No target labels,
test data, feature selection or normalization are handled here. Each call draws
one prediction per input row. Reuse that draw when comparing support budgets.
"""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from devo.diffusion import create_diffusion
from devo.model import get_models
from devo.sample_utils import sample_next_frame


@contextmanager
def _pilot_context(device, seed, drug_dim, fm_steps):
    # Upstream reads DEVO_* switches even during forward(). Isolate each run
    # from latent codecs, guidance, count emission, etc. Use one process per GPU.
    old = {k: v for k, v in os.environ.items() if k.startswith("DEVO_")}
    try:
        for key in old:
            del os.environ[key]
        os.environ.update(DEVO_NO_TEXT_EMBED="1", DEVO_DRUG_DIM=str(drug_dim),
                          DEVO_FM_STEPS=str(fm_steps), DEVO_FM_SOLVER="euler",
                          DEVO_FM_CACHE="1")
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        for key in list(os.environ):
            if key.startswith("DEVO_"):
                del os.environ[key]
        os.environ.update(old)


def _array(value, ndim, width, name):
    a = np.ascontiguousarray(value, dtype=np.float32)
    if a.ndim != ndim or not a.size or a.shape[-1] != width:
        raise ValueError(f"{name}: expected nonempty rank {ndim}, width {width}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains nonfinite values")
    return a


def _conditions(cov, n, device):
    # Each upstream slot is [source | target]. Numerical covariates describe
    # the requested target, relative to an all-zero source/control encoding.
    c = torch.as_tensor(cov, device=device)
    drug = c[2:] if c.numel() > 2 else c.new_zeros(1)
    blank = c.new_zeros(1, 2 * 3072).expand(n, -1)
    return dict(stage=blank, species=blank, growthfactor=blank, disease=blank,
                stage_u=c[:2].expand(n, -1), frame=c[:2].expand(n, -1),
                drug=torch.cat((torch.zeros_like(drug), drug)).expand(n, -1))


def fit(pairs, steps, batch, seed, width, out):
    """Fit on (source[n,d], target[m,d], cov[2+k]) groups and return predict.

    One random group per minibatch keeps moment matching within condition.
    DEVO_FM_STEPS (default 100) sets Euler steps. DEVO_PRED_BATCH (default
    training batch size) bounds inference memory. Read predict.stats after use.
    """
    steps, batch, seed, width = map(int, (steps, batch, seed, width))
    if not pairs or steps < 1 or batch < 2 or width < 4 or width % 4:
        raise ValueError("Need groups, steps >= 1, batch >= 2 and width divisible by 4")
    fm_steps = int(os.environ.get("DEVO_FM_STEPS", "100"))
    chunk = int(os.environ.get("DEVO_PRED_BATCH", str(batch)))
    if min(fm_steps, chunk) < 1:
        raise ValueError("DEVO_FM_STEPS and DEVO_PRED_BATCH must be positive")
    d, k = pairs[0][0].shape[-1], pairs[0][2].shape[-1]
    if k < 2:
        raise ValueError("cov must begin with source and target time")
    groups = [(_array(x, 2, d, "source"), _array(y, 2, d, "target"),
               _array(c, 1, k, "cov")) for x, y, c in pairs]
    if not torch.cuda.is_available():
        raise RuntimeError("The Devo pilot requires a CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(seed)
    drug_dim = max(1, k - 2)
    config = dict(gene_size=d, num_layers=2, hidden_sizes=width, num_heads=4,
                  use_checkpoint=False, use_fp16=False, dropout=0.1,
                  tahoe=False, llama=False, source_cond_mode="isolated",
                  delta_u_cond=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(seed=seed, steps=steps, batch=batch, groups=len(groups),
                 config=config, cov_width=k, drug_dim=drug_dim, fm_steps=fm_steps,
                 predict_batch=chunk, predict_calls=0, predict_seconds=0.0,
                 device=torch.cuda.get_device_name(device), torch_version=torch.__version__)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with _pilot_context(device, seed, drug_dim, fm_steps), (out / "train.jsonl").open(
            "w", encoding="utf-8") as log:
        model = get_models(config).to(device).train()
        flow = create_diffusion(timestep_respacing="", flow_matching=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        stats["parameters"] = sum(p.numel() for p in model.parameters())
        print(json.dumps(stats), file=log, flush=True)
        for i in range(steps):
            x, y, c = groups[rng.integers(len(groups))]
            src = torch.as_tensor(x[rng.integers(len(x), size=batch)], device=device)
            tgt = torch.as_tensor(y[rng.integers(len(y), size=batch)], device=device)
            t = torch.randint(flow.num_timesteps, (batch,), device=device)
            lr = 1e-4 * (1 - i / steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            terms = flow.training_losses(model, x_start=tgt, prev_frames=src, t=t,
                                         model_kwargs=_conditions(c, batch, device))
            loss = terms["loss"].mean() + terms["moment_match"]
            loss.backward()
            opt.step()
            if i == 0 or (i + 1) % max(1, steps // 10) == 0 or i + 1 == steps:
                value = loss.detach().item()
                if not np.isfinite(value):
                    raise FloatingPointError(f"Nonfinite Devo loss at step {i + 1}")
                print(json.dumps(dict(step=i + 1, lr=lr, loss=value,
                                      seconds=time.perf_counter() - start)),
                      file=log, flush=True)
        opt.zero_grad(set_to_none=True)
        model.eval()
        torch.cuda.synchronize(device)
        stats.update(fit_seconds=time.perf_counter() - start,
                     peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        torch.save(model.state_dict(), out / "weights.pt")
        print(json.dumps(stats), file=log, flush=True)

    @torch.no_grad()
    def predict(source, cov):
        x = _array(source, 2, d, "source")
        c = _array(cov, 1, k, "cov")
        result = np.empty_like(x)
        started = time.perf_counter()
        with _pilot_context(device, seed + 1 + stats["predict_calls"], drug_dim, fm_steps):
            for j in range(0, len(x), chunk):
                src = torch.as_tensor(x[j:j + chunk], device=device)
                sample = sample_next_frame(model, src, _conditions(c, len(src), device), flow)
                result[j:j + chunk] = sample.float().cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite Devo prediction")
        stats["predict_calls"] += 1
        stats["predict_seconds"] += time.perf_counter() - started
        stats["peak_gpu_mib"] = max(stats["peak_gpu_mib"],
                                    torch.cuda.max_memory_allocated(device) / 2**20)
        return result

    predict.stats = stats
    return predict

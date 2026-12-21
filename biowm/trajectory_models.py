"""Action-conditioned trajectory architectures for the BioWM baseline suite.

These modules receive a sealed history tensor and a separate legal action stream.
The data adapter owns normalization, alignment, and the training target.
"""

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ForecastWindow:
    observations: Tensor
    observed: Tensor
    actions: Tensor
    times: Tensor

    @property
    def history_length(self):
        return self.observations.shape[1]

    def packed(self):
        steps = self.times.numel()
        missing = steps - self.history_length
        obs = torch.where(self.observed, self.observations, 0)
        history = F.pad(obs, (0, 0, 0, missing))
        mask = F.pad(self.observed.to(history.dtype), (0, 0, 0, missing))
        time_delta = self.times.diff(prepend=self.times[:1])
        time = torch.stack((self.times - self.times[0], time_delta), dim=-1)
        time = time.expand(len(history), -1, -1)
        return torch.cat((history, mask, self.actions, time), dim=-1)

    def validate(self, *, fixed_step=False):
        if self.observations.ndim != 3 or self.observed.shape != self.observations.shape:
            raise ValueError("observations and their mask must be batch × history × feature")
        if not len(self.observations) or not self.observations.shape[-1]:
            raise ValueError("a forecast needs at least one series and one observation feature")
        if self.observed.dtype != torch.bool:
            raise ValueError("the observation mask must be boolean")
        if self.actions.ndim != 3 or self.times.ndim != 1 or self.actions.shape[:2] != (
            len(self.observations), self.times.numel()
        ):
            raise ValueError("the plan and the common clock must cover the same window")
        if not 1 <= self.history_length < self.times.numel():
            raise ValueError("a window must contain history and forecast timestamps")
        if any(t.device != self.observations.device for t in (self.observed, self.actions, self.times)):
            raise ValueError("all forecast tensors must use the same device")
        if not self.observations.is_floating_point() or any(
            t.dtype != self.observations.dtype for t in (self.actions, self.times)
        ):
            raise ValueError("observations, actions, and time must share a floating-point dtype")
        intervals = self.times.diff()
        if not torch.isfinite(self.times).all() or not torch.all(intervals > 0):
            raise ValueError("timestamps must be finite and increasing")
        if fixed_step and not torch.allclose(intervals, intervals[0].expand_as(intervals)):
            raise ValueError("this method needs a uniform clock")
        if not torch.isfinite(self.actions).all() or not torch.isfinite(self.observations[self.observed]).all():
            raise ValueError("visible actions and measured history must be finite")


class Autoregression(nn.Module):
    def __init__(self, observations, actions, lags):
        super().__init__()
        self.lags = lags
        self.readout = nn.Linear(lags * 2 * observations + actions, observations)

    def forward(self, window):
        obs = torch.where(window.observed, window.observations, 0)
        history = torch.cat((obs, window.observed.to(obs.dtype)), dim=-1)
        history = F.pad(history, (0, 0, max(0, self.lags - window.history_length), 0))
        latest = history[:, -self.lags:]
        forecast = []
        for action in window.actions[:, window.history_length:].unbind(dim=1):
            point = self.readout(torch.cat((latest.flatten(1), action), dim=-1))
            forecast.append(point)
            next_row = torch.cat((point, torch.ones_like(point)), dim=-1)
            latest = torch.cat((latest[:, 1:], next_row[:, None, :]), dim=1)
        return {"point": torch.stack(forecast, dim=1)}


class GaussianStateSpace(nn.Module):
    def __init__(self, observations, actions, hidden):
        super().__init__()
        self.transition = nn.Parameter(0.9 * torch.eye(hidden))
        self.control = nn.Linear(actions, hidden)
        self.emission = nn.Parameter(torch.randn(observations, hidden) * hidden ** -0.5)
        self.process_noise = nn.Parameter(torch.full((hidden,), -2.0))
        self.observation_noise = nn.Parameter(torch.full((observations,), -2.0))
        self.initial_mean = nn.Parameter(torch.zeros(hidden))

    def forward(self, window):
        batch = len(window.observations)
        mean = self.initial_mean.expand(batch, -1)
        identity = torch.eye(len(self.initial_mean), dtype=mean.dtype, device=mean.device)
        covariance = identity.expand(batch, -1, -1)
        process = torch.diag(F.softplus(self.process_noise) + 1e-5)
        noise = torch.diag(F.softplus(self.observation_noise) + 1e-5)
        emission = self.emission
        forecast, variance = [], []
        for i, action in enumerate(window.actions.unbind(dim=1)):
            mean = F.linear(mean, self.transition) + self.control(action)
            covariance = self.transition @ covariance @ self.transition.T + process
            if i < window.history_length:
                observed = window.observed[:, i]
                visible = observed.unsqueeze(-1) * emission
                cross = covariance @ visible.transpose(-1, -2)
                innovation_cov = visible @ cross + noise
                gain = torch.linalg.solve(innovation_cov, cross.transpose(-1, -2)).transpose(-1, -2)
                value = torch.where(observed, window.observations[:, i], 0)
                residual = value - (visible @ mean.unsqueeze(-1)).squeeze(-1)
                mean = mean + (gain @ residual.unsqueeze(-1)).squeeze(-1)
                transform = identity - gain @ visible
                covariance = transform @ covariance @ transform.transpose(-1, -2)
                covariance = covariance + gain @ noise @ gain.transpose(-1, -2)
            else:
                forecast.append(F.linear(mean, emission))
                variance.append((emission @ covariance @ emission.T + noise).diagonal(dim1=-2, dim2=-1))
        return {"point": torch.stack(forecast, dim=1), "variance": torch.stack(variance, dim=1)}


class CausalBlock(nn.Module):
    def __init__(self, channels, kernel, dilation):
        super().__init__()
        self.crop = (kernel - 1) * dilation
        self.layers = nn.ModuleList(nn.Conv1d(channels, channels, kernel, dilation=dilation,
                                               padding=self.crop) for _ in range(2))

    def forward(self, hidden):
        residual = hidden
        for layer in self.layers:
            if hidden.is_cuda:
                # Each row holds the same causal taps as the padded Conv1d.
                # A linear projection avoids the slow deterministic dilated convolution kernel.
                padded = F.pad(hidden, (self.crop, 0))
                windows = padded.unfold(2, self.crop + 1, 1)[..., ::layer.dilation[0]]
                taps = windows.transpose(1, 2).flatten(2)
                hidden = F.linear(taps, layer.weight.flatten(1), layer.bias).transpose(1, 2)
            else:
                hidden = layer(hidden)[..., :-self.crop]
            hidden = F.gelu(hidden)
        return hidden + residual


class DiscreteSequence(nn.Module):
    def __init__(self, name, width, output_size, hidden, layers, heads):
        super().__init__()
        self.name = name
        self.input = nn.Linear(width, hidden)
        self.readout = nn.Linear(hidden, output_size)
        if name == "gru":
            self.layers = nn.GRU(hidden, hidden, layers, batch_first=True)
        elif name == "tcn":
            self.layers = nn.Sequential(*(CausalBlock(hidden, 3, 2**i) for i in range(layers)))
        else:
            layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, batch_first=True, dropout=0.0)
            self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, window):
        hidden = self.input(window.packed())
        if self.name == "gru":
            hidden, _ = self.layers(hidden)
        elif self.name == "tcn":
            hidden = self.layers(hidden.transpose(1, 2)).transpose(1, 2)
        else:
            causal = torch.ones(hidden.shape[1], hidden.shape[1], device=hidden.device,
                                dtype=torch.bool).triu(1)
            hidden = self.layers(hidden, mask=causal)
        return {"point": self.readout(hidden[:, window.history_length:])}


class LatentODE(nn.Module):
    def __init__(self, width, actions, output_size, hidden):
        super().__init__()
        self.hidden_size = hidden
        self.drift = nn.Sequential(nn.Linear(hidden + actions, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden))
        self.recognition = nn.GRUCell(width, hidden)
        self.posterior = nn.Linear(hidden, 2 * hidden)
        self.readout = nn.Linear(hidden, output_size)

    def forward(self, window):
        from torchdiffeq import odeint

        def evolve(state, action, interval):
            def derivative(_time, latent):
                return self.drift(torch.cat((latent, action), dim=-1))
            return odeint(derivative, state, interval, method="rk4")[-1]

        packed = window.packed()
        latent = packed.new_zeros((len(packed), self.hidden_size))
        for i in range(window.history_length):
            if i:
                latent = evolve(latent, window.actions[:, i - 1], window.times[i - 1:i + 1])
            latent = self.recognition(packed[:, i], latent)
        mean, log_variance = self.posterior(latent).chunk(2, dim=-1)
        log_variance = log_variance.clamp(-12, 8)
        latent = mean
        if self.training:
            latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
        trajectory = []
        for i in range(window.history_length, window.times.numel()):
            latent = evolve(latent, window.actions[:, i - 1], window.times[i - 1:i + 1])
            trajectory.append(self.readout(latent))
        return {"point": torch.stack(trajectory, dim=1), "latent_mean": mean,
                "latent_log_variance": log_variance}


class ControlledField(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.layers = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden * channels))

    def forward(self, _time, latent):
        return self.layers(latent).reshape(-1, self.hidden, self.channels).tanh()


class NeuralCDE(nn.Module):
    def __init__(self, width, output_size, hidden):
        super().__init__()
        self.initial = nn.Linear(width, hidden)
        self.field = ControlledField(width, hidden)
        self.readout = nn.Linear(hidden, output_size)

    def forward(self, window):
        import torchcde

        packed = window.packed()
        coeffs = torchcde.linear_interpolation_coeffs(packed, t=window.times)
        path = torchcde.LinearInterpolation(coeffs, t=window.times)
        latent = torchcde.cdeint(X=path, func=self.field, z0=self.initial(packed[:, 0]),
                                 t=window.times, adjoint=False)
        return {"point": self.readout(latent[:, window.history_length:])}


class DiagonalSDE(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, drift, diffusion, action):
        super().__init__()
        self.drift = drift
        self.diffusion = diffusion
        self.action = action

    def f(self, _time, latent):
        return self.drift(torch.cat((latent, self.action), dim=-1))

    def g(self, _time, latent):
        return F.softplus(self.diffusion(torch.cat((latent, self.action), dim=-1))) + 1e-4


class LatentSDE(nn.Module):
    def __init__(self, width, actions, output_size, hidden, samples):
        super().__init__()
        self.recognition = nn.GRU(width, hidden, batch_first=True)
        self.posterior = nn.Linear(hidden, hidden * 2)
        self.drift = nn.Sequential(nn.Linear(hidden + actions, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.diffusion = nn.Linear(hidden + actions, hidden)
        self.readout = nn.Linear(hidden, output_size)
        self.samples = samples

    def forward(self, window):
        import torchsde

        _, state = self.recognition(window.packed()[:, :window.history_length])
        mean, deviation = self.posterior(state[0]).chunk(2, dim=-1)
        noise = torch.randn((len(mean), self.samples, mean.shape[-1]), device=mean.device,
                            dtype=mean.dtype)
        latent = (mean[:, None, :] + F.softplus(deviation[:, None, :]) * noise).flatten(0, 1)
        points = []
        for i in range(window.history_length, window.times.numel()):
            interval = window.times[i - 1:i + 1]
            action = window.actions[:, i - 1].repeat_interleave(self.samples, dim=0)
            dynamics = DiagonalSDE(self.drift, self.diffusion, action)
            latent = torchsde.sdeint(dynamics, latent, interval, method="euler",
                                    dt=float(interval.diff()[0]) / 4)[-1]
            points.append(self.readout(latent).reshape(len(mean), self.samples, -1))
        samples = torch.stack(points, dim=2)
        return {"point": samples.mean(dim=1), "samples": samples, "latent_mean": mean}


def initialize(method: str, *, observations: int, actions: int, outputs: int,
               settings: Dict[str, int]):
    if observations < 1 or actions < 0 or outputs < 1:
        raise ValueError("invalid source feature dimensions")
    if method in ("B01", "B02") and outputs != observations:
        raise ValueError("this trajectory method forecasts the observed feature space")
    if method == "B01":
        return Autoregression(observations, actions, settings["lags"])
    hidden = settings["hidden"]
    width = 2 * observations + actions + 2
    if method == "B02":
        return GaussianStateSpace(observations, actions, hidden)
    if method in ("B03", "B04", "B05"):
        family = {"B03": "gru", "B04": "tcn", "B05": "transformer"}[method]
        return DiscreteSequence(family, width, outputs, hidden, settings["layers"], settings.get("heads", 1))
    if method == "B06":
        return LatentODE(width, actions, outputs, hidden)
    if method == "B07":
        return NeuralCDE(width, outputs, hidden)
    if method == "B08":
        return LatentSDE(width, actions, outputs, hidden, settings["samples"])
    raise KeyError(method)

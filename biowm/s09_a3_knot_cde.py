"""Knot-aligned RK4 integration for the S09 B07 endpoint adaptation."""

import torch

from .s09_paired_models import PairedEndpoint


MAX_REPORTER_VARIATION = 2.0


class KnotCDEEndpoint(PairedEndpoint):
    def __init__(self, registry, outputs, *, substeps):
        super().__init__(registry, "B07", outputs)
        if substeps < 1:
            raise ValueError("Knot integration needs at least one step per observed interval")
        self.substeps = substeps

    def forward(self, window):
        # The linear control path has a constant slope between adjacent observations.
        # Rescaling each interval to unit length makes its control increment the RHS input.
        packed = window.packed()
        duration = window.times[-1] - window.times[0]
        reporter = packed[..., :1].asinh()
        origin = reporter[:, :1]
        variation = reporter.diff(dim=1).abs().sum(dim=1, keepdim=True)
        scale = (variation / MAX_REPORTER_VARIATION).clamp_min(1)
        reporter = origin + (reporter - origin) / scale
        packed = torch.cat((reporter, packed[..., 1:-2], packed[..., -2:] / duration), dim=-1)
        latent = self.backbone.initial(packed[:, 0])
        increments = packed.diff(dim=1) / self.substeps
        for step, delta in enumerate(increments.unbind(dim=1)):
            t0, t1 = window.times[step:step + 2]
            dt = (t1 - t0) / self.substeps
            dx = delta.unsqueeze(-1)
            for substep in range(self.substeps):
                start = t0 + substep * dt
                middle = start + dt / 2
                end = t1 if substep == self.substeps - 1 else start + dt
                k1 = (self.backbone.field(start, latent) @ dx).squeeze(-1)
                k2 = (self.backbone.field(middle, latent + k1 / 2) @ dx).squeeze(-1)
                k3 = (self.backbone.field(middle, latent + k2 / 2) @ dx).squeeze(-1)
                k4 = (self.backbone.field(end, latent + k3) @ dx).squeeze(-1)
                latent = latent + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return {"point": self.backbone.readout(latent)}

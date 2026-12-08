"""Training-time augmentation: geometry + photometry + random degradations.

Note: horizontal flipping is deliberately NOT used, because mirroring changes
the meaning of several signs (e.g. turn-left vs turn-right, text on signs).
"""
import random

import torch
import torch.nn.functional as F

from degrade import SEVERITY, apply_corruption


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,H,W) float in [-1,1]."""
    x = x_uint8.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return x


class Augment:
    def __init__(self, geometric=True, photometric=True, degradation=True,
                 p_degrade=0.6, max_severity=3, seed=None):
        self.geometric = geometric
        self.photometric = photometric
        self.degradation = degradation
        self.p_degrade = p_degrade
        self.max_severity = max_severity
        self.rng = random.Random(seed)

    def _affine(self, x):
        n = x.shape[0]
        dev = x.device
        angle = torch.empty(n, device=dev).uniform_(-15, 15)
        scale = torch.empty(n, device=dev).uniform_(0.85, 1.15)
        tx = torch.empty(n, device=dev).uniform_(-0.08, 0.08)
        ty = torch.empty(n, device=dev).uniform_(-0.08, 0.08)
        shear = torch.empty(n, device=dev).uniform_(-8, 8)
        rad = angle * torch.pi / 180
        cos, sin = torch.cos(rad), torch.sin(rad)
        tan = torch.tan(shear * torch.pi / 180)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0] = cos / scale
        theta[:, 0, 1] = -sin / scale + tan
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin / scale
        theta[:, 1, 1] = cos / scale
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")

    def _photo(self, x):
        n = x.shape[0]
        gain = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
        bias = torch.empty(n, 1, 1, 1, device=x.device).uniform_(-0.12, 0.12)
        return (x * gain + bias).clamp(-1, 1)

    def __call__(self, x):
        if self.geometric:
            x = self._affine(x)
        if self.photometric:
            x = self._photo(x)
        if self.degradation and self.rng.random() < self.p_degrade:
            kind = self.rng.choice(list(SEVERITY))
            sev = self.rng.randint(1, self.max_severity)
            angle = self.rng.uniform(0, 180)
            x = apply_corruption(x, kind, sev, angle=angle)
        return x

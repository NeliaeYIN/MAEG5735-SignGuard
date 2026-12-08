"""Physics-inspired image degradations used for training and robustness testing.

Images are float tensors in [-1, 1] with shape (N, 3, H, W).
Severity is an integer 1..5 (0 = clean).
"""
import io
import math

import torch
import torch.nn.functional as F
from PIL import Image

SEVERITY = {
    "blur":   [0.6, 1.0, 1.6, 2.4, 3.4],      # gaussian sigma (pixels)
    "motion": [3, 5, 7, 11, 15],              # motion-blur length (pixels)
    "fog":    [0.12, 0.25, 0.38, 0.52, 0.66],  # atmospheric scattering beta
    "dark":   [1.35, 1.7, 2.1, 2.5, 3.0],     # gamma (>1 = darker)
    "noise":  [0.03, 0.06, 0.10, 0.15, 0.22],  # gaussian sigma in [-1,1] scale
    "jpeg":   [55, 40, 28, 18, 10],           # JPEG quality
}


def _gaussian_kernel(sigma: float, k: int = 9) -> torch.Tensor:
    ax = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = 9
    g = _gaussian_kernel(sigma, k)
    kernel = (g[:, None] * g[None, :]).expand(3, 1, k, k).contiguous()
    x = F.pad(x, (k // 2,) * 4, mode="reflect")
    return F.conv2d(x, kernel, groups=3)


def motion_blur(x: torch.Tensor, length: int, angle: float = 0.0) -> torch.Tensor:
    length = max(3, int(length) | 1)
    k = torch.zeros(length, length)
    c = length // 2
    rad = math.radians(angle)
    for t in range(length):
        d = t - c
        r = int(round(c + d * math.sin(rad)))
        col = int(round(c + d * math.cos(rad)))
        if 0 <= r < length and 0 <= col < length:
            k[r, col] = 1.0
    k = k / k.sum()
    kernel = k.expand(3, 1, length, length).contiguous()
    x = F.pad(x, (c,) * 4, mode="reflect")
    return F.conv2d(x, kernel, groups=3)


def fog(x: torch.Tensor, beta: float) -> torch.Tensor:
    # I = J * exp(-beta * d) + A * (1 - exp(-beta * d)); d grows with height
    h = x.shape[-2]
    d = torch.linspace(0.2, 1.0, h, device=x.device).view(1, 1, h, 1)
    t = torch.exp(-beta * d * 2.2)
    return x * t + 0.92 * (1 - t)


def dark(x: torch.Tensor, gamma: float) -> torch.Tensor:
    y = (x + 1) / 2
    y = torch.clamp(y, 1e-4, 1.0) ** gamma
    return y * 2 - 1


def noise(x: torch.Tensor, sigma: float, generator=None) -> torch.Tensor:
    return x + torch.randn(x.shape, generator=generator, device=x.device) * sigma


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    out = []
    for im in x:
        arr = ((im.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        dec = torch.from_numpy(
            __import__("numpy").asarray(Image.open(buf).convert("RGB")).copy()
        ).permute(2, 0, 1).float()
        out.append(dec / 127.5 - 1)
    return torch.stack(out).to(x.device)


def apply_corruption(x: torch.Tensor, kind: str, severity: int, angle: float = 0.0,
                     generator=None) -> torch.Tensor:
    if severity <= 0:
        return x
    level = SEVERITY[kind][min(severity, 5) - 1]
    if kind == "blur":
        y = gaussian_blur(x, level)
    elif kind == "motion":
        y = motion_blur(x, int(level), angle)
    elif kind == "fog":
        y = fog(x, level)
    elif kind == "dark":
        y = dark(x, level)
    elif kind == "noise":
        y = noise(x, level, generator)
    elif kind == "jpeg":
        y = jpeg(x, int(level))
    else:
        raise ValueError(kind)
    return y.clamp(-1, 1)


if __name__ == "__main__":
    z = torch.zeros(2, 3, 48, 48)
    for c in SEVERITY:
        for s in range(1, 6):
            out = apply_corruption(z, c, s)
            assert out.shape == z.shape and torch.isfinite(out).all()
    print("degradation module OK")

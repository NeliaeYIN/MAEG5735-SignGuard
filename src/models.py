"""CNN models used in the SignGuard study."""
import torch
import torch.nn as nn

from config import NUM_CLASSES


def conv_bn(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SGNet(nn.Module):
    """Lightweight 4-stage CNN for 48x48 traffic-sign crops.

    Design choices:
      * single 3x3 conv per stage (cheap on CPU),
      * max-pooling between stages (48 -> 24 -> 12 -> 6 -> 3),
      * global average pooling instead of a large fully-connected stack
        (few parameters, less over-fitting on 39k images).
    """

    def __init__(self, width=1.0, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        c = [int(24 * width), int(48 * width), int(96 * width), int(160 * width)]
        self.features = nn.Sequential(
            conv_bn(3, c[0]), nn.MaxPool2d(2),
            conv_bn(c[0], c[1]), nn.MaxPool2d(2),
            conv_bn(c[1], c[2]), nn.MaxPool2d(2),
            conv_bn(c[2], c[3]), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c[3], num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))

    def feature_map(self, x):
        return self.features(x)


class MLP(nn.Module):
    """Fully-connected baseline on raw pixels (no spatial weight sharing)."""

    def __init__(self, img_size=48, hidden=512, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * img_size * img_size, hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_model(name, img_size=48):
    name = name.lower()
    if name == "sgnet":
        return SGNet(1.0)
    if name == "wide":
        return SGNet(1.7)
    if name == "mlp":
        return MLP(img_size)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


if __name__ == "__main__":
    for n in ("mlp", "sgnet", "wide"):
        m = make_model(n)
        out = m(torch.zeros(2, 3, 48, 48))
        print(f"{n:6s} params={count_params(m) / 1e3:7.1f}k  size={model_size_mb(m):5.2f}MB  out={tuple(out.shape)}")

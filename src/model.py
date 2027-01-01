"""ResNet18 that looks at two frames and predicts the 9 grade numbers."""

import torch
from torch import nn
from torchvision.models import resnet18

from dataset import PARAM_MAX, PARAM_MIN

MIDDLE = (PARAM_MAX + PARAM_MIN) / 2
HALF_RANGE = (PARAM_MAX - PARAM_MIN) / 2


def scale_params(params):
    """Real grade numbers -> -1..1, so lift, gamma and gain count equally in the loss."""
    return (params - MIDDLE.to(params.device)) / HALF_RANGE.to(params.device)


def unscale_params(scaled):
    """-1..1 -> real grade numbers (the reverse of scale_params)."""
    return scaled * HALF_RANGE.to(scaled.device) + MIDDLE.to(scaled.device)


class ShotMatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18(weights=None)
        # Normal ResNet18 takes 3 channels (one RGB image). We stack two images: 3 + 3 = 6.
        self.net.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Normal ResNet18 gives 1000 class scores. We need 9 numbers.
        self.net.fc = nn.Linear(self.net.fc.in_features, 9)

    def forward(self, a, b):
        """Return 9 scaled numbers per pair. Use this for training."""
        return self.net(torch.cat([a, b], dim=1))

    @torch.no_grad()
    def predict(self, a, b):
        """Return 9 real grade numbers per pair, kept inside the allowed ranges.

        Call model.eval() first.
        """
        return unscale_params(self(a, b).clamp(-1, 1))

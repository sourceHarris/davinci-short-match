"""Two models that look at frames A and B and find the correction for B.

ShotMatchModel predicts 9 numbers (lift, gamma, gain). LutModel predicts a full 3D LUT.
"""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from dataset import PARAM_MAX, PARAM_MIN
from looks import LUT_SIZE, identity_lut

MIDDLE = (PARAM_MAX + PARAM_MIN) / 2
HALF_RANGE = (PARAM_MAX - PARAM_MIN) / 2

# The pretrained weights expect images normalised with these ImageNet values.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def scale_params(params):
    """Real grade numbers -> -1..1, so lift, gamma and gain count equally in the loss."""
    return (params - MIDDLE.to(params.device)) / HALF_RANGE.to(params.device)


def unscale_params(scaled):
    """-1..1 -> real grade numbers (the reverse of scale_params)."""
    return scaled * HALF_RANGE.to(scaled.device) + MIDDLE.to(scaled.device)


class ShotMatchModel(nn.Module):
    def __init__(self, pretrained=False):
        """pretrained=True starts from ImageNet weights (downloads about 45 MB once).

        Leave it False when loading our own trained weights.
        """
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        # Normal ResNet18 takes 3 channels (one RGB image). We stack two images: 3 + 3 = 6.
        old_weight = self.net.conv1.weight.data
        self.net.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            # Use the same filters for A and B. Halve them so the total stays the same size.
            self.net.conv1.weight.data = torch.cat([old_weight, old_weight], dim=1) / 2

        # Normal ResNet18 gives 1000 class scores. We need 9 numbers.
        self.net.fc = nn.Linear(self.net.fc.in_features, 9)

        self.register_buffer("mean", IMAGENET_MEAN, persistent=False)
        self.register_buffer("std", IMAGENET_STD, persistent=False)

    def forward(self, a, b):
        """Return 9 scaled numbers per pair. Use this for training."""
        a = (a - self.mean) / self.std
        b = (b - self.mean) / self.std
        return self.net(torch.cat([a, b], dim=1))

    @torch.no_grad()
    def predict(self, a, b):
        """Return 9 real grade numbers per pair, kept inside the allowed ranges.

        Call model.eval() first.
        """
        return unscale_params(self(a, b).clamp(-1, 1))


def color_summary(images):
    """Describe the colours of each image with 15 numbers: (N, 3, H, W) -> (N, 15)."""
    pixels = images[:, :, ::4, ::4].flatten(2).float()
    levels = torch.tensor([0.02, 0.25, 0.5, 0.75, 0.98], device=images.device)
    return torch.quantile(pixels, levels, dim=2).permute(1, 2, 0).flatten(1)


class LutModel(nn.Module):
    """Predicts a 3D LUT that makes B look like A.

    A LUT has 17 x 17 x 17 x 3 = 14,739 values, too many to guess one by one.
    So we learn the 64 most common "shapes" of a look, and the model only
    predicts how much of each shape to use. This also keeps the LUT smooth.
    """

    SHAPES = 64

    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = ShotMatchModel(pretrained)
        features = self.backbone.net.fc.in_features
        self.backbone.net.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(features + 30, 512), nn.ReLU(), nn.Linear(512, self.SHAPES))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("average", identity_lut().flatten())
        self.register_buffer("shapes", torch.zeros(self.SHAPES, 3 * LUT_SIZE**3))

    @torch.no_grad()
    def learn_shapes(self, looks):
        """Find the average look and its most common changes (PCA)."""
        flat = looks.flatten(1)
        self.average.copy_(flat.mean(dim=0))
        _, sizes, directions = torch.svd_lowrank(flat - self.average, q=self.SHAPES + 16, niter=4)
        spread = sizes[:self.SHAPES] / len(flat) ** 0.5
        self.shapes.copy_(directions[:, :self.SHAPES].T * spread[:, None])

    def forward(self, a, b):
        """Return one LUT per pair, shape (N, 3, 17, 17, 17). a, b: (N, 3, 224, 224), values 0-1."""
        features = torch.cat([self.backbone(a, b), color_summary(a), color_summary(b)], dim=1)
        amounts = self.head(features).float()
        with torch.autocast(a.device.type, enabled=False):
            lut = self.average + amounts @ self.shapes
        return lut.view(-1, 3, LUT_SIZE, LUT_SIZE, LUT_SIZE).clamp(0, 1)

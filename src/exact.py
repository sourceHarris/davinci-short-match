"""Exact match: when A and B are the same frame, calculate the LUT instead of guessing it.

Every pixel tells us "this colour in B became that colour in A". With thousands of
pixels we can solve for the LUT directly (least squares).
"""

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import splu
from torch.nn.functional import avg_pool2d

from looks import LUT_SIZE, apply_lut, rgb_to_lab

SMOOTH = 1e-4  # how strongly the change must stay smooth between neighbouring colours
STAY = 1e-6  # how strongly colours that are not in the image keep the model's guess
BLOCK = 4  # the check averages 4 x 4 pixels, which removes most grain and JPEG noise
TILE = 4  # the check uses a chessboard of tiles, each 4 x 4 blocks
MIN_EXPLAINED = 0.95  # share of A's colour variation the fit must explain


def lut_weights(pixels):
    """Each pixel's colour is a mix of 8 LUT points. Return those mixes as a sparse matrix."""
    position = pixels.clip(0, 1) * (LUT_SIZE - 1)
    low = np.minimum(position.astype(int), LUT_SIZE - 2)
    part = position - low
    rows, columns, values = [], [], []
    for corner in np.ndindex(2, 2, 2):
        r, g, b = (low + corner).T
        rows.append(np.arange(len(pixels)))
        columns.append((b * LUT_SIZE + g) * LUT_SIZE + r)
        values.append(np.where(corner, part, 1 - part).prod(axis=1))
    shape = (len(pixels), LUT_SIZE**3)
    return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape)


def smoothness():
    """A matrix that is small for LUT changes that bend gently along red, green and blue."""
    bend = diags([1, -2, 1], [0, 1, 2], shape=(LUT_SIZE - 2, LUT_SIZE))
    one = eye(LUT_SIZE)
    axes = [kron(kron(bend, one), one), kron(kron(one, bend), one), kron(kron(one, one), bend)]
    return sum(axis.T @ axis for axis in axes)


SMOOTHNESS = smoothness()


def edge_trust(image):
    """How much to trust each pixel: 1 in smooth areas, close to 0 on sharp edges.

    JPEG compression and resizing smear colours across edges, so those pixels mislead the fit.
    """
    average = avg_pool2d(image[None], 3, 1, 1, count_include_pad=False)
    variation = avg_pool2d((image[None] - average).square(), 3, 1, 1, count_include_pad=False)
    return 1 / (1 + variation.mean(dim=1)[0] / 0.03**2)


def fit_lut(a, b, guess, trust):
    """Find the LUT that turns pixels b into pixels a, starting from the model's guess.

    a, b: (3, pixels) tensors, guess: (3, 17, 17, 17) tensor, trust: (pixels,) tensor
    """
    a, b = a.T.double().numpy(), b.T.double().numpy()
    trust = (trust / trust.sum()).double().numpy()
    start = guess.double().flatten(1).T.numpy()
    weights = lut_weights(b)
    trusted = weights.T @ diags(trust)
    left = trusted @ weights + SMOOTH * SMOOTHNESS + STAY * eye(LUT_SIZE**3)
    right = trusted @ (a - weights @ start)
    lut = start + splu(left.tocsc()).solve(right)
    return torch.from_numpy(lut.T.copy()).view_as(guess).float().clamp(0, 1)


def check_fit(a, b, guess):
    """Fit on half of the image and test on the other half.

    Returns the share of A's colour variation that the fit explains (1 = all of it). Only
    when A and B are the same frame can the colours of one half predict the other half well.
    """
    a, b = avg_pool2d(a[None], BLOCK)[0], avg_pool2d(b[None], BLOCK)[0]
    _, height, width = a.shape
    rows, columns = torch.meshgrid(torch.arange(height) // TILE, torch.arange(width) // TILE, indexing="ij")
    train = (rows + columns) % 2 == 0
    # Black bars match in any two shots, so they must not count.
    picture = torch.maximum(a.amax(dim=0), b.amax(dim=0)) > 0.04
    if (train & picture).sum() < 200 or (~train & picture).sum() < 200:
        return 0.0

    test, train = ~train & picture, train & picture
    lut = fit_lut(a[:, train], b[:, train], guess, torch.ones(int(train.sum())))
    result = apply_lut(b[None, :, test][..., None], lut[None])
    target = rgb_to_lab(a[None, :, test])
    gap = (rgb_to_lab(result[..., 0]) - target).square().sum(dim=1)
    spread = (target - target.mean(dim=2, keepdim=True)).square().sum(dim=1)
    return (1 - gap.mean() / spread.mean().clamp(min=1e-6)).item()


def exact_match(a, b, guess):
    """Return the calculated LUT if A and B are the same frame, otherwise None.

    a, b: (3, H, W) tensors with values 0-1 and the same size, guess: the model's LUT
    """
    if check_fit(a, b, guess) < MIN_EXPLAINED:
        return None
    return fit_lut(a.flatten(1), b.flatten(1), guess, edge_trust(b).flatten())

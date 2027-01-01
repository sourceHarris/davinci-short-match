"""Synthetic training data for shot matching."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

STOCK_DIR = Path(__file__).resolve().parent.parent / "data" / "stock"
IMAGE_SIZE = 224
VAL_LIST = Path(__file__).resolve().parent / "val_ids.txt"  # 45 photos kept aside to check the model on
# Nearly black photos, where the grade is almost invisible.
SKIP = {"6df3288942e723d8", "33fdfaaf0abc0e9a", "ff3b0f416f26fed5"}

# Lowest and highest value for each of the 9 numbers: lift RGB, gamma RGB, gain RGB.
PARAM_MIN = torch.tensor([-0.05] * 3 + [0.8] * 3 + [0.8] * 3)
PARAM_MAX = torch.tensor([0.05] * 3 + [1.2] * 3 + [1.2] * 3)


def apply_grade(image, params):
    """Apply lift, gamma and gain to an image, like primaries in Resolve.

    image:  RGB tensor with values 0-1, shape (3, H, W) or (batch, 3, H, W)
    params: 9 numbers, shape (9,) or (batch, 9), in this order:
            lift R, G, B, gamma R, G, B, gain R, G, B

    Per channel: out = clip((gain * x + lift) ^ (1 / gamma), 0, 1)
    """
    # Add two size-1 dimensions so each channel's number applies to every pixel.
    lift = params[..., 0:3, None, None]
    gamma = params[..., 3:6, None, None]
    gain = params[..., 6:9, None, None]

    # Clip negatives first: a negative number to a fractional power gives nan.
    x = (gain * image + lift).clamp(min=0)
    return (x ** (1 / gamma)).clamp(0, 1)


def random_grade(generator=None):
    """Pick 9 random numbers, each evenly spread over its allowed range."""
    return PARAM_MIN + (PARAM_MAX - PARAM_MIN) * torch.rand(9, generator=generator)


def split_photos(folder=STOCK_DIR):
    """Return (training paths, validation paths).

    The validation photos are listed in val_ids.txt, so they stay the same
    when we add more photos, and scores can still be compared.
    """
    val_ids = VAL_LIST.read_text().split()
    paths = {p.stem: p for p in sorted(Path(folder).glob("*.jpg")) if p.stem not in SKIP}
    missing = [i for i in val_ids if i not in paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} validation photos missing. Run src/download_stock.py first.")
    val_paths = [paths.pop(i) for i in val_ids]
    return list(paths.values()), val_paths


def load_photo(path):
    """Load a photo at two sizes, 224 and 448, as tensors of whole numbers 0-255."""
    with Image.open(path) as photo:
        photo = photo.convert("RGB")
        return tuple(pil_to_tensor(photo.resize((s, s))) for s in (IMAGE_SIZE, IMAGE_SIZE * 2))


def different_crops(photo, generator=None):
    """Cut two 224 x 224 squares that never overlap from a 448 x 448 photo.

    One comes from each half (left/right or top/bottom), at a random position
    along that half, like two shots from the same scene.
    """
    vertical_split, a_first = (torch.rand(2, generator=generator) < 0.5).tolist()
    slide_a, slide_b = torch.randint(0, IMAGE_SIZE + 1, (2,), generator=generator).tolist()
    half_a, half_b = (0, IMAGE_SIZE) if a_first else (IMAGE_SIZE, 0)

    def cut(half, slide):
        top, left = (slide, half) if vertical_split else (half, slide)
        return photo[:, top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]

    return cut(half_a, slide_a), cut(half_b, slide_b)


class ShotMatchDataset(Dataset):
    """Gives (A, B, params), where `params` is the grade that makes B match A.

    pairs: "same"      - A and B are the same whole photo
           "different" - A and B are different parts of the photo
           "mix"       - half of each, chosen at random (for training)
    fixed: False - new random grade and crops every time (for training)
           True  - always the same ones, so scores can be compared fairly
    """

    def __init__(self, paths, pairs="mix", fixed=False):
        if pairs not in ("same", "different", "mix"):
            raise ValueError(f"Unknown pairs setting: {pairs}")
        # Kept in memory so training is fast: 3,000 photos take about 2.3 GB.
        with ThreadPoolExecutor(8) as pool:
            self.whole, self.large = zip(*pool.map(load_photo, paths))
        self.pairs = pairs
        self.fixed = fixed

    def __len__(self):
        return len(self.whole)

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index) if self.fixed else None
        params = random_grade(generator)
        pairs = self.pairs
        if pairs == "mix":
            pairs = "same" if torch.rand(1, generator=generator) < 0.5 else "different"

        if pairs == "same":
            a = b = self.whole[index]
        else:
            a, b = different_crops(self.large[index], generator)
        return apply_grade(a.float() / 255, params), b.float() / 255, params

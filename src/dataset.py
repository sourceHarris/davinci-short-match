"""Synthetic training data for shot matching."""

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

STOCK_DIR = Path(__file__).resolve().parent.parent / "data" / "stock"
IMAGE_SIZE = 224
VAL_COUNT = 45  # photos kept aside to check the model on
SKIP = {"6df3288942e723d8"}  # nearly black, so the grade is almost invisible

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
    """Return (training paths, validation paths). The split is the same every time."""
    paths = sorted(p for p in Path(folder).glob("*.jpg") if p.stem not in SKIP)
    if len(paths) <= VAL_COUNT:
        raise FileNotFoundError(f"Not enough photos in {folder}. Run src/download_stock.py first.")
    random.Random(0).shuffle(paths)
    return paths[VAL_COUNT:], paths[:VAL_COUNT]


def load_photo(path):
    """Load a photo as a (3, 224, 224) tensor of whole numbers 0-255."""
    with Image.open(path) as photo:
        return pil_to_tensor(photo.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))


class ShotMatchDataset(Dataset):
    """Gives (A, B, params), where A is photo B with the grade `params` applied.

    Training uses a new random grade every time a photo is read. With
    fixed_grades=True each photo always gets the same grade, so validation
    scores can be compared fairly between epochs.
    """

    def __init__(self, paths, fixed_grades=False):
        # Small enough to keep in memory: 254 photos take about 38 MB.
        self.photos = [load_photo(path) for path in paths]
        self.fixed_grades = fixed_grades

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        b = self.photos[index].float() / 255
        generator = torch.Generator().manual_seed(index) if self.fixed_grades else None
        params = random_grade(generator)
        return apply_grade(b, params), b, params

"""Compare our two models with a simple Lab colour transfer, using Delta E (CIEDE2000).

Run from the project folder: python src/evaluate.py
Test on your own frames: python src/evaluate.py --folder path/to/frames
Lower Delta E is better: 0 means identical colours.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

from dataset import ShotMatchDataset, apply_grade, different_crops, random_grade, split_photos
from exact import exact_match
from looks import apply_lut, random_looks
from model import MIDDLE, LutModel, ShotMatchModel
from train import MODEL_PATH
from train_lut import LUT_MODEL_PATH

PICTURE_DIR = Path(__file__).resolve().parent.parent / "data"
METHODS = ["No correction", "Lab transfer", "9 numbers", "3D LUT", "Automatic"]  # Automatic = what the app does


def lab_transfer(a, b):
    """Baseline: give B the same average and spread as A in each Lab channel.

    a, b: RGB arrays with values 0-1, shape (H, W, 3)
    """
    lab_a, lab_b = rgb2lab(a), rgb2lab(b)
    mean_a, std_a = lab_a.mean(axis=(0, 1)), lab_a.std(axis=(0, 1))
    mean_b, std_b = lab_b.mean(axis=(0, 1)), lab_b.std(axis=(0, 1))
    matched = (lab_b - mean_b) / (std_b + 1e-6) * std_a + mean_a
    return lab2rgb(matched).clip(0, 1)


def delta_e(image, reference):
    """Average colour difference between two RGB arrays."""
    return deltaE_ciede2000(rgb2lab(reference), rgb2lab(image)).mean()


def to_array(tensor):
    """(3, H, W) tensor -> (H, W, 3) array."""
    return tensor.permute(1, 2, 0).double().numpy()


def film_look(image):
    """A film-style look that is NOT used in training, so it is a fair test.

    Colours mix a little, each channel has its own soft curve, blacks are lifted
    and blue-ish, whites are warm.
    """
    mix = torch.tensor([[0.86, 0.10, 0.04], [0.05, 0.88, 0.07], [0.03, 0.12, 0.85]])
    steep = torch.tensor([5.2, 4.8, 4.3])[:, None, None]
    middle = torch.tensor([0.44, 0.46, 0.49])[:, None, None]
    low, high = torch.sigmoid(-steep * middle), torch.sigmoid(steep * (1 - middle))
    x = torch.einsum("ij,jhw->ihw", mix, image)
    x = (torch.sigmoid(steep * (x - middle)) - low) / (high - low)
    x = torch.tensor([0.03, 0.045, 0.06])[:, None, None] + x * torch.tensor([0.93, 0.89, 0.80])[:, None, None]
    light = x.mean(dim=0, keepdim=True)
    return (light + (x - light) * 1.15).clamp(0, 1)


def make_tests(params, index):
    """The looks we test. params: the 9 random numbers for this photo."""
    lut = random_looks(1, generator=torch.Generator().manual_seed(1000 + index))
    return {
        "small grade": lambda x: apply_grade(x, params),
        "strong grade (2x)": lambda x: apply_grade(x, MIDDLE + (params - MIDDLE) * 2),
        "film look": film_look,
        "random look": lambda x: apply_lut(x[None], lut)[0],
    }


def evaluate(numbers_model, lut_model, photos, pairs):
    """Return {test name: (images, scores)}. scores: one row per photo, one column per method."""
    results = {}
    for i in range(len(photos)):
        generator = torch.Generator().manual_seed(i)  # same grade and crops every time
        params = random_grade(generator)
        a, b = (photos.whole[i],) * 2 if pairs == "same" else different_crops(photos.large[i], generator)
        a, b = a.float() / 255, b.float() / 255
        for name, look in make_tests(params, i).items():
            reference = look(a)
            lut = lut_model(reference[None], b[None])
            exact = exact_match(reference, b, lut[0])
            result = {
                "Reference (A)": to_array(reference),
                "No correction": to_array(b),
                "Lab transfer": lab_transfer(to_array(reference), to_array(b)),
                "9 numbers": to_array(apply_grade(b, numbers_model.predict(reference[None], b[None])[0])),
                "3D LUT": to_array(apply_lut(b[None], lut)[0]),
                "Automatic": to_array(apply_lut(b[None], lut if exact is None else exact[None])[0]),
                # A may show a different part of the photo, so compare with B + the true look.
                "Correct answer": to_array(look(b)),
            }
            images, scores = results.setdefault(name, ([], []))
            images.append(result)
            scores.append([delta_e(result[method], result["Correct answer"]) for method in METHODS])
    return {name: (images, np.array(scores)) for name, (images, scores) in results.items()}


def save_picture(images, rows, path):
    """Save a grid: one photo per row, one column per image in the dictionary."""
    grid = np.concatenate([np.concatenate(list(images[i].values()), axis=1) for i in rows])
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(path)


def load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, help="test on the images in this folder instead")
    parser.add_argument("--pairs", choices=["same", "different"], help="run only one of the two tests")
    args = parser.parse_args()

    paths = split_photos()[1]
    label = "val"
    if args.folder:
        paths = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        label = "folder"
    photos = ShotMatchDataset(paths)
    numbers_model, lut_model = load(ShotMatchModel(), MODEL_PATH), load(LutModel(), LUT_MODEL_PATH)

    for pairs in [args.pairs] if args.pairs else ["same", "different"]:
        print(f"\n{pairs.capitalize()} content in A and B: mean Delta E (worst photo), {len(photos)} photos")
        print(f"{'':<20}" + "".join(f"{method:>16}" for method in METHODS))
        for name, (images, scores) in evaluate(numbers_model, lut_model, photos, pairs).items():
            cells = [f"{column.mean():.2f} ({column.max():.1f})" for column in scores.T]
            print(f"{name:<20}" + "".join(f"{cell:>16}" for cell in cells))
            # Show the automatic result's best, middle and worst photo, so the picture is honest.
            order = scores[:, -1].argsort()
            file = f"lut_{label}_{pairs}_{name.split(' (')[0].replace(' ', '_')}.png"
            save_picture(images, [order[0], order[len(order) // 2], order[-1]], PICTURE_DIR / file)
    print(f"\nPictures saved in {PICTURE_DIR}. Columns: {', '.join(images[0])}")


if __name__ == "__main__":
    main()

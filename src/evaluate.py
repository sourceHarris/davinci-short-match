"""Compare our model with a simple Lab colour transfer, using Delta E (CIEDE2000).

Run from the project folder: python src/evaluate.py
Lower Delta E is better: 0 means identical colours.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

from dataset import ShotMatchDataset, apply_grade, split_photos
from model import ShotMatchModel
from train import MODEL_PATH

PICTURE_DIR = Path(__file__).resolve().parent.parent / "data"
METHODS = ["No correction", "Lab transfer", "Our model"]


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


def evaluate(model, dataset):
    """Return one dictionary of images per photo, and a (photos, 3) array of Delta E."""
    images, scores = [], []
    for i in range(len(dataset)):
        a, b, params = dataset[i]
        predicted = model.predict(a[None], b[None])[0]
        result = {
            "Reference (A)": to_array(a),
            "No correction": to_array(b),
            "Lab transfer": lab_transfer(to_array(a), to_array(b)),
            "Our model": to_array(apply_grade(b, predicted)),
            # A may show a different part of the photo, so compare with B + the true grade.
            "Correct answer": to_array(apply_grade(b, params)),
        }
        scores.append([delta_e(result[name], result["Correct answer"]) for name in METHODS])
        images.append(result)
    return images, np.array(scores)


def save_picture(images, rows, path):
    """Save a grid: one photo per row, one column per image in the dictionary."""
    grid = np.concatenate([np.concatenate(list(images[i].values()), axis=1) for i in rows])
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    model = ShotMatchModel()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()
    _, val_paths = split_photos()

    for pairs in ("same", "different"):
        images, scores = evaluate(model, ShotMatchDataset(val_paths, pairs, fixed=True))
        print(f"\nTest: {pairs} content in A and B ({len(scores)} photos, Delta E)")
        print(f"{'Method':<15}{'Mean':>8}{'Median':>8}{'Worst':>8}")
        for name, column in zip(METHODS, scores.T):
            print(f"{name:<15}{column.mean():8.2f}{np.median(column):8.2f}{column.max():8.2f}")
        print(f"Our model beats Lab transfer on {(scores[:, 2] < scores[:, 1]).sum()} photos")

        # Show the model's best, middle and worst photo, so the picture is honest.
        order = scores[:, 2].argsort()
        path = PICTURE_DIR / f"comparison_{args.model.stem}_{pairs}.png"
        save_picture(images, [order[0], order[len(order) // 2], order[-1]], path)
        print(f"Saved {path}\nColumns: {', '.join(images[0])}")


if __name__ == "__main__":
    main()

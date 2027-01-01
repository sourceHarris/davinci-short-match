"""Train the 3D LUT model and save the best version to models/lut.pt.

Run from the project folder: python src/train_lut.py
"""

import argparse
import time
from pathlib import Path

import torch

from dataset import ShotMatchDataset, different_crops, split_photos
from looks import apply_lut, identity_lut, random_looks, rgb_to_lab
from model import LutModel

LUT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lut.pt"


def make_pairs(photos, indexes, pairs, generator=None):
    """Return ungraded (A, B) batches. pairs: "same", "different" or "mix"."""
    a_list, b_list = [], []
    for i in indexes:
        same = torch.rand(1, generator=generator) < 0.5 if pairs == "mix" else pairs == "same"
        a, b = (photos.whole[i],) * 2 if same else different_crops(photos.large[i], generator)
        a_list.append(a)
        b_list.append(b)
    return torch.stack(a_list).float() / 255, torch.stack(b_list).float() / 255


def color_error(images, targets):
    """Average Lab distance per image (a simpler, faster cousin of Delta E 2000)."""
    gap = rgb_to_lab(images) - rgb_to_lab(targets)
    return (gap.square().sum(dim=1) + 1e-4).sqrt().mean(dim=(1, 2))


@torch.no_grad()
def validate(model, photos, pairs, looks):
    """Average colour error on photos the model never trains on, with fixed looks and crops."""
    model.eval()
    a, b = make_pairs(photos, range(len(photos)), pairs, torch.Generator().manual_seed(0))
    errors = [color_error(apply_lut(y, model(apply_lut(x, look), y)), apply_lut(y, look))
              for x, y, look in zip(a.split(15), b.split(15), looks.split(15))]
    return torch.cat(errors).mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out", type=Path, default=LUT_MODEL_PATH)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_paths, val_paths = split_photos()
    train_photos, val_photos = ShotMatchDataset(train_paths), ShotMatchDataset(val_paths)
    for photos in (train_photos, val_photos):  # about 2.3 GB, kept on the GPU for speed
        photos.whole = [p.to(device) for p in photos.whole]
        photos.large = [p.to(device) for p in photos.large]
    val_looks = random_looks(len(val_photos), device, torch.Generator(device).manual_seed(1))

    model = LutModel(pretrained=True).to(device)
    model.learn_shapes(random_looks(6000, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train_photos) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best, start = float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        batches = torch.randperm(len(train_photos)).split(args.batch_size)
        batches = [batch for batch in batches if len(batch) == args.batch_size]
        for batch in batches:
            a, b = make_pairs(train_photos, batch.tolist(), "mix")
            look = random_looks(len(batch), device)
            a, target = apply_lut(a, look), apply_lut(b, look)
            with torch.autocast(device, torch.bfloat16):
                lut = model(a, b)
            # Main goal: B looks right. Small extra: the whole LUT is right, also for
            # colours that B does not contain, so it stays smooth and safe to reuse.
            error = color_error(apply_lut(b, lut), target).mean()
            loss = error + 10 * (lut - look).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            total += error.detach()

        same = validate(model, val_photos, "same", val_looks)
        different = validate(model, val_photos, "different", val_looks)
        if same + different < best:
            best = same + different
            torch.save(model.state_dict(), args.out)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}  train {total.item() / len(batches):.2f}  val same {same:.2f}  "
                  f"val different {different:.2f}  {time.time() - start:.0f}s", flush=True)
    unchanged = identity_lut(device).expand_as(val_looks)
    for pairs in ("same", "different"):
        _, b = make_pairs(val_photos, range(len(val_photos)), pairs, torch.Generator().manual_seed(0))
        print(f"no correction, {pairs}: {color_error(apply_lut(b, unchanged), apply_lut(b, val_looks)).mean():.2f}")
    print(f"Saved the best model to {args.out}")


if __name__ == "__main__":
    main()

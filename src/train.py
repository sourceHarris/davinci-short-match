"""Train the model and save the best version to models/best.pt.

Run from the project folder: python src/train.py
"""

import argparse
import time
from pathlib import Path

import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader

from dataset import ShotMatchDataset, split_photos
from model import ShotMatchModel, scale_params

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best.pt"


def train_one_epoch(model, loader, optimizer, device):
    """Go through all training photos once and return the average loss."""
    model.train()
    total = 0
    for a, b, params in loader:
        a, b, target = a.to(device), b.to(device), scale_params(params.to(device))
        # Mixed precision: use shorter numbers where it is safe, which is faster on the GPU.
        with torch.autocast(device, torch.bfloat16):
            output = model(a, b)
        loss = mse_loss(output.float(), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(a)
    return total / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, device):
    """Return the average loss on photos the model never trains on."""
    model.eval()
    total = 0
    for a, b, params in loader:
        a, b, target = a.to(device), b.to(device), scale_params(params.to(device))
        total += mse_loss(model(a, b), target).item() * len(a)
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_paths, val_paths = split_photos()
    train_loader = DataLoader(ShotMatchDataset(train_paths), args.batch_size, shuffle=True)
    same_loader, different_loader = (
        DataLoader(ShotMatchDataset(val_paths, pairs, fixed=True), args.batch_size)
        for pairs in ("same", "different")
    )

    model = ShotMatchModel(pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Big steps at first, then smaller and smaller steps to settle on a good answer.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        same_loss = validate(model, same_loader, device)
        different_loss = validate(model, different_loader, device)
        val_loss = (same_loss + different_loss) / 2
        scheduler.step()
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), args.out)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val same {same_loss:.4f}  "
                  f"val different {different_loss:.4f}  "
                  f"best {best:.4f}  {time.time() - start:.0f}s", flush=True)
    print(f"Saved the best model (val {best:.4f}) to {args.out}")


if __name__ == "__main__":
    main()

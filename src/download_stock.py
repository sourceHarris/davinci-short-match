"""Download 3,000 random Open Images photos to data/stock, with a credits CSV.

Run from the project folder: python src/download_stock.py
Photos that are already downloaded are skipped, so it is safe to run again.
"""

import csv
import io
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIST_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
COUNT = 3000
SEED = 0  # same seed = same photos every time
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STOCK_DIR = DATA_DIR / "stock"
CREDIT_FIELDS = ["ImageID", "Title", "Author", "AuthorProfileURL", "OriginalLandingURL", "License"]


def fetch(url, tries=3):
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == tries:
                raise
            time.sleep(2 * attempt)


def download(row):
    path = STOCK_DIR / f"{row['ImageID']}.jpg"
    if not path.exists():
        # Write to a temporary name first, so a broken download never looks finished.
        part = path.with_suffix(".part")
        part.write_bytes(fetch(IMAGE_URL.format(row["ImageID"])))
        part.replace(path)


def main():
    STOCK_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(io.StringIO(fetch(LIST_URL).decode("utf-8"))))
    upright = [row for row in rows if row["Rotation"] == "0.0"]  # skip sideways photos
    chosen = random.Random(SEED).sample(upright, COUNT)

    with open(DATA_DIR / "stock_credits.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, CREDIT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(chosen)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(download, chosen))
    print(f"{len(list(STOCK_DIR.glob('*.jpg')))} photos in {STOCK_DIR}")


if __name__ == "__main__":
    main()

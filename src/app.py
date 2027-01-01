"""Demo web app: upload two frames, get the 9 grade numbers and the corrected frame.

Run from the project folder: python src/app.py
Then open http://127.0.0.1:8000 (only this computer can reach it).
"""

import base64
import io
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

from dataset import IMAGE_SIZE, apply_grade
from model import ShotMatchModel
from train import MODEL_PATH

PAGE = Path(__file__).resolve().parent / "index.html"
MAX_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 4096 * 2304  # a little more than a 4K frame

app = FastAPI(title="Shot Match")
model = ShotMatchModel()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()


def read_image(upload, name):
    """Turn an uploaded file into an RGB image, or explain what is wrong with it."""
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{name} is larger than 30 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        # The size is known before the pixels are loaded, so huge images are stopped early.
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, f"{name} is too large. The limit is 4096 x 2304 pixels.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, f"{name} is not an image this app can read. Use PNG or JPEG.")


def to_model_input(image):
    """Same resize as in training: a (1, 3, 224, 224) tensor with values 0-1."""
    return pil_to_tensor(image.resize((IMAGE_SIZE, IMAGE_SIZE))).float()[None] / 255


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.post("/match")
def match(reference: UploadFile, shot: UploadFile):
    a = read_image(reference, "The reference frame")
    b = read_image(shot, "The shot to match")
    params = model.predict(to_model_input(a), to_model_input(b))[0]

    # Predict on the small copy, but correct the full-size frame.
    corrected = apply_grade(pil_to_tensor(b).float() / 255, params)
    buffer = io.BytesIO()
    to_pil_image((corrected * 255).round().byte()).save(buffer, "PNG", compress_level=1)

    numbers = [round(value, 3) for value in params.tolist()]
    return {
        "lift": numbers[0:3],
        "gamma": numbers[3:6],
        "gain": numbers[6:9],
        "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

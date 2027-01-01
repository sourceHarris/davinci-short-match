"""Demo web app: upload two frames, get a 3D LUT and the corrected frame.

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

from dataset import IMAGE_SIZE
from exact import exact_match
from looks import apply_lut, resize_lut
from model import LutModel
from train_lut import LUT_MODEL_PATH

PAGE = Path(__file__).resolve().parent / "index.html"
MAX_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 4096 * 2304  # a little more than a 4K frame
CUBE_SIZE = 33  # a common LUT size that Resolve reads

app = FastAPI(title="Shot Match")
model = LutModel()
model.load_state_dict(torch.load(LUT_MODEL_PATH, map_location="cpu", weights_only=True))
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
@torch.inference_mode()
def match(reference: UploadFile, shot: UploadFile):
    a = read_image(reference, "The reference frame")
    b = read_image(shot, "The shot to match")
    small_a, small_b = to_model_input(a), to_model_input(b)
    lut = model(small_a, small_b)
    # If both images show the same frame, calculate the LUT from the pixels instead.
    exact = None
    if abs(a.width / a.height - b.width / b.height) < 0.01:
        exact = exact_match(small_a[0], small_b[0], lut[0])
    if exact is not None:
        lut = exact[None]

    # Predict on the small copy, but correct the full-size frame.
    corrected = apply_lut(pil_to_tensor(b).float()[None] / 255, lut)[0]
    buffer = io.BytesIO()
    to_pil_image((corrected * 255).round().byte()).save(buffer, "PNG", compress_level=1)

    # The page mixes in the original for the strength slider, so it needs the LUT values.
    rows = resize_lut(lut[0], CUBE_SIZE).permute(1, 2, 3, 0).flatten()
    return {
        "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
        "exact": exact is not None,
        "lut_size": CUBE_SIZE,
        "lut": [round(value, 5) for value in rows.tolist()],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

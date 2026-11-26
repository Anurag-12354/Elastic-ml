from threading import Lock

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision.models import ResNet18_Weights, resnet18

app = FastAPI()

# Load the model once when the server starts.
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to("cpu")
model.eval()
preprocess = weights.transforms()

# Allow one prediction at a time in this server process.
prediction_lock = Lock()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if not prediction_lock.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Worker is busy")

    try:
        try:
            with Image.open(file.file) as uploaded_image:
                image = uploaded_image.convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Upload a valid image"
            )

        batch = preprocess(image).unsqueeze(0)

        with torch.inference_mode():
            scores = model(batch)

        class_id = scores[0].argmax().item()
        label = weights.meta["categories"][class_id]

        return {"label": label}

    finally:
        prediction_lock.release()
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
from PIL import Image
import tensorflow as tf
import numpy as np
import cv2
import io

app = FastAPI()

#MODEL_PATH = "add_here"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

def preprocess_image(bytes_):
    img = Image.open(io.BytesIO(bytes_)).convert("L")
    img = img.resize((60, 36))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # (H, W, 1)
    img = np.expand_dims(img, axis=0)   # (1, H, W, 1)
    return img

def visualize_gaze(image_bytes, gaze_vector, length=60):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = np.array(img)

    x, y = gaze_vector[0], gaze_vector[1]  # используем только x,y

    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    dx = int(length * x)
    dy = int(-length * y)  # минус — ось Y в изображении вниз

    end_x = cx + dx
    end_y = cy + dy

    vis = img.copy()
    cv2.arrowedLine(
        vis,
        (cx, cy),
        (end_x, end_y),
        (0, 255, 0),
        2,
        tipLength=0.3
    )

    return vis

last_visualization = None

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        return {"error": "Not an image"}

    image_bytes = await file.read()
    x = preprocess_image(image_bytes)

    pred = model.predict(x, verbose=0)[0]
    pred = pred / (np.linalg.norm(pred) + 1e-8)

    return {
        "x": float(pred[0]),
        "y": float(pred[1]),
        "z": float(pred[2])
    }

@app.post("/predict_with_visualization")
async def predict_with_visualization(file: UploadFile = File(...)):
    global last_visualization

    if not file.content_type.startswith("image/"):
        return {"error": "Not an image"}

    image_bytes = await file.read()
    x = preprocess_image(image_bytes)

    pred = model.predict(x, verbose=0)[0]
    pred = pred / (np.linalg.norm(pred) + 1e-8)

    vis = visualize_gaze(image_bytes, pred)

    _, buffer = cv2.imencode(".jpg", vis)
    last_visualization = buffer.tobytes()

    return Response(last_visualization, media_type="image/jpeg")

@app.get("/last_visualization")
def get_last_visualization():
    if last_visualization is None:
        return {"error": "No visualization yet"}

    return Response(last_visualization, media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("API:app", host="127.0.0.1", port=8000, reload=True)
"""
OSCC lesion-image prediction API  (Flask)

POST /predict_image   multipart/form-data, field "image"  ->  JSON
GET  /health

Preprocessing mirrors train_model.py exactly:
RGB -> 224x224 (bilinear) -> MobileNetV2 preprocess_input -> model.predict
"""
import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 224
MODEL_PATH = os.getenv("MODEL_PATH", "best_oscc_model.keras")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

# train_model.py used flow_from_directory(class_mode="binary"), so the sigmoid
# output is P(class index 1) and class 1 is the alphabetically-later folder.
# camera_test.py treats  output > 0.5  as NON-CANCER, i.e. sigmoid = P(normal).
# If your folders were the other way round, set CANCER_IS_CLASS_1=1 on Render.
CANCER_IS_CLASS_1 = os.getenv("CANCER_IS_CLASS_1", "0") == "1"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB
CORS(app, origins=os.getenv("ALLOWED_ORIGINS", "*").split(","))

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)  # warm-up


def prepare(file_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(preprocess_input(arr), axis=0)


@app.get("/health")
def health():
    return jsonify(status="ok", model=os.path.basename(MODEL_PATH), input_size=IMG_SIZE, threshold=THRESHOLD)


@app.post("/predict_image")
def predict_image():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="Send the image as multipart field 'image'."), 400
    try:
        x = prepare(f.read())
    except (UnidentifiedImageError, OSError):
        return jsonify(error="File is not a readable image."), 400

    raw = float(model.predict(x, verbose=0)[0][0])
    cancer_p = raw if CANCER_IS_CLASS_1 else 1.0 - raw
    is_cancer = cancer_p >= THRESHOLD

    return jsonify(
        raw_score=round(raw, 6),
        cancer_probability=round(cancer_p, 6),
        normal_probability=round(1.0 - cancer_p, 6),
        category="Cancer" if is_cancer else "Non-Cancer",
        response=1 if is_cancer else 0,
        threshold=THRESHOLD,
        model=os.path.basename(MODEL_PATH),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))

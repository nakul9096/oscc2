import io
import os
import threading

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 224
MODEL_PATH = os.getenv("MODEL_PATH", "oscc_model.tflite")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

# train_model.py used flow_from_directory(class_mode="binary"), so the sigmoid
# output is P(class index 1). camera_test.py treats  output > 0.5  as NON-CANCER,
# i.e. sigmoid = P(normal). If your folders were the other way round,
# set CANCER_IS_CLASS_1=1 on Render.
CANCER_IS_CLASS_1 = os.getenv("CANCER_IS_CLASS_1", "0") == "1"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB
CORS(app, origins=os.getenv("ALLOWED_ORIGINS", "*").split(","))

_interp = Interpreter(model_path=MODEL_PATH, num_threads=2)
_interp.allocate_tensors()
_in = _interp.get_input_details()[0]["index"]
_out = _interp.get_output_details()[0]["index"]
_lock = threading.Lock()   # a TFLite interpreter is not thread-safe


def predict_raw(x: np.ndarray) -> float:
    with _lock:
        _interp.set_tensor(_in, x)
        _interp.invoke()
        return float(_interp.get_tensor(_out)[0][0])


def prepare(file_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0   # MobileNetV2 preprocess_input
    return np.expand_dims(arr, axis=0)


predict_raw(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32))  # warm-up


@app.get("/")
def index():
    return jsonify(service="OSCC lesion image API", endpoints=["/health", "/predict_image"])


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

    raw = predict_raw(x)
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

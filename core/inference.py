"""Inferencia y Grad-CAM con los mismos pasos usados en la tesis.

- Recorte de la ROI: margen del 10 % sobre el lado mayor de la caja, cuadrado
  con el mismo centro, relleno negro si sale de la imagen y redimensión a 224 px
  (INTER_AREA si reduce, INTER_CUBIC si amplía).
- Grad-CAM sobre la salida del backbone (conv5_block3_out en ResNet,
  top_activation en EfficientNetV2-S), explicando la clase predicha.
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import ops

IMG_SIZE = 224
ROI_PADDING = 0.10
THRESHOLD = 0.5
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_REPO = "juansquezada/nodulos-tiroideos-modelos"

ARCHS = {
    "resnet50": {"label": "ResNet50", "family": "resnet", "backbone": "resnet50"},
    "resnet101": {"label": "ResNet101", "family": "resnet", "backbone": "resnet101"},
    "resnet152": {"label": "ResNet152", "family": "resnet", "backbone": "resnet152"},
    "efficientnetv2s": {"label": "EfficientNetV2-S", "family": "efficientnetv2",
                        "backbone": "efficientnetv2-s"},
}


@keras.saving.register_keras_serializable(package="tiroides")
class ResNetPreprocess(keras.layers.Layer):
    """Preprocesamiento 'caffe' de ResNet como capa serializable (igual que en la tesis)."""

    MEAN_BGR = (103.939, 116.779, 123.68)

    def call(self, x):
        x = ops.flip(x, axis=-1)
        return x - ops.convert_to_tensor(self.MEAN_BGR, dtype=x.dtype)

    def compute_output_shape(self, input_shape):
        return input_shape


def model_path(arch: str, token: str | None = None) -> Path:
    """Usa models/<arch>.keras si existe; si no, lo descarga del repositorio de modelos de Hugging Face."""
    local = MODELS_DIR / f"{arch}.keras"
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(MODEL_REPO, f"{arch}.keras", token=token))


def load_model(arch: str, token: str | None = None) -> keras.Model:
    return keras.saving.load_model(str(model_path(arch, token)), compile=False)


# ----------------------------------------------------------------- recorte ROI
def square_box(xmin, ymin, xmax, ymax, padding=ROI_PADDING):
    w, h = xmax - xmin, ymax - ymin
    side = int(round(max(w, h) * (1 + 2 * padding)))
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    return x0, y0, x0 + side, y0 + side, side


def crop_roi(img: np.ndarray, xmin, ymin, xmax, ymax, size=IMG_SIZE):
    """img RGB uint8. Devuelve (recorte 224x224, caja del nódulo dentro del recorte)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1, side = square_box(xmin, ymin, xmax, ymax)
    side = max(side, 1)
    canvas = np.zeros((side, side, 3), dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    out = cv2.resize(canvas, (size, size), interpolation=interp)
    s = size / side
    box = (int(round((xmin - x0) * s)), int(round((ymin - y0) * s)),
           int(round((xmax - x0) * s)), int(round((ymax - y0) * s)))
    return out, box


def read_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo leer la imagen")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def validate_box(img, xmin, ymin, xmax, ymax):
    H, W = img.shape[:2]
    xmin, xmax = sorted((int(round(xmin)), int(round(xmax))))
    ymin, ymax = sorted((int(round(ymin)), int(round(ymax))))
    xmin, ymin = max(xmin, 0), max(ymin, 0)
    xmax, ymax = min(xmax, W), min(ymax, H)
    if xmax - xmin < 4 or ymax - ymin < 4:
        raise ValueError("La caja es demasiado pequeña o queda fuera de la imagen")
    return xmin, ymin, xmax, ymax


# ----------------------------------------------------------------- predicción y Grad-CAM
def _backbone(model, arch):
    return model.get_layer(ARCHS[arch]["backbone"])


def predict_with_cam(model, arch: str, crop: np.ndarray):
    """crop (224,224,3) 0-255 -> (prob. de malignidad, mapa Grad-CAM 224x224 en [0,1])."""
    x = tf.convert_to_tensor(crop[None].astype("float32"))
    with tf.GradientTape() as tape:
        if ARCHS[arch]["family"] == "resnet":
            x = model.get_layer("resnet_preprocess")(x)
        feats = _backbone(model, arch)(x, training=False)
        tape.watch(feats)
        h = model.get_layer("gap")(feats)
        h = model.get_layer("dense_256")(h)
        h = model.get_layer("dropout")(h, training=False)
        p = model.get_layer("malignancy")(h)[:, 0]
        score = tf.where(p >= 0.5, p, 1.0 - p)
    grads = tape.gradient(score, feats)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(feats[0] * weights, axis=-1)).numpy()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    if cam.max() > 0:
        cam = cam / cam.max()
    return float(p.numpy()[0]), cam


def predict_batch(model, crops: np.ndarray, batch_size=16) -> np.ndarray:
    return model.predict(crops.astype("float32"), batch_size=batch_size, verbose=0)[:, 0]


def overlay(img, cam, alpha=0.4):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - alpha) * img + alpha * heat, 0, 255))


def draw_box(img, box, color=(0, 200, 0), thick=2):
    out = img.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(out, (x0, y0), (x1, y1), color, thick)
    return out


def share_inside_box(cam, box) -> float:
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(x0, 0), max(y0, 0)
    tot = cam.sum()
    return float(cam[y0:y1, x0:x1].sum() / tot) if tot > 0 else float("nan")


# ----------------------------------------------------------------- anotaciones
def _label(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    if s in ("1", "1.0", "maligno", "malignant", "m"):
        return 1
    if s in ("0", "0.0", "benigno", "benign", "b"):
        return 0
    return None


def parse_voc(data: bytes) -> list[dict]:
    root = ET.parse(io.BytesIO(data)).getroot()
    fn = root.find("filename")
    fname = fn.text.strip() if fn is not None and fn.text else None
    rows = []
    for i, obj in enumerate(root.findall("object")):
        bb = obj.find("bndbox")
        name = obj.find("name")
        rows.append({
            "filename": fname, "object_idx": i,
            "xmin": float(bb.find("xmin").text), "ymin": float(bb.find("ymin").text),
            "xmax": float(bb.find("xmax").text), "ymax": float(bb.find("ymax").text),
            "label": _label(name.text if name is not None else None),
        })
    return rows


def parse_csv(data: bytes) -> list[dict]:
    df = pd.read_csv(io.BytesIO(data))
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"filename", "xmin", "ymin", "xmax", "ymax"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Faltan columnas en el CSV: {', '.join(sorted(miss))}")
    df["object_idx"] = df.groupby("filename").cumcount()
    df["label"] = df["label"].map(_label) if "label" in df.columns else None
    return df[["filename", "object_idx", "xmin", "ymin", "xmax", "ymax", "label"]].to_dict("records")


def stem(name: str) -> str:
    return Path(str(name)).stem.lower()


# ----------------------------------------------------------------- métricas
def metrics(y: np.ndarray, p: np.ndarray, thr=THRESHOLD) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    yp = (np.asarray(p) >= thr).astype(int)
    tp = int(((y == 1) & (yp == 1)).sum()); tn = int(((y == 0) & (yp == 0)).sum())
    fp = int(((y == 0) & (yp == 1)).sum()); fn = int(((y == 1) & (yp == 0)).sum())
    d = lambda a, b: a / b if b else float("nan")
    sens, spec = d(tp, tp + fn), d(tn, tn + fp)
    ppv, npv = d(tp, tp + fp), d(tn, tn + fn)
    f1m = d(2 * ppv * sens, ppv + sens) if not np.isnan(ppv) and not np.isnan(sens) else float("nan")
    out = {"n": len(y), "VP": tp, "VN": tn, "FP": fp, "FN": fn,
           "Accuracy": d(tp + tn, len(y)), "Sensibilidad": sens, "Especificidad": spec,
           "VPP": ppv, "VPN": npv, "F1 maligno": f1m}
    if len(np.unique(y)) == 2:
        out["AUC-ROC"] = float(roc_auc_score(y, p))
        out["AP maligno"] = float(average_precision_score(y, p))
    return out

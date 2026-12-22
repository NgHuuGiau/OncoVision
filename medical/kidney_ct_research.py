"""Research-only inference for the quarantined Kidney Tumor EfficientNetB4 model."""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.chat_ui.paths import PROJECT_ROOT

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "pretrained"
    / "_quarantine"
    / "kidney-tumor-efficientnetb4-ct"
    / "model.keras"
)
MODEL_SHA256 = "dad100d615d24696db5138a5bfb27d8d4b2f7d5fc3ae269560d157c924464580"
MODEL_REPO = "Himel000/kidney-tumor-efficientnetb4"
MODEL_REVISION = "e012dcfc585807f6aaaa54ec0b6ed1046ad69148"
CLASS_LABELS = ("Cyst", "Normal", "Stone", "Tumor")
INPUT_SIZE = (380, 380)
RESEARCH_DISCLAIMER = (
    "Chỉ phục vụ nghiên cứu: đây là điểm số của classifier trên một lát cắt CT 2D, "
    "không phải chẩn đoán hoặc xác suất ung thư đã hiệu chuẩn. Model chưa được "
    "đánh giá độc lập theo bệnh nhân tại OncoVision và không dùng cho chăm sóc bệnh nhân."
)


@dataclass(frozen=True)
class KidneyCTResearchResult:
    predicted_class: str
    score: float
    scores: dict[str, float]
    research_only: bool = True
    clinical_validation: bool = False
    disclaimer: str = RESEARCH_DISCLAIMER


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_ct_slice(source: str | Path | Image.Image) -> np.ndarray:
    """Apply the upstream RGB/resize contract; model includes its own rescaling."""
    if isinstance(source, Image.Image):
        image = ImageOps.exif_transpose(source).convert("RGB")
    else:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    resized = image.resize(INPUT_SIZE, getattr(Image, "Resampling", Image).BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(pixels, axis=0)


def _keras_torch_backend() -> Any:
    keras = sys.modules.get("keras")
    if keras is None:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        try:
            import keras as keras_module
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu Keras cho runner nghiên cứu; cài extra bằng `uv sync --extra kidney-ct-research`."
            ) from exc
        keras = keras_module
    if keras.backend.backend() != "torch":
        raise RuntimeError("Runner này yêu cầu Keras 3 dùng backend PyTorch (KERAS_BACKEND=torch).")
    return keras


def load_kidney_ct_research_model(
    model_path: str | Path = MODEL_PATH,
    *,
    expected_sha256: str = MODEL_SHA256,
) -> Any:
    """Verify the pinned artifact before safe-mode Keras deserialization."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Không thấy checkpoint local {path}; runner nghiên cứu không tải model. "
            "Chỉ cung cấp artifact có nguồn gốc đáng tin cậy và đúng SHA-256 đã cấu hình."
        )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 checkpoint không khớp: nhận {actual_sha256}, cần {expected_sha256}.")

    keras = _keras_torch_backend()
    model = keras.saving.load_model(path, compile=False, safe_mode=True)
    if tuple(model.input_shape) != (None, *INPUT_SIZE, 3):
        raise ValueError(f"Input shape không khớp model đã pin: {model.input_shape!r}.")
    if tuple(model.output_shape) != (None, len(CLASS_LABELS)):
        raise ValueError(f"Output shape không khớp 4 nhãn đã xác minh: {model.output_shape!r}.")
    return model


def predict_kidney_ct_slice(
    source: str | Path | Image.Image,
    *,
    model: Any | None = None,
) -> KidneyCTResearchResult:
    """Run the research checkpoint on one exported 2D CT image, not a CT volume."""
    active_model = model if model is not None else load_kidney_ct_research_model()
    batch = preprocess_ct_slice(source)
    raw_scores = np.asarray(active_model.predict(batch, verbose=0), dtype=np.float64)
    if raw_scores.shape != (1, len(CLASS_LABELS)):
        raise ValueError(f"Model trả shape {raw_scores.shape!r}; cần (1, {len(CLASS_LABELS)}).")
    scores = raw_scores[0]
    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("Model trả score không hữu hạn hoặc nằm ngoài [0, 1].")
    if not np.isclose(float(scores.sum()), 1.0, atol=1e-3):
        raise ValueError("Đầu ra model không phải vector softmax tổng bằng 1.")
    best_index = int(np.argmax(scores))
    return KidneyCTResearchResult(
        predicted_class=CLASS_LABELS[best_index],
        score=float(scores[best_index]),
        scores={label: float(score) for label, score in zip(CLASS_LABELS, scores, strict=True)},
    )
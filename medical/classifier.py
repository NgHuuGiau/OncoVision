from __future__ import annotations

import io
import pickle
import pickletools
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from medical.cnn_classifier import is_cnn_classifier_path, load_cnn_classifier

DEFAULT_FEATURE_SIZE = (32, 32)

# Chỉ nạp checkpoint ultralytics (pickle có thể chạy code) từ các thư mục model tin cậy.
_TRUSTED_MODEL_ROOTS = (Path("models/pretrained"), Path("cancers"))


@dataclass(frozen=True)
class MedicalClassifierPrediction:
    label: str
    confidence: float


@dataclass
class MedicalClassifierModel:
    class_labels: tuple[str, ...]
    centroids: np.ndarray
    feature_size: tuple[int, int] = DEFAULT_FEATURE_SIZE

    def predict(self, source, *, top_k: int = 3) -> list[MedicalClassifierPrediction]:
        features = _extract_medical_features(source, feature_size=self.feature_size, assume_bgr=True)
        distances = np.linalg.norm(self.centroids - features, axis=1)
        scores = -distances
        probabilities = _softmax(scores)
        ranked_indexes = np.argsort(-probabilities)
        return [
            MedicalClassifierPrediction(label=self.class_labels[index], confidence=float(probabilities[index]))
            for index in ranked_indexes[: max(1, top_k)]
        ]


@dataclass
class UltralyticsClassifierModel:
    """Bọc model classification của ultralytics cho cùng interface với MedicalClassifierModel."""

    class_labels: tuple[str, ...]
    backend: Any
    model: Any
    device: Any

    @classmethod
    def from_backend(cls, backend: Any) -> UltralyticsClassifierModel:
        names = getattr(backend, "names", {})
        if isinstance(names, dict):
            labels = tuple(str(names[index]) for index in sorted(names))
        else:
            labels = tuple(str(name) for name in names)
        model = getattr(backend, "model", None)
        device = next(model.parameters()).device if model is not None else "cpu"
        return cls(class_labels=labels, backend=backend, model=model, device=device)

    def predict(self, source, *, top_k: int = 3) -> list[MedicalClassifierPrediction]:
        result = self.backend.predict(source, verbose=False)[0]
        probabilities = result.probs.data.cpu().numpy()
        ranked_indexes = np.argsort(-probabilities)
        return [
            MedicalClassifierPrediction(label=self.class_labels[index], confidence=float(probabilities[index]))
            for index in ranked_indexes[: max(1, top_k)]
        ]


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    total = float(np.sum(exp_values))
    if total <= 0.0:
        return np.full_like(exp_values, 1.0 / len(exp_values))
    return exp_values / total


def _resample_filter() -> int:
    return getattr(Image, "Resampling", Image).BILINEAR


def _extract_medical_features(source, *, feature_size=DEFAULT_FEATURE_SIZE, assume_bgr: bool = True) -> np.ndarray:
    if isinstance(source, np.ndarray):
        array = source
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.ndim == 3 and array.shape[-1] == 3 and assume_bgr:
            array = array[:, :, ::-1]
        image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    resized = image.resize(feature_size, _resample_filter())
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return array.reshape(-1)


def _checkpoint_global_names(path: Path) -> set[str]:
    """Đọc tên các class/global trong pickle của checkpoint torch mà KHÔNG thực thi pickle."""
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [name for name in archive.namelist() if name.endswith("data.pkl")]
            if not entries:
                return set()
            data = archive.read(entries[0])
    except (OSError, zipfile.BadZipFile):
        return set()
    names: set[str] = set()
    try:
        for opcode, argument, _ in pickletools.genops(io.BytesIO(data)):
            if opcode.name == "GLOBAL":
                names.add(str(argument).replace(" ", "."))
    except Exception:
        pass
    return names


def _try_load_ultralytics_classifier(path: str | Path) -> UltralyticsClassifierModel | None:
    """Nạp checkpoint classification của ultralytics nếu nhận diện được; ngược lại trả None."""
    source = Path(path)
    if not source.is_file() or source.suffix.lower() not in {".pt", ".pth"}:
        return None
    if not any("ultralytics" in name for name in _checkpoint_global_names(source)):
        return None
    resolved = source.resolve()
    trusted = [root.resolve() for root in _TRUSTED_MODEL_ROOTS if root.exists()]
    if not any(resolved.is_relative_to(root) for root in trusted):
        raise RuntimeError(
            f"Checkpoint ultralytics {path} nằm ngoài thư mục model tin cậy, không nạp vì pickle có thể chạy code."
        )
    from ultralytics import YOLO

    backend = YOLO(str(resolved))
    if getattr(backend, "task", None) != "classify":
        raise TypeError(f"Model ultralytics có task={backend.task!r}; cần task 'classify'.")
    return UltralyticsClassifierModel.from_backend(backend)


def load_medical_classifier(path: str | Path):
    cnn_model = _try_load_cnn_classifier(path)
    if cnn_model is not None:
        return cnn_model
    # Chỉ fallback pickle nếu file không phải đường dẫn CNN classifier
    # (tránh unpickle torch checkpoint khi load CNN thất bại).
    if is_cnn_classifier_path(path):
        raise RuntimeError(f"Không thể nạp CNN classifier từ {path}")
    ultralytics_model = _try_load_ultralytics_classifier(path)
    if ultralytics_model is not None:
        return ultralytics_model
    try:
        with Path(path).open("rb") as file:
            model = pickle.load(file)
    except pickle.UnpicklingError as exc:
        raise TypeError(
            "File không phải classifier hợp lệ của OncoVision (cần checkpoint có "
            "model_state_dict + class_labels + num_classes, hoặc model ultralytics task 'classify')."
        ) from exc
    if not isinstance(model, MedicalClassifierModel):
        raise TypeError("Model medical không hợp lệ.")
    return model


def _try_load_cnn_classifier(path: str | Path):
    try:
        if is_cnn_classifier_path(path):
            return load_cnn_classifier(path)
    except Exception:
        return None
    return None

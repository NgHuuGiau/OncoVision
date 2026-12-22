"""Research-only inference for the quarantined lung CT subtype classifier."""
from __future__ import annotations

import hashlib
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
    / "lung-ct-subtyping"
    / "outputs"
    / "models"
    / "best_efficientnet_b0.pt"
)
MODEL_SHA256 = "6dd98c2c7d015f805eddcad55f46359f631ef079fd824daced41ae8af787a24c"
CLASS_LABELS = (
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
)
INPUT_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
RESEARCH_DISCLAIMER = (
    "Chỉ phục vụ nghiên cứu: classifier trên một lát CT 2D, phân loại subtype theo dữ liệu upstream; "
    "không xác định ung thư ở cấp bệnh nhân và không dùng cho chăm sóc bệnh nhân. "
    "Score softmax không hiệu chuẩn, không phải xác suất nguy cơ. Upstream báo recall lớp normal 0.60 trên 10 ảnh; "
    "không có patient IDs để xác nhận split theo bệnh nhân."
)


@dataclass(frozen=True)
class LungCTResearchResult:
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


def preprocess_lung_ct_slice(source: str | Path | Image.Image) -> Any:
    """Apply the upstream 224px RGB and ImageNet normalization contract."""
    import torch

    if isinstance(source, Image.Image):
        image = ImageOps.exif_transpose(source).convert("RGB")
    else:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    resized = image.resize(INPUT_SIZE, getattr(Image, "Resampling", Image).BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor(IMAGE_MEAN, dtype=batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=batch.dtype).view(1, 3, 1, 1)
    return (batch - mean) / std


def _build_model() -> Any:
    from torch import nn
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(model.classifier[1].in_features, len(CLASS_LABELS)),
    )
    return model


def load_lung_ct_research_model(
    model_path: str | Path = MODEL_PATH,
    *,
    expected_sha256: str = MODEL_SHA256,
) -> Any:
    """Verify the pinned state dict before loading it with PyTorch's restricted unpickler."""
    import torch

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint nghiên cứu phổi/CT: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 checkpoint phổi/CT không khớp: nhận {actual_sha256}.")

    model = _build_model()
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint phổi/CT không chứa state dict đã xác minh.")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_lung_ct_slice(
    source: str | Path | Image.Image,
    *,
    model: Any | None = None,
) -> LungCTResearchResult:
    """Classify one exported 2D CT slice; this is not patient-level diagnosis."""
    import torch

    active_model = model if model is not None else load_lung_ct_research_model()
    batch = preprocess_lung_ct_slice(source)
    with torch.inference_mode():
        logits = active_model(batch)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, len(CLASS_LABELS)):
            raise ValueError(f"Model trả shape {getattr(logits, 'shape', None)!r}; cần (1, 4).")
        probabilities = torch.softmax(logits, dim=1)[0].to(dtype=torch.float64)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Model trả score không hữu hạn.")
    scores = probabilities.tolist()
    best_index = int(np.argmax(scores))
    return LungCTResearchResult(
        predicted_class=CLASS_LABELS[best_index],
        score=float(scores[best_index]),
        scores={label: float(score) for label, score in zip(CLASS_LABELS, scores, strict=True)},
    )
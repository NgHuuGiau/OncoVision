"""Research-only inference for the quarantined ResNet50-SWS++ lung nodule model."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from app.chat_ui.paths import PROJECT_ROOT

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "pretrained"
    / "_quarantine"
    / "lung-nodule-3d-resnet50-sws"
    / "DukeLungRADS_CancerCL_Fold1_resnet50WSPP.pt"
)
MODEL_SHA256 = "b58730aa1bf1fc0dc20b17a84f673133a7401d199e6c20928f660d7a9d8ad46f"
INPUT_SIZE = (64, 64, 64)
MAX_PATCH_VOXELS = 8_000_000
MAX_PATCH_BYTES = 64 * 1024 * 1024
CLASS_LABELS = ("benign_nodule", "malignant_nodule")
RESEARCH_DISCLAIMER = (
    "Chỉ phục vụ nghiên cứu phi thương mại: model phân loại patch nốt phổi CT 3D đã được chọn/cắt sẵn, "
    "không xử lý toàn bộ CT và không tự phát hiện vị trí nốt. Đây là một fold; metric upstream là kết quả "
    "hồi cứu, không phải đánh giá OncoVision hay kiểm định lâm sàng. Không dùng cho chăm sóc bệnh nhân."
)


@dataclass(frozen=True)
class LungCT3DResearchResult:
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


def validate_lung_ct_nodule_patch(
    source: str | Path,
    *,
    max_voxels: int = MAX_PATCH_VOXELS,
) -> tuple[int, int, int]:
    """Validate a single 3D NIfTI nodule patch using header metadata only."""
    try:
        image = nib.load(str(source))
    except Exception as exc:
        raise ValueError("Tệp không phải volume NIfTI hợp lệ.") from exc
    shape = tuple(int(value) for value in image.shape)
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise ValueError("SWS++ chỉ nhận một patch nốt CT 3D vô hướng.")
    if int(np.prod(shape, dtype=np.int64)) > max_voxels:
        raise ValueError("Patch CT vượt giới hạn voxel cho phép.")
    return shape


def preprocess_lung_ct_nodule_patch(source: str | Path | np.ndarray) -> Any:
    """Match upstream loading and trilinear resize for a single nodule patch."""
    import torch
    import torch.nn.functional as functional

    if isinstance(source, np.ndarray):
        volume = np.asarray(source, dtype=np.float32)
    else:
        try:
            image = nib.load(str(source))
        except Exception as exc:
            raise ValueError("Tệp không phải volume NIfTI hợp lệ.") from exc
        shape = tuple(int(value) for value in image.shape)
        if len(shape) != 3 or any(value <= 0 for value in shape):
            raise ValueError("SWS++ chỉ nhận một patch nốt CT 3D vô hướng.")
        if int(np.prod(shape, dtype=np.int64)) > MAX_PATCH_VOXELS:
            raise ValueError("Patch CT vượt giới hạn voxel cho phép.")
        volume = np.asarray(image.get_fdata(dtype=np.float32), dtype=np.float32)

    if volume.ndim != 3 or any(value <= 0 for value in volume.shape):
        raise ValueError("SWS++ chỉ nhận một patch nốt CT 3D vô hướng.")
    if volume.size > MAX_PATCH_VOXELS:
        raise ValueError("Patch CT vượt giới hạn voxel cho phép.")
    if not np.isfinite(volume).all():
        raise ValueError("Patch CT chứa giá trị NaN hoặc vô hạn.")

    batch = torch.from_numpy(np.ascontiguousarray(volume))[None, None]
    return functional.interpolate(
        batch,
        size=INPUT_SIZE,
        mode="trilinear",
        align_corners=True,
    )


def _build_model() -> Any:
    try:
        from monai.networks.nets import resnet50
    except ImportError as exc:
        raise RuntimeError("Thiếu MONAI; cài extra `uv sync --extra monai` để chạy SWS++ research.") from exc
    return resnet50(spatial_dims=3, n_input_channels=1, num_classes=len(CLASS_LABELS))


def load_lung_ct_3d_research_model(
    model_path: str | Path = MODEL_PATH,
    *,
    expected_sha256: str = MODEL_SHA256,
) -> Any:
    """Verify the pinned checkpoint, then load only a tensor state dict."""
    import torch

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint SWS++ phổi/CT 3D: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 checkpoint SWS++ không khớp: nhận {actual_sha256}.")

    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("Checkpoint SWS++ không chứa state dict đã xác minh.")
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state_dict.items()):
        raise TypeError("Checkpoint SWS++ chứa cấu trúc ngoài state dict tensor.")

    model = _build_model()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_lung_ct_nodule_patch(
    source: str | Path | np.ndarray,
    *,
    model: Any | None = None,
) -> LungCT3DResearchResult:
    """Score one supplied nodule-centred patch; this is not whole-scan diagnosis."""
    import torch

    active_model = model if model is not None else load_lung_ct_3d_research_model()
    batch = preprocess_lung_ct_nodule_patch(source)
    with torch.inference_mode():
        logits = active_model(batch)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, len(CLASS_LABELS)):
            raise ValueError(f"Model trả shape {getattr(logits, 'shape', None)!r}; cần (1, 2).")
        if not torch.isfinite(logits).all():
            raise ValueError("Model trả logits không hữu hạn.")
        probabilities = torch.softmax(logits, dim=1)[0].to(dtype=torch.float64)

    scores = probabilities.tolist()
    best_index = int(np.argmax(scores))
    return LungCT3DResearchResult(
        predicted_class=CLASS_LABELS[best_index],
        score=float(scores[best_index]),
        scores={label: float(score) for label, score in zip(CLASS_LABELS, scores, strict=True)},
    )